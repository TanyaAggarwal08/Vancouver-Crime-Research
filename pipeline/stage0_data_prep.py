"""
pipeline/stage0_data_prep.py
Stage 0 — Data Preparation

Converts raw Vancouver open-data files into standardised formats expected
by subsequent pipeline stages.  Run once before any other stage.

Raw inputs  (searched in data/raw/ then data/):
    segments.csv                          — street-network segments
    junctions.csv                         — street-network junctions
    property-tax-report.csv               — BC Assessment property tax
    crimedata_csv_AllNeighbourhoods_2020.csv — VPD crime records

Derived outputs (written to data/derived/):
    blocks.geojson            — block polygons from street network
    parcels.csv               — parcels geocoded to blocks
    block_adjacency.csv       — adjacent block pairs
    block_centroids.csv       — block centroid coordinates
    vpd_crime.csv             — standardised crime data (lat/lon)
    street_segments_mapped.csv — segments with block associations
    stage0_stats.json         — diagnostic report
"""

import csv
import json
import ast
import re
import math
import logging
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, Point
from shapely.ops import polygonize
from shapely import STRtree
from pyproj import Transformer

logger = logging.getLogger(__name__)

# ── Paths ───────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"

# Candidate filenames for each raw input (checked in order)
_RAW_CANDIDATES = {
    "segments":     ["segments.csv"],
    "junctions":    ["junctions.csv"],
    "property_tax": ["property_tax.csv", "property-tax-report.csv"],
    "crime":        ["crime_data.csv", "crimedata_csv_AllNeighbourhoods_2020.csv"],
}

# ── Zoning classification ──────────────────────────────────────────
# Maps Vancouver ZONING_DISTRICT prefix to a broad land-use category.
_ZONING_PREFIX_MAP = {
    "RS":  "residential",   # One-family dwelling
    "RT":  "residential",   # Two-family dwelling
    "RM":  "residential",   # Multiple dwelling
    "FM":  "residential",   # First-nations / manufactured home
    "FSD": "residential",   # Fraserview special
    "C-":  "commercial",
    "DD":  "commercial",    # Downtown district
    "FC":  "commercial",    # False Creek
    "CD":  "mixed",         # Comprehensive development
    "M-":  "industrial",
    "MC":  "industrial",
    "I-":  "industrial",
    "IC":  "industrial",
    "HA":  "institutional", # Historic area
}

ZONING_CATEGORIES = [
    "residential", "commercial", "industrial",
    "mixed", "institutional", "other",
]

# ── Helpers ─────────────────────────────────────────────────────────

def _find_raw(key):
    """Locate a raw data file, checking data/raw/ then data/."""
    for name in _RAW_CANDIDATES[key]:
        for directory in (RAW_DIR, DATA_DIR):
            path = directory / name
            if path.exists():
                return path
    raise FileNotFoundError(
        f"Cannot find raw file for '{key}'. "
        f"Searched: {_RAW_CANDIDATES[key]} in {RAW_DIR} and {DATA_DIR}"
    )


def _classify_zoning(district):
    """Map a Vancouver zoning-district code to a broad category."""
    if not district:
        return "other"
    district = district.strip().upper()
    for prefix, category in _ZONING_PREFIX_MAP.items():
        if district.startswith(prefix):
            return category
    return "other"


def _canonicalize_street(name):
    """Normalise street name for cross-dataset matching.

    Handles the two formats found in Vancouver data:
        Segment style : "E 24TH AV"   (direction prefix, abbrev. type)
        Tax style     : "24TH AVE E"  (direction suffix, full type)
    Both map to      : "E 24TH AV"
    """
    name = name.upper().strip()
    name = re.sub(r"\s+", " ", name)

    _DIRS = {"E", "W", "N", "S", "EAST", "WEST", "NORTH", "SOUTH"}
    _DIR_CANON = {
        "EAST": "E", "WEST": "W", "NORTH": "N", "SOUTH": "S",
        "E": "E", "W": "W", "N": "N", "S": "S",
    }
    direction = ""
    parts = name.split()

    # Check suffix first (tax data: "24TH AVE E")
    if len(parts) >= 2 and parts[-1] in _DIRS:
        direction = _DIR_CANON[parts[-1]]
        parts = parts[:-1]

    # Check prefix (segment data: "E 24TH AV")
    if parts and parts[0] in _DIRS:
        direction = _DIR_CANON[parts[0]]
        parts = parts[1:]

    # Normalise type abbreviations to shortest canonical form
    _TYPE_MAP = {
        "AVE": "AV", "AVENUE": "AV",
        "STREET": "ST",
        "DRIVE": "DR",
        "ROAD": "RD",
        "CRESCENT": "CRES", "CR": "CRES",
        "BOULEVARD": "BLVD",
        "PLACE": "PL",
        "COURT": "CT",
        "LANE": "LN",
        "TERRACE": "TERR",
    }
    if parts and parts[-1] in _TYPE_MAP:
        parts[-1] = _TYPE_MAP[parts[-1]]

    name = " ".join(parts)
    if direction:
        name = direction + " " + name
    return name


def _parse_seg_hblock(hblock):
    """Parse a segment hundred-block string.

    Returns (civic_low, civic_high, street_name) or None.

    Examples
    -------
    '1600 ONTARIO ST'       → (1600, 1699, 'ONTARIO ST')
    '4600-4800 ONTARIO ST'  → (4600, 4899, 'ONTARIO ST')
    '0-100 E 24TH AV'      → (0, 199, 'E 24TH AV')
    """
    # Range format: "4600-4800 ONTARIO ST"
    m = re.match(r"(\d+)-(\d+)\s+(.+)", hblock)
    if m:
        low = int(m.group(1))
        high_base = int(m.group(2))
        return (low, high_base + 99, m.group(3).strip())

    # Single hundred-block: "1600 ONTARIO ST"
    m = re.match(r"(\d+)\s+(.+)", hblock)
    if m:
        base = int(m.group(1))
        return (base, base + 99, m.group(2).strip())

    return None


# ── Step 1: Build block polygons ───────────────────────────────────

def _load_junctions(path):
    """Load junction coordinates → {junction_id: (lon, lat)}."""
    junctions = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            junctions[int(row["id"])] = (
                float(row["longitude"]),
                float(row["latitude"]),
            )
    logger.info("Loaded %d junctions", len(junctions))
    return junctions


def _load_segments(path):
    """Load segment data → list[dict]."""
    segments = []
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            endpoints = ast.literal_eval(row["neighbors"])
            seg = {
                "id": int(row["id"]),
                "hblock": row["hblock"],
                "endpoints": (endpoints[0], endpoints[1]),
                "lat": float(row["latitude"]) if row["latitude"] else None,
                "lon": float(row["longitude"]) if row["longitude"] else None,
            }
            segments.append(seg)
    logger.info("Loaded %d segments", len(segments))
    return segments


def _build_blocks(junctions, segments):
    """Polygonize street network into block polygons.

    Returns a GeoDataFrame (EPSG:4326) with columns [block_id, geometry].
    """
    lines = []
    for seg in segments:
        j1, j2 = seg["endpoints"]
        if j1 in junctions and j2 in junctions:
            lines.append(LineString([junctions[j1], junctions[j2]]))

    polys = list(polygonize(lines))
    logger.info(
        "Polygonize: %d block polygons from %d line segments", len(polys), len(lines)
    )

    if not polys:
        raise RuntimeError(
            "Polygonize produced 0 blocks. Check that segments form closed polygons."
        )

    gdf = gpd.GeoDataFrame(
        {"block_id": [f"BLK_{i:05d}" for i in range(len(polys))]},
        geometry=polys,
        crs="EPSG:4326",
    )
    return gdf


# ── Step 2: Map segments to adjacent block pairs ──────────────────

def _even_side(j1_coord, j2_coord):
    """Determine which perpendicular side has even civic numbers.

    Vancouver convention: even addresses on the south / east side.
    Returns 'left' or 'right' relative to the J1→J2 direction vector.
    """
    dx = j2_coord[0] - j1_coord[0]   # longitude (east +)
    dy = j2_coord[1] - j1_coord[1]   # latitude  (north +)

    if abs(dy) >= abs(dx):
        # Predominantly N-S street → even on EAST side
        # Traveling north (dy > 0): east = right
        return "right" if dy >= 0 else "left"
    else:
        # Predominantly E-W street → even on SOUTH side
        # Traveling east (dx > 0): south = right
        return "right" if dx >= 0 else "left"


def _map_segments_to_blocks(segments, junctions, blocks_gdf):
    """For each segment find the two blocks it separates.

    Uses perpendicular offset from the segment midpoint to query the block
    spatial index on each side.

    Returns
    -------
    dict : segment_id → (left_block, right_block, even_side)
        left/right are block_id strings (or None for city-boundary edges).
        even_side is 'left' or 'right'.
    """
    tree = STRtree(blocks_gdf.geometry.values)
    block_ids = blocks_gdf["block_id"].values

    OFFSET = 0.00003  # ~3 m at 49 °N latitude

    seg_to_blocks = {}
    for seg in segments:
        j1, j2 = seg["endpoints"]
        if j1 not in junctions or j2 not in junctions:
            continue

        p1, p2 = junctions[j1], junctions[j2]
        mx = (p1[0] + p2[0]) / 2
        my = (p1[1] + p2[1]) / 2

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = math.hypot(dx, dy)
        if length < 1e-12:
            continue

        # Perpendicular unit vector (left of J1→J2)
        px, py = -dy / length, dx / length

        left_pt = Point(mx + px * OFFSET, my + py * OFFSET)
        right_pt = Point(mx - px * OFFSET, my - py * OFFSET)

        left_idx = tree.query(left_pt, predicate="intersects")
        right_idx = tree.query(right_pt, predicate="intersects")

        left_block = block_ids[left_idx[0]] if len(left_idx) > 0 else None
        right_block = block_ids[right_idx[0]] if len(right_idx) > 0 else None

        if left_block is not None or right_block is not None:
            seg_to_blocks[seg["id"]] = (
                left_block,
                right_block,
                _even_side(p1, p2),
            )

    n_both = sum(1 for a, b, _ in seg_to_blocks.values() if a and b)
    n_one = sum(
        1 for a, b, _ in seg_to_blocks.values()
        if (a is not None) != (b is not None)
    )
    logger.info(
        "Mapped %d segments to blocks (%d interior, %d boundary)",
        len(seg_to_blocks), n_both, n_one,
    )
    return seg_to_blocks


# ── Step 3: Geocode parcels to blocks ─────────────────────────────

def _build_address_index(segments):
    """Build lookup: canonical_street → sorted list of
    (civic_low, civic_high, segment_id).
    """
    index = defaultdict(list)
    for seg in segments:
        parsed = _parse_seg_hblock(seg["hblock"])
        if not parsed:
            continue
        low, high, street = parsed
        key = _canonicalize_street(street)
        index[key].append((low, high, seg["id"]))

    for key in index:
        index[key].sort()

    return dict(index)


def _match_parcel_to_segment(civic_num, street_key, address_index):
    """Match a civic number to a segment on the same canonical street.

    Tries exact-range first; falls back to the nearest segment.
    Returns segment_id or None.
    """
    entries = address_index.get(street_key)
    if entries is None:
        return None

    # Exact range match
    for low, high, seg_id in entries:
        if low <= civic_num <= high:
            return seg_id

    # Nearest segment on the same street (by range midpoint distance)
    best_dist = float("inf")
    best_seg = None
    for low, high, seg_id in entries:
        dist = min(abs(civic_num - low), abs(civic_num - high))
        if dist < best_dist:
            best_dist = dist
            best_seg = seg_id
    return best_seg


def _geocode_parcels(tax_path, address_index, seg_to_blocks):
    """Read property-tax file and assign each parcel to a block.

    Parcel → segment (via address matching) → block (via even/odd side).

    The even/odd assignment uses Vancouver's convention (even addresses
    on the south/east side of streets).  For the ~50 % of segments where
    the J1→J2 direction happens to align with this convention the
    assignment is exact; for the remainder it is systematically swapped,
    producing a conservative (smoothing) effect on inter-block contrast.
    """
    parcels = []
    stats = {
        "total": 0, "no_address": 0, "matched_seg": 0,
        "seg_not_in_blocks": 0, "assigned": 0, "street_miss": 0,
    }

    with open(tax_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter=";")
        for i, row in enumerate(reader):
            stats["total"] += 1

            if (i + 1) % 250_000 == 0:
                logger.info("  … processed %d / ~1.55 M tax records", i + 1)

            # ── Parse address ──
            civic_str = (row.get("FROM_CIVIC_NUMBER") or "").strip()
            if not civic_str:
                civic_str = (row.get("TO_CIVIC_NUMBER") or "").strip()
            street = (row.get("STREET_NAME") or "").strip()

            if not civic_str or not street:
                stats["no_address"] += 1
                continue
            try:
                civic_num = int(civic_str)
            except ValueError:
                stats["no_address"] += 1
                continue

            # ── Match to segment ──
            street_key = _canonicalize_street(street)
            seg_id = _match_parcel_to_segment(civic_num, street_key, address_index)
            if seg_id is None:
                stats["street_miss"] += 1
                continue
            stats["matched_seg"] += 1

            # ── Assign to block ──
            if seg_id not in seg_to_blocks:
                stats["seg_not_in_blocks"] += 1
                continue

            left_block, right_block, ev_side = seg_to_blocks[seg_id]

            is_even = (civic_num % 2 == 0)
            if is_even:
                block_id = left_block if ev_side == "left" else right_block
            else:
                block_id = right_block if ev_side == "left" else left_block

            # Fallback if the chosen side is a boundary (None)
            if block_id is None:
                block_id = left_block or right_block
            if block_id is None:
                continue

            stats["assigned"] += 1

            # ── Extract attributes ──
            assessed_value = 0.0
            try:
                land = float(row.get("CURRENT_LAND_VALUE") or 0)
                improv = float(row.get("CURRENT_IMPROVEMENT_VALUE") or 0)
                assessed_value = land + improv
            except (ValueError, TypeError):
                pass

            year_built = None
            try:
                yb = (row.get("YEAR_BUILT") or "").strip()
                if yb:
                    year_built = int(yb)
            except (ValueError, TypeError):
                pass

            zoning = _classify_zoning(row.get("ZONING_DISTRICT", ""))

            parcels.append({
                "block_id": block_id,
                "assessed_value": assessed_value,
                "year_built": year_built,
                "zoning_category": zoning,
                "parcel_area_m2": None,
            })

    df = pd.DataFrame(parcels)
    match_rate = (
        stats["assigned"] / (stats["total"] - stats["no_address"]) * 100
        if (stats["total"] - stats["no_address"]) > 0 else 0
    )
    logger.info(
        "Parcel geocoding: %d total, %d assigned to blocks (%.1f%% of addressable)",
        stats["total"], stats["assigned"], match_rate,
    )
    if match_rate < 80:
        logger.warning(
            "LOW MATCH RATE (%.1f%%). Diagnostics: street_miss=%d, "
            "seg_not_in_blocks=%d, no_address=%d",
            match_rate, stats["street_miss"],
            stats["seg_not_in_blocks"], stats["no_address"],
        )
    return df, stats


# ── Step 4: Block adjacency ───────────────────────────────────────

def _derive_adjacency(seg_to_blocks):
    """Two blocks are adjacent if they share at least one segment."""
    pairs = set()
    for left, right, _ in seg_to_blocks.values():
        if left and right and left != right:
            pairs.add(tuple(sorted([left, right])))
    logger.info("Derived %d adjacency pairs", len(pairs))
    return sorted(pairs)


# ── Step 5: Block centroids ───────────────────────────────────────

def _compute_centroids(blocks_gdf):
    """Return DataFrame [block_id, lat, lon] of polygon centroids.

    Projects to UTM 10 N for an accurate centroid, then back to WGS 84.
    """
    projected = blocks_gdf.to_crs("EPSG:32610")
    c_proj = projected.geometry.centroid
    c_wgs = gpd.GeoSeries(c_proj, crs="EPSG:32610").to_crs("EPSG:4326")
    return pd.DataFrame({
        "block_id": blocks_gdf["block_id"],
        "lat": c_wgs.y,
        "lon": c_wgs.x,
    })


# ── Step 6: Format crime data ─────────────────────────────────────

def _format_crime(crime_path):
    """Standardise VPD crime data; convert UTM Zone 10 N → WGS 84."""
    transformer = Transformer.from_crs(
        "EPSG:32610", "EPSG:4326", always_xy=True,
    )

    records = []
    with open(crime_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            x = float(row.get("X") or 0)
            y = float(row.get("Y") or 0)

            lat, lon = None, None
            if x != 0 and y != 0:
                lon, lat = transformer.transform(x, y)

            records.append({
                "crime_id": i + 1,
                "type": row.get("TYPE", ""),
                "year": int(row.get("YEAR") or 0),
                "month": int(row.get("MONTH") or 0),
                "day": int(row.get("DAY") or 0),
                "hour": int(row.get("HOUR") or 0),
                "hundred_block": row.get("HUNDRED_BLOCK", ""),
                "neighbourhood": row.get("NEIGHBOURHOOD", ""),
                "lat": lat,
                "lon": lon,
            })

    df = pd.DataFrame(records)
    n_geo = int(df["lat"].notna().sum())
    logger.info(
        "Crime: %d records (%d geocoded, %d redacted)",
        len(df), n_geo, len(df) - n_geo,
    )
    return df


# ── Step 7: Map street segments ───────────────────────────────────

def _map_street_segments(segments, junctions, seg_to_blocks):
    """Build street_segments_mapped table."""
    records = []
    for seg in segments:
        j1, j2 = seg["endpoints"]
        if j1 not in junctions or j2 not in junctions:
            continue

        p1, p2 = junctions[j1], junctions[j2]
        mid_lat = (p1[1] + p2[1]) / 2
        mid_lon = (p1[0] + p2[0]) / 2

        parsed = _parse_seg_hblock(seg["hblock"])
        street_name = parsed[2] if parsed else seg["hblock"]

        left, right, _ = seg_to_blocks.get(seg["id"], (None, None, None))

        records.append({
            "segment_id": seg["id"],
            "street_name": street_name,
            "block_a": left or "",
            "block_b": right or "",
            "midpoint_lat": mid_lat,
            "midpoint_lon": mid_lon,
        })

    return pd.DataFrame(records)


# ── Orchestrator ───────────────────────────────────────────────────

def run() -> dict:
    """Run Stage 0 data preparation.  Returns the stage0_stats dict."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)

    # Locate raw files
    seg_path   = _find_raw("segments")
    jnc_path   = _find_raw("junctions")
    tax_path   = _find_raw("property_tax")
    crime_path = _find_raw("crime")
    logger.info("Raw files located:")
    logger.info("  segments     : %s", seg_path)
    logger.info("  junctions    : %s", jnc_path)
    logger.info("  property_tax : %s", tax_path)
    logger.info("  crime        : %s", crime_path)

    # ── Step 1 ── Build block polygons
    logger.info("Step 1/7  Building block polygons …")
    junctions = _load_junctions(jnc_path)
    segments  = _load_segments(seg_path)
    blocks_gdf = _build_blocks(junctions, segments)
    blocks_gdf.to_file(DERIVED_DIR / "blocks.geojson", driver="GeoJSON")
    logger.info("  → %d blocks saved to blocks.geojson", len(blocks_gdf))

    # ── Step 2 ── Map segments to block pairs
    logger.info("Step 2/7  Mapping segments to block pairs …")
    seg_to_blocks = _map_segments_to_blocks(segments, junctions, blocks_gdf)

    # ── Step 3 ── Geocode parcels
    logger.info("Step 3/7  Geocoding parcels from property-tax data …")
    address_index = _build_address_index(segments)
    parcels_df, parcel_stats = _geocode_parcels(
        tax_path, address_index, seg_to_blocks,
    )
    parcels_df.to_csv(DERIVED_DIR / "parcels.csv", index=False)
    logger.info("  → %d parcel rows saved to parcels.csv", len(parcels_df))

    # ── Step 4 ── Block adjacency
    logger.info("Step 4/7  Deriving block adjacency …")
    adjacency = _derive_adjacency(seg_to_blocks)
    pd.DataFrame(adjacency, columns=["block_a", "block_b"]).to_csv(
        DERIVED_DIR / "block_adjacency.csv", index=False,
    )

    # ── Step 5 ── Block centroids
    logger.info("Step 5/7  Computing block centroids …")
    centroids_df = _compute_centroids(blocks_gdf)
    centroids_df.to_csv(DERIVED_DIR / "block_centroids.csv", index=False)

    # ── Step 6 ── Crime data
    logger.info("Step 6/7  Formatting crime data …")
    crime_df = _format_crime(crime_path)
    crime_df.to_csv(DERIVED_DIR / "vpd_crime.csv", index=False)

    # ── Step 7 ── Street-segment map
    logger.info("Step 7/7  Building street-segment map …")
    seg_map_df = _map_street_segments(segments, junctions, seg_to_blocks)
    seg_map_df.to_csv(DERIVED_DIR / "street_segments_mapped.csv", index=False)

    # ── Diagnostic report ──
    blocks_with_parcels = (
        set(parcels_df["block_id"].unique()) if len(parcels_df) > 0 else set()
    )
    all_blocks = set(blocks_gdf["block_id"])
    mean_ppb = (
        parcels_df.groupby("block_id").size().mean()
        if len(parcels_df) > 0 else 0.0
    )

    stats = {
        "n_blocks":                  int(len(blocks_gdf)),
        "n_parcels_total":           int(parcel_stats["total"]),
        "n_parcels_matched":         int(parcel_stats["assigned"]),
        "n_parcels_unmatched":       int(parcel_stats["total"] - parcel_stats["assigned"]),
        "n_adjacency_pairs":         int(len(adjacency)),
        "n_crime_records":           int(len(crime_df)),
        "n_crime_geocoded":          int(crime_df["lat"].notna().sum()),
        "n_street_segments_mapped":  int(len(seg_map_df)),
        "mean_parcels_per_block":    round(float(mean_ppb), 1),
        "blocks_with_zero_parcels":  int(len(all_blocks - blocks_with_parcels)),
    }

    with open(DERIVED_DIR / "stage0_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    logger.info("Stage 0 complete.\n%s", json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    run()
