"""
pipeline/stage8_crime_mapping.py
Stage 8 - Crime-to-segment mapping and label join.
"""

import json
import logging
import re

import numpy as np
import pandas as pd

from pipeline.config import DERIVED_DIR, MATCH_RATE_WARNING_THRESHOLD, PROCESSED_DIR

log = logging.getLogger(__name__)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def _eps_tag(eps1: float) -> str:
    val = float(eps1)
    return str(int(val)) if val.is_integer() else str(val)


def _crime_tag(crime_type: str) -> str:
    return _safe_name(crime_type)


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _normalize_street_name(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = name.upper().strip()
    s = re.sub(r"[.,]", "", s)
    s = re.sub(r"\s+", " ", s)

    token_map = {
        "STREET": "ST", "ST": "ST",
        "AVENUE": "AVE", "AVE": "AVE", "AV": "AVE",
        "DRIVE": "DR", "DR": "DR",
        "BOULEVARD": "BLVD", "BLVD": "BLVD",
        "ROAD": "RD", "RD": "RD",
        "COURT": "CT", "CRT": "CT", "CT": "CT",
        "PLACE": "PL", "PL": "PL",
        "LANE": "LN", "LN": "LN",
    }

    parts = []
    for tok in s.split():
        parts.append(token_map.get(tok, tok))
    return " ".join(parts)


def _parse_crime_hundred_block(raw: str) -> tuple[int | None, str]:
    if not isinstance(raw, str):
        return None, ""
    s = raw.upper().strip()
    if not s or "OFFSET TO PROTECT PRIVACY" in s:
        return None, ""
    s = s.replace(" BLOCK", "")
    m = re.match(r"(\d+)\s+(.+)", s)
    if not m:
        return None, ""
    num = int(m.group(1))
    hundred_prefix = (num // 100) * 100
    street = _normalize_street_name(m.group(2))
    return hundred_prefix, street


def _nearest_segment(lat: float, lon: float, seg_lat: np.ndarray, seg_lon: np.ndarray) -> int:
    d2 = (seg_lat - lat) ** 2 + (seg_lon - lon) ** 2
    return int(np.argmin(d2))


def run(weight_config_name: str, eps1: float, crime_type: str, use_fallback_matches: bool = True) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    config = _safe_name(weight_config_name)
    eps = _eps_tag(eps1)
    ctag = _crime_tag(crime_type)

    crime_path = DERIVED_DIR / "vpd_crime.csv"
    mapped_path = DERIVED_DIR / "street_segments_mapped.csv"
    segs_path = PROCESSED_DIR / f"segments_{config}_{eps}m.csv"

    crimes = pd.read_csv(crime_path)
    mapped = pd.read_csv(mapped_path)
    segs = pd.read_csv(segs_path)

    req_crimes = {"crime_id", "type", "hundred_block", "lat", "lon"}
    req_mapped = {"segment_id", "street_name", "block_a", "block_b", "midpoint_lat", "midpoint_lon"}
    req_segs = {
        "block_a", "block_b", "label", "persistent_cluster_id", "cluster_persistence",
        "sharpness_weight", "segment_midpoint_lat", "segment_midpoint_lon"
    }
    if req_crimes - set(crimes.columns):
        raise ValueError(f"Missing columns in {crime_path.name}: {sorted(req_crimes - set(crimes.columns))}")
    if req_mapped - set(mapped.columns):
        raise ValueError(f"Missing columns in {mapped_path.name}: {sorted(req_mapped - set(mapped.columns))}")
    if req_segs - set(segs.columns):
        raise ValueError(f"Missing columns in {segs_path.name}: {sorted(req_segs - set(segs.columns))}")

    # crime_type filter by case-insensitive substring.
    mask = crimes["type"].astype(str).str.contains(str(crime_type), case=False, regex=False)
    crimes_f = crimes.loc[mask].copy()

    mapped["street_norm"] = mapped["street_name"].astype(str).map(_normalize_street_name)
    street_to_indices = {}
    for i, sname in enumerate(mapped["street_norm"]):
        street_to_indices.setdefault(sname, []).append(i)

    seg_pair_to_meta = {}
    for row in segs.itertuples(index=False):
        key = _pair_key(str(row.block_a), str(row.block_b))
        seg_pair_to_meta[key] = {
            "label": str(row.label),
            "cluster_id": int(row.persistent_cluster_id),
            "cluster_persistence": float(row.cluster_persistence),
            "sharpness_weight": float(row.sharpness_weight),
            "segment_midpoint_lat": float(row.segment_midpoint_lat),
            "segment_midpoint_lon": float(row.segment_midpoint_lon),
        }

    seg_lat = pd.to_numeric(mapped["midpoint_lat"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    seg_lon = pd.to_numeric(mapped["midpoint_lon"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    mapped_rows = []
    direct = tie = fallback = unmatched = 0

    for row in crimes_f.itertuples(index=False):
        crime_id = int(row.crime_id)
        hb = str(row.hundred_block) if isinstance(row.hundred_block, str) else ""
        lat = float(row.lat) if pd.notna(row.lat) else np.nan
        lon = float(row.lon) if pd.notna(row.lon) else np.nan

        _, street_norm = _parse_crime_hundred_block(hb)
        candidates = street_to_indices.get(street_norm, []) if street_norm else []

        chosen_idx = None
        method = None

        if len(candidates) == 1:
            chosen_idx = candidates[0]
            method = "direct"
            direct += 1
        elif len(candidates) > 1:
            if np.isfinite(lat) and np.isfinite(lon):
                local_lat = seg_lat[candidates]
                local_lon = seg_lon[candidates]
                local_best = int(np.argmin((local_lat - lat) ** 2 + (local_lon - lon) ** 2))
                chosen_idx = candidates[local_best]
                method = "proximity_tiebreak"
                tie += 1
            else:
                method = "unmatched"
        else:
            if use_fallback_matches and np.isfinite(lat) and np.isfinite(lon):
                chosen_idx = _nearest_segment(lat, lon, seg_lat, seg_lon)
                method = "fallback_spatial"
                fallback += 1
            else:
                method = "unmatched"

        if chosen_idx is None:
            unmatched += 1
            mapped_rows.append({
                "crime_id": crime_id,
                "segment_id": None,
                "block_a": None,
                "block_b": None,
                "match_method": "unmatched",
                "label": None,
                "cluster_id": None,
                "cluster_persistence": None,
            })
            continue

        srow = mapped.iloc[chosen_idx]
        a = str(srow["block_a"]) if pd.notna(srow["block_a"]) else ""
        b = str(srow["block_b"]) if pd.notna(srow["block_b"]) else ""
        key = _pair_key(a, b)
        meta = seg_pair_to_meta.get(key)

        mapped_rows.append({
            "crime_id": crime_id,
            "segment_id": int(srow["segment_id"]),
            "block_a": a,
            "block_b": b,
            "match_method": method,
            "label": meta["label"] if meta else None,
            "cluster_id": int(meta["cluster_id"]) if meta else None,
            "cluster_persistence": float(meta["cluster_persistence"]) if meta else None,
        })

    mapped_df = pd.DataFrame(mapped_rows)
    mapped_out = PROCESSED_DIR / f"crimes_mapped_{config}_{eps}m_{ctag}.csv"
    mapped_df.to_csv(mapped_out, index=False)

    counts = mapped_df.dropna(subset=["block_a", "block_b"]).groupby(["block_a", "block_b"], as_index=False).size()
    counts = counts.rename(columns={"size": "crime_count"})

    segs2 = segs.copy()
    segs2["_key"] = segs2.apply(lambda r: _pair_key(str(r["block_a"]), str(r["block_b"])), axis=1)
    counts["_key"] = counts.apply(lambda r: _pair_key(str(r["block_a"]), str(r["block_b"])), axis=1)

    joined = segs2.merge(counts[["_key", "crime_count"]], on="_key", how="left")
    joined["crime_count"] = joined["crime_count"].fillna(0).astype(int)

    out_counts = joined[[
        "block_a", "block_b", "label", "persistent_cluster_id", "cluster_persistence",
        "crime_count", "sharpness_weight", "segment_midpoint_lat", "segment_midpoint_lon"
    ]].rename(columns={"persistent_cluster_id": "cluster_id"})

    counts_out = PROCESSED_DIR / f"segment_crime_counts_{config}_{eps}m_{ctag}.csv"
    out_counts.to_csv(counts_out, index=False)

    total_input = int(len(crimes_f))
    total_matched = int((mapped_df["match_method"] != "unmatched").sum())
    direct_rate = (100.0 * direct / total_input) if total_input else 0.0

    crimes_on_boundary = int(out_counts.loc[out_counts["label"] == "boundary", "crime_count"].sum())
    crimes_on_interior = int(out_counts.loc[out_counts["label"] == "interior", "crime_count"].sum())

    stats = {
        "crime_type": str(crime_type),
        "total_input_crimes": total_input,
        "direct_matches": int(direct),
        "proximity_tiebreak": int(tie),
        "fallback_spatial": int(fallback),
        "unmatched": int(unmatched),
        "direct_match_rate_pct": float(direct_rate),
        "total_matched": int(total_matched),
        "crimes_on_boundary": crimes_on_boundary,
        "crimes_on_interior": crimes_on_interior,
    }

    stats_out = PROCESSED_DIR / f"stage8_stats_{config}_{eps}m_{ctag}.json"
    stats_out.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if (direct_rate / 100.0) < MATCH_RATE_WARNING_THRESHOLD:
        print(
            f"WARNING: Direct match rate {direct_rate:.1f}% is below threshold "
            f"{MATCH_RATE_WARNING_THRESHOLD * 100:.1f}%. This may reflect privacy-offset "
            "crime points or sparse canonical hundred-block matches."
        )

    return stats
