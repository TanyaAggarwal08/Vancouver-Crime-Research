"""
pipeline/stage9_ratio.py
Stage 9 - Crime incidence ratios at levels 1/2/3.
"""

import json
import logging
import math
import re
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon

from pipeline.config import DERIVED_DIR, PROCESSED_DIR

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


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def _distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    d_lat = (lat1 - lat2) * 111_000.0
    d_lon = (lon1 - lon2) * 111_000.0 * math.cos(math.radians(49.2))
    return math.sqrt(d_lat ** 2 + d_lon ** 2)


def _order_cycle(edges: list[tuple[str, str]]) -> tuple[list[str], bool]:
    if not edges:
        return [], False
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)

    simple = all(len(v) == 2 for v in adj.values())
    if not simple:
        return sorted(adj.keys()), False

    start = next(iter(adj))
    ordered = [start]
    prev = None
    cur = start
    while True:
        nxts = [n for n in adj[cur] if n != prev]
        if not nxts:
            break
        nxt = nxts[0]
        if nxt == start:
            break
        ordered.append(nxt)
        prev, cur = cur, nxt
        if len(ordered) > len(adj) + 2:
            return sorted(adj.keys()), False

    return ordered, True


def _inside_blocks_from_cycle(
    cycle_edges: list[tuple[str, str]],
    block_centroids: dict[str, tuple[float, float]],
    full_block_graph_edges: list[tuple[str, str]],
) -> tuple[set[str], bool]:
    ordered_vertices, is_simple = _order_cycle(cycle_edges)

    if is_simple and len(ordered_vertices) >= 3:
        coords = []
        for b in ordered_vertices:
            if b in block_centroids:
                lat, lon = block_centroids[b]
                coords.append((lon, lat))
        if len(coords) >= 3:
            poly = Polygon(coords)
            if poly.is_valid and poly.area > 0:
                inside = set()
                for bid, (lat, lon) in block_centroids.items():
                    if poly.contains(Point(lon, lat)):
                        inside.add(bid)
                return inside, False

    # Non-simple fallback: remove cycle edges and take smallest component.
    cycle_keys = {_pair_key(a, b) for a, b in cycle_edges}
    adj = defaultdict(set)
    for a, b in full_block_graph_edges:
        if _pair_key(a, b) in cycle_keys:
            continue
        adj[a].add(b)
        adj[b].add(a)

    nodes = set(adj.keys())
    comps = []
    seen = set()
    for n in nodes:
        if n in seen:
            continue
        q = deque([n])
        seen.add(n)
        comp = {n}
        while q:
            cur = q.popleft()
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    comp.add(nxt)
                    q.append(nxt)
        comps.append(comp)

    if not comps:
        return set(), True

    inside = min(comps, key=len)
    return inside, True


def run(weight_config_name: str, eps1: float, crime_type: str) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    config = _safe_name(weight_config_name)
    eps = _eps_tag(eps1)
    ctag = _crime_tag(crime_type)

    seg_counts_path = PROCESSED_DIR / f"segment_crime_counts_{config}_{eps}m_{ctag}.csv"
    h1_loops_path = PROCESSED_DIR / f"h1_loops_{config}_{eps}m.csv"
    block_centroids_path = DERIVED_DIR / "block_centroids.csv"

    seg_df = pd.read_csv(seg_counts_path)
    cent_df = pd.read_csv(block_centroids_path)
    loops_df = pd.read_csv(h1_loops_path) if h1_loops_path.exists() else pd.DataFrame()

    req = {"block_a", "block_b", "label", "cluster_id", "cluster_persistence", "crime_count", "segment_midpoint_lat", "segment_midpoint_lon"}
    miss = req - set(seg_df.columns)
    if miss:
        raise ValueError(f"Missing columns in {seg_counts_path.name}: {sorted(miss)}")

    block_centroids = {
        str(r.block_id): (float(r.lat), float(r.lon))
        for r in cent_df.itertuples(index=False)
        if pd.notna(r.block_id) and pd.notna(r.lat) and pd.notna(r.lon)
    }

    # LEVEL 1
    eb = int((seg_df["label"] == "boundary").sum())
    ei = int((seg_df["label"] == "interior").sum())
    cb = int(seg_df.loc[seg_df["label"] == "boundary", "crime_count"].sum())
    ci = int(seg_df.loc[seg_df["label"] == "interior", "crime_count"].sum())
    rate_b = _safe_div(cb, eb)
    rate_i = _safe_div(ci, ei)
    r_val = _safe_div(rate_b, rate_i) if rate_i else 0.0
    pct_b_seg = _safe_div(100.0 * eb, eb + ei)
    pct_b_cr = _safe_div(100.0 * cb, cb + ci)
    lift = pct_b_cr - pct_b_seg

    level1 = {
        "Eb": eb,
        "Ei": ei,
        "Cb": cb,
        "Ci": ci,
        "rate_boundary": rate_b,
        "rate_interior": rate_i,
        "R": r_val,
        "pct_boundary_segments": pct_b_seg,
        "pct_crimes_on_boundary": pct_b_cr,
        "lift_pp": lift,
    }

    # LEVEL 2 per cluster
    level2 = []
    for cluster_id, grp in seg_df.groupby("cluster_id"):
        n_seg = int(len(grp))
        n_b = int((grp["label"] == "boundary").sum())
        n_i = int((grp["label"] == "interior").sum())
        c_b = int(grp.loc[grp["label"] == "boundary", "crime_count"].sum())
        c_i = int(grp.loc[grp["label"] == "interior", "crime_count"].sum())
        r_cluster = _safe_div(_safe_div(c_b, n_b), _safe_div(c_i, n_i)) if n_b and n_i and c_i else 0.0

        level2.append({
            "cluster_id": int(cluster_id) if pd.notna(cluster_id) else -1,
            "cluster_persistence": float(grp["cluster_persistence"].mean()),
            "n_segments": n_seg,
            "n_boundary_segments": n_b,
            "n_crimes": int(grp["crime_count"].sum()),
            "R_cluster": float(r_cluster),
            "centroid_lat": float(grp["segment_midpoint_lat"].mean()),
            "centroid_lon": float(grp["segment_midpoint_lon"].mean()),
        })

    level2 = sorted(level2, key=lambda x: x["cluster_persistence"], reverse=True)

    # LEVEL 3 per loop
    full_edges = [
        (str(r.block_a), str(r.block_b))
        for r in seg_df.itertuples(index=False)
    ]

    level3 = []
    if not loops_df.empty and {"loop_id", "persistence", "loop_centroid_lat", "loop_centroid_lon", "representative_cycle"}.issubset(loops_df.columns):
        for row in loops_df.itertuples(index=False):
            loop_id = int(row.loop_id)
            loop_persistence = float(row.persistence)
            c_lat = float(row.loop_centroid_lat)
            c_lon = float(row.loop_centroid_lon)

            try:
                cyc = json.loads(row.representative_cycle)
                cyc_edges = [(_pair_key(str(e[0]), str(e[1]))[0], _pair_key(str(e[0]), str(e[1]))[1]) for e in cyc]
            except Exception:
                cyc_edges = []

            inside_blocks, nonsimple = _inside_blocks_from_cycle(cyc_edges, block_centroids, full_edges)

            inside_mask = seg_df.apply(
                lambda r: str(r["block_a"]) in inside_blocks and str(r["block_b"]) in inside_blocks,
                axis=1,
            )

            outside_nearby_mask = seg_df.apply(
                lambda r: (
                    (str(r["block_a"]) not in inside_blocks and str(r["block_b"]) not in inside_blocks)
                    and (
                        _distance_m(float(r["segment_midpoint_lat"]), float(r["segment_midpoint_lon"]), c_lat, c_lon) <= 200.0
                    )
                ),
                axis=1,
            )

            crimes_inside = int(seg_df.loc[inside_mask, "crime_count"].sum())
            crimes_outside = int(seg_df.loc[outside_nearby_mask, "crime_count"].sum())
            ratio = _safe_div(crimes_inside, crimes_outside) if crimes_outside > 0 else None

            level3.append({
                "loop_id": loop_id,
                "loop_persistence": loop_persistence,
                "crimes_inside": crimes_inside,
                "crimes_outside_nearby": crimes_outside,
                "crime_ratio_inside_outside": ratio,
                "centroid_lat": c_lat,
                "centroid_lon": c_lon,
                "note": "non-simple cycle approximation" if nonsimple else "",
            })

    result = {
        "level1": level1,
        "level2": level2,
        "level3": level3,
    }

    out_path = PROCESSED_DIR / f"ratio_results_{config}_{eps}m_{ctag}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    top5 = level2[:5]
    top5_txt = "\n".join(
        f"{x['cluster_id']:>6} | {x['cluster_persistence']:.4f} | {x['R_cluster']:.3f} | ({x['centroid_lat']:.4f}, {x['centroid_lon']:.4f})"
        for x in top5
    ) or "(no clusters)"

    max_ratio_item = None
    valid_ratios = [x for x in level3 if x["crime_ratio_inside_outside"] is not None]
    if valid_ratios:
        max_ratio_item = max(valid_ratios, key=lambda x: x["crime_ratio_inside_outside"])

    print(
        "═══ LEVEL 1 RESULTS ═══\n"
        f"Boundary segments: {eb} ({pct_b_seg:.1f}% of network)\n"
        f"Interior segments: {ei}\n"
        f"Boundary crimes: {cb}\n"
        f"Interior crimes: {ci}\n"
        f"Rate boundary: {rate_b:.4f} crimes/segment\n"
        f"Rate interior: {rate_i:.4f} crimes/segment\n"
        f"R = {r_val:.3f}\n"
        f"Lift = {lift:+.1f} percentage points\n"
        "═══ LEVEL 2 SUMMARY ═══\n"
        "Top 5 clusters by persistence:\n"
        f"{top5_txt}\n\n"
        "═══ LEVEL 3 SUMMARY ═══\n"
        f"Persistent H1 loops found: {len(level3)}\n"
        + (
            f"Highest crime ratio inside/outside: {max_ratio_item['crime_ratio_inside_outside']:.2f}x "
            f"at ({max_ratio_item['centroid_lat']:.4f}, {max_ratio_item['centroid_lon']:.4f})"
            if max_ratio_item
            else "Highest crime ratio inside/outside: undefined"
        )
    )

    return result
