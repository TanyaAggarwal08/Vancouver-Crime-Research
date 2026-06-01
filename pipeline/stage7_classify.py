"""
pipeline/stage7_classify.py
Stage 7 - Boundary/Interior classification and persistent cluster assignment.
"""

import json
import logging
import re
from collections import defaultdict

import pandas as pd

from pipeline.config import PROCESSED_DIR

log = logging.getLogger(__name__)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def _eps_tag(eps1: float) -> str:
    val = float(eps1)
    return str(int(val)) if val.is_integer() else str(val)


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _uf_find(parent: dict[str, str], x: str) -> str:
    if parent[x] != x:
        parent[x] = _uf_find(parent, parent[x])
    return parent[x]


def _uf_union(parent: dict[str, str], rank: dict[str, int], a: str, b: str) -> str:
    ra = _uf_find(parent, a)
    rb = _uf_find(parent, b)
    if ra == rb:
        return ra
    if rank[ra] < rank[rb]:
        ra, rb = rb, ra
    parent[rb] = ra
    if rank[ra] == rank[rb]:
        rank[ra] += 1
    return ra


def run(weight_config_name: str, eps1: float) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    config = _safe_name(weight_config_name)
    eps = _eps_tag(eps1)

    graph_path = PROCESSED_DIR / f"graph_{config}_{eps}m.csv"
    threshold_path = PROCESSED_DIR / f"threshold_{config}_{eps}m.json"
    merge_tree_path = PROCESSED_DIR / f"merge_tree_{config}_{eps}m.json"

    if not threshold_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 5 threshold file: {threshold_path.name}. "
            "Run Stage 5 before Stage 7."
        )

    graph_df = pd.read_csv(graph_path)
    with open(threshold_path, encoding="utf-8") as f:
        threshold = json.load(f)
    with open(merge_tree_path, encoding="utf-8") as f:
        merge_events = json.load(f)

    required_graph = {
        "block_a", "block_b", "sharpness_weight", "segment_midpoint_lat", "segment_midpoint_lon"
    }
    miss = required_graph - set(graph_df.columns)
    if miss:
        raise ValueError(f"Missing columns in {graph_path.name}: {sorted(miss)}")

    if "eps2" not in threshold or "method" not in threshold:
        raise ValueError("Threshold file must contain eps2 and method")

    eps2 = float(threshold["eps2"])
    eps2_method = str(threshold["method"])

    blocks = sorted(set(graph_df["block_a"].astype(str)) | set(graph_df["block_b"].astype(str)))
    parent = {b: b for b in blocks}
    rank = {b: 0 for b in blocks}
    component_last_merge: dict[str, int] = {b: -1 for b in blocks}

    events_sorted = sorted(merge_events, key=lambda e: float(e.get("death_value", 0.0)))

    # Replay merges up to eps2 to reconstruct components at classification threshold.
    for ev in events_sorted:
        death = float(ev.get("death_value", 0.0))
        if death > eps2:
            break
        a_blocks = [str(x) for x in ev.get("component_a_blocks", [])]
        b_blocks = [str(x) for x in ev.get("component_b_blocks", [])]
        if not a_blocks or not b_blocks:
            continue
        ra = _uf_find(parent, a_blocks[0])
        rb = _uf_find(parent, b_blocks[0])
        if ra == rb:
            continue
        new_root = _uf_union(parent, rank, ra, rb)
        component_last_merge[new_root] = int(ev.get("merge_index", -1))

    comp_members: dict[str, list[str]] = defaultdict(list)
    for b in blocks:
        comp_members[_uf_find(parent, b)].append(b)

    # Map component -> first merge death after eps2 (survival horizon).
    comp_future_death: dict[str, float | None] = {}
    for root, members in comp_members.items():
        mset = set(members)
        next_death = None
        for ev in events_sorted:
            death = float(ev.get("death_value", 0.0))
            if death <= eps2:
                continue
            a_set = set(str(x) for x in ev.get("component_a_blocks", []))
            b_set = set(str(x) for x in ev.get("component_b_blocks", []))
            if mset & a_set or mset & b_set:
                next_death = death
                break
        comp_future_death[root] = next_death

    comp_info = {}
    for root, members in comp_members.items():
        merge_id = component_last_merge.get(root, -1)
        next_death = comp_future_death[root]
        persistence = max(0.0, float(next_death - eps2)) if next_death is not None else 0.0
        comp_info[root] = {
            "persistent_cluster_id": int(merge_id),
            "cluster_persistence": float(persistence),
            "cluster_size": int(len(members)),
        }

    block_to_root = {b: _uf_find(parent, b) for b in blocks}

    rows = []
    for row in graph_df.itertuples(index=False):
        a = str(row.block_a)
        b = str(row.block_b)
        w = float(row.sharpness_weight)
        label = "boundary" if w >= eps2 else "interior"

        ra = block_to_root.get(a, a)
        rb = block_to_root.get(b, b)

        # If edge spans two components at eps2, attach to stronger-persistence side.
        if ra == rb:
            chosen = ra
        else:
            pa = comp_info.get(ra, {"cluster_persistence": 0.0, "cluster_size": 1})
            pb = comp_info.get(rb, {"cluster_persistence": 0.0, "cluster_size": 1})
            if pa["cluster_persistence"] > pb["cluster_persistence"]:
                chosen = ra
            elif pb["cluster_persistence"] > pa["cluster_persistence"]:
                chosen = rb
            elif pa["cluster_size"] >= pb["cluster_size"]:
                chosen = ra
            else:
                chosen = rb

        info = comp_info.get(chosen, {
            "persistent_cluster_id": -1,
            "cluster_persistence": 0.0,
            "cluster_size": 1,
        })

        rows.append({
            "block_a": a,
            "block_b": b,
            "sharpness_weight": w,
            "segment_midpoint_lat": float(row.segment_midpoint_lat),
            "segment_midpoint_lon": float(row.segment_midpoint_lon),
            "label": label,
            "persistent_cluster_id": int(info["persistent_cluster_id"]),
            "cluster_persistence": float(info["cluster_persistence"]),
            "cluster_size": int(info["cluster_size"]),
        })

    out_df = pd.DataFrame(rows)
    out_path = PROCESSED_DIR / f"segments_{config}_{eps}m.csv"
    out_df.to_csv(out_path, index=False)

    n_total = int(len(out_df))
    n_boundary = int((out_df["label"] == "boundary").sum())
    n_interior = int((out_df["label"] == "interior").sum())
    pct_boundary = (100.0 * n_boundary / n_total) if n_total else 0.0

    mean_b = float(out_df.loc[out_df["label"] == "boundary", "sharpness_weight"].mean()) if n_boundary else 0.0
    mean_i = float(out_df.loc[out_df["label"] == "interior", "sharpness_weight"].mean()) if n_interior else 0.0
    n_clusters_above = int(sum(1 for v in comp_info.values() if v["cluster_persistence"] > 0.0))

    stats = {
        "eps2": eps2,
        "eps2_method": eps2_method,
        "n_boundary": n_boundary,
        "n_interior": n_interior,
        "n_total": n_total,
        "pct_boundary": float(pct_boundary),
        "mean_sharpness_boundary": mean_b,
        "mean_sharpness_interior": mean_i,
        "n_clusters_above_eps2": n_clusters_above,
    }

    stats_path = PROCESSED_DIR / f"stage7_stats_{config}_{eps}m.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if pct_boundary > 60.0:
        print(
            f"WARNING: {pct_boundary:.1f}% of segments are boundary (majority).\n"
            "This means no natural gap was found and the fallback threshold was used.\n"
            "The per-segment R ratio remains valid, but raw crime share statistics\n"
            "are less informative. Report R as the primary metric."
        )
    if pct_boundary < 10.0:
        print(
            f"WARNING: Only {pct_boundary:.1f}% of segments are boundary.\n"
            "The threshold may be too strict. Consider lowering fallback_percentile."
        )

    return stats
