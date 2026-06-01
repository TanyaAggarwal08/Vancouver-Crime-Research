"""
pipeline/stage4_h0_persistence.py
Stage 4 - H0 Persistence with Spatial Merge Tree

Computes H0 persistent homology on the weighted spatial graph using
Union-Find. Produces:
1) Persistence diagram rows (death values + merge metadata)
2) Full merge tree with component membership and centroids
3) Betti curve over 500 thresholds
4) Stage 4 summary stats

Input:
    data/processed/graph_{weight_config}_{eps1}m.csv

Outputs:
    data/processed/persistence_h0_{weight_config}_{eps1}m.csv
    data/processed/merge_tree_{weight_config}_{eps1}m.json
    data/processed/betti_curve_{weight_config}_{eps1}m.csv
    data/processed/stage4_stats_{weight_config}_{eps1}m.json
"""

import json
import logging
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from pipeline.config import PROCESSED_DIR

log = logging.getLogger(__name__)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def _eps_tag(eps1: float) -> str:
    eps_value = float(eps1)
    if eps_value.is_integer():
        return str(int(eps_value))
    return str(eps_value)


def run(weight_config_name: str, eps1: float) -> dict:
    """Returns stage4_stats dict."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    config_safe = _safe_name(weight_config_name)
    eps_tag = _eps_tag(eps1)

    graph_path = PROCESSED_DIR / f"graph_{config_safe}_{eps_tag}m.csv"
    graph_df = pd.read_csv(graph_path)

    required_cols = {
        "block_a",
        "block_b",
        "centroid_lat_a",
        "centroid_lon_a",
        "centroid_lat_b",
        "centroid_lon_b",
        "sharpness_weight",
    }
    missing_cols = required_cols - set(graph_df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing required columns in {graph_path.name}: {sorted(missing_cols)}"
        )

    graph_df["sharpness_weight"] = pd.to_numeric(
        graph_df["sharpness_weight"], errors="coerce"
    )
    finite_mask = np.isfinite(graph_df["sharpness_weight"].to_numpy())
    invalid_count = int((~finite_mask).sum())
    if invalid_count > 0:
        log.warning(
            "Dropping %d edges with non-finite sharpness_weight values.",
            invalid_count,
        )
    graph_df = graph_df.loc[finite_mask].copy()

    # STEP 1: initialize nodes and Union-Find structures
    node_centroids: Dict[str, Tuple[float, float]] = {}

    for row in graph_df.itertuples(index=False):
        a = row.block_a
        b = row.block_b

        lat_a, lon_a = float(row.centroid_lat_a), float(row.centroid_lon_a)
        lat_b, lon_b = float(row.centroid_lat_b), float(row.centroid_lon_b)

        if a in node_centroids:
            prev_lat, prev_lon = node_centroids[a]
            if abs(prev_lat - lat_a) > 1e-9 or abs(prev_lon - lon_a) > 1e-9:
                log.warning(
                    "Inconsistent centroid for %s in graph file. Using first seen value.",
                    a,
                )
        else:
            node_centroids[a] = (lat_a, lon_a)

        if b in node_centroids:
            prev_lat, prev_lon = node_centroids[b]
            if abs(prev_lat - lat_b) > 1e-9 or abs(prev_lon - lon_b) > 1e-9:
                log.warning(
                    "Inconsistent centroid for %s in graph file. Using first seen value.",
                    b,
                )
        else:
            node_centroids[b] = (lat_b, lon_b)

    nodes = sorted(node_centroids.keys())
    n_nodes = len(nodes)
    n_edges = int(len(graph_df))

    parent: Dict[str, str] = {node: node for node in nodes}
    rank_uf: Dict[str, int] = {node: 0 for node in nodes}
    component_blocks: Dict[str, List[str]] = {node: [node] for node in nodes}
    component_centroid: Dict[str, Tuple[float, float]] = {
        node: node_centroids[node] for node in nodes
    }
    component_size: Dict[str, int] = {node: 1 for node in nodes}

    # STEP 2: sort edges by filtration value (ascending sharpness)
    sorted_edges = graph_df.sort_values("sharpness_weight", ascending=True)

    def find(x: str) -> str:
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    # STEP 3: Union-Find with merge tree recording
    merge_events = []
    persistence_rows = []

    for edge in sorted_edges.itertuples(index=False):
        block_a = edge.block_a
        block_b = edge.block_b
        sharpness_w = float(edge.sharpness_weight)

        root_a = find(block_a)
        root_b = find(block_b)

        if root_a == root_b:
            continue

        # Union by rank (ensure root_a has >= rank)
        if rank_uf[root_a] < rank_uf[root_b]:
            root_a, root_b = root_b, root_a

        size_a = component_size[root_a]
        size_b = component_size[root_b]

        merged_lat = (
            (component_centroid[root_a][0] * size_a)
            + (component_centroid[root_b][0] * size_b)
        ) / (size_a + size_b)
        merged_lon = (
            (component_centroid[root_a][1] * size_a)
            + (component_centroid[root_b][1] * size_b)
        ) / (size_a + size_b)

        event = {
            "merge_index": len(merge_events),
            "death_value": sharpness_w,
            "block_a": block_a,
            "block_b": block_b,
            "component_a_id": root_a,
            "component_b_id": root_b,
            "component_a_blocks": list(component_blocks[root_a]),
            "component_b_blocks": list(component_blocks[root_b]),
            "component_a_centroid": [
                float(component_centroid[root_a][0]),
                float(component_centroid[root_a][1]),
            ],
            "component_b_centroid": [
                float(component_centroid[root_b][0]),
                float(component_centroid[root_b][1]),
            ],
            "merged_centroid": [float(merged_lat), float(merged_lon)],
            "merged_size": int(size_a + size_b),
        }
        merge_events.append(event)

        persistence_rows.append(
            {
                "death_value": sharpness_w,
                "persistence": sharpness_w,
                "component_a_id": root_a,
                "component_b_id": root_b,
                "component_a_size": int(size_a),
                "component_b_size": int(size_b),
                "merge_centroid_lat": float(merged_lat),
                "merge_centroid_lon": float(merged_lon),
                "surviving_root": root_a,
            }
        )

        parent[root_b] = root_a
        if rank_uf[root_a] == rank_uf[root_b]:
            rank_uf[root_a] += 1

        component_blocks[root_a].extend(component_blocks[root_b])
        component_centroid[root_a] = (merged_lat, merged_lon)
        component_size[root_a] = size_a + size_b

        del component_blocks[root_b]
        del component_centroid[root_b]
        del component_size[root_b]

    # STEP 4: Betti curve
    death_values = [float(e["death_value"]) for e in merge_events]
    if death_values:
        max_death = float(max(death_values))
    else:
        max_death = 0.0

    thresholds = np.linspace(0.0, max_death, 500)
    sorted_deaths_np = np.sort(np.asarray(death_values, dtype=float))

    if sorted_deaths_np.size == 0:
        n_components_series = np.full(shape=thresholds.shape, fill_value=n_nodes, dtype=int)
    else:
        # Number merged by threshold t is count(death <= t)
        merged_counts = np.searchsorted(sorted_deaths_np, thresholds, side="right")
        n_components_series = n_nodes - merged_counts

    betti_df = pd.DataFrame(
        {
            "threshold": thresholds,
            "n_components": n_components_series,
        }
    )

    # STEP 5: gap analysis
    sorted_deaths = sorted(death_values)
    if len(sorted_deaths) >= 2:
        gaps = [
            float(sorted_deaths[i + 1] - sorted_deaths[i])
            for i in range(len(sorted_deaths) - 1)
        ]
        largest_gap_idx = int(np.argmax(gaps))
        largest_gap_value = float(gaps[largest_gap_idx])
        largest_gap_location = float(sorted_deaths[largest_gap_idx])

        if len(gaps) >= 2:
            sorted_gaps_desc = sorted(gaps, reverse=True)
            second_largest_gap = float(sorted_gaps_desc[1])
        else:
            second_largest_gap = 0.0
    else:
        largest_gap_value = 0.0
        largest_gap_location = float(sorted_deaths[0]) if len(sorted_deaths) == 1 else 0.0
        second_largest_gap = 0.0
        log.warning(
            "Insufficient merge events for robust gap analysis (n=%d).", len(sorted_deaths)
        )

    # STEP 6: save outputs
    persistence_df = pd.DataFrame(
        persistence_rows,
        columns=[
            "death_value",
            "persistence",
            "component_a_id",
            "component_b_id",
            "component_a_size",
            "component_b_size",
            "merge_centroid_lat",
            "merge_centroid_lon",
            "surviving_root",
        ],
    )

    persistence_path = PROCESSED_DIR / f"persistence_h0_{config_safe}_{eps_tag}m.csv"
    persistence_df.to_csv(persistence_path, index=False)

    merge_tree_path = PROCESSED_DIR / f"merge_tree_{config_safe}_{eps_tag}m.json"
    merge_tree_path.write_text(json.dumps(merge_events, indent=2), encoding="utf-8")

    betti_path = PROCESSED_DIR / f"betti_curve_{config_safe}_{eps_tag}m.csv"
    betti_df.to_csv(betti_path, index=False)

    n_merge_events = len(merge_events)
    n_components_final = int(n_nodes - n_merge_events)

    if death_values:
        persistence_min = float(np.min(death_values))
        persistence_max = float(np.max(death_values))
        persistence_mean = float(np.mean(death_values))
        persistence_p75 = float(np.quantile(death_values, 0.75))
    else:
        persistence_min = 0.0
        persistence_max = 0.0
        persistence_mean = 0.0
        persistence_p75 = 0.0

    stage4_stats = {
        "n_nodes": int(n_nodes),
        "n_edges": int(n_edges),
        "n_merge_events": int(n_merge_events),
        "n_components_final": int(n_components_final),
        "persistence_min": persistence_min,
        "persistence_max": persistence_max,
        "persistence_mean": persistence_mean,
        "persistence_p75": persistence_p75,
        "largest_gap_value": float(largest_gap_value),
        "largest_gap_location": float(largest_gap_location),
        "second_largest_gap": float(second_largest_gap),
    }

    stats_path = PROCESSED_DIR / f"stage4_stats_{config_safe}_{eps_tag}m.json"
    stats_path.write_text(json.dumps(stage4_stats, indent=2), encoding="utf-8")

    print(
        f"Stage 4 complete: {n_merge_events} merge events recorded.\n"
        f"Largest gap: {largest_gap_value:.4f} at threshold {largest_gap_location:.4f}.\n"
        "Merge tree saved with full block membership lists."
    )

    return stage4_stats
