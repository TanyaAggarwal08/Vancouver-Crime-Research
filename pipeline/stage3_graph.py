"""
pipeline/stage3_graph.py
Stage 3 - Spatial Graph

Constructs a weighted spatial adjacency graph where an edge is retained if:
1) The two blocks are adjacent (from Stage 2 sharpness edges), and
2) Their centroid distance is <= eps1 metres.

Input:
    data/processed/sharpness_{weight_config_name}.csv
    data/derived/block_centroids.csv

Outputs:
    data/processed/graph_{weight_config}_{eps1}m.csv
    data/processed/stage3_stats_{weight_config}_{eps1}m.json
"""

import json
import logging
import math
import re
from collections import deque
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd

from pipeline.config import DERIVED_DIR, PROCESSED_DIR, WEIGHT_CONFIGS

log = logging.getLogger(__name__)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def _eps_tag(eps1: float) -> str:
    return str(int(eps1)) if float(eps1).is_integer() else str(eps1)


def _distance_metres(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    d_lat = (lat_a - lat_b) * 111_000.0
    d_lon = (lon_a - lon_b) * 111_000.0 * math.cos(math.radians(49.2))
    return math.sqrt((d_lat ** 2) + (d_lon ** 2))


def _graph_components(
    node_ids: Iterable[str],
    edge_pairs: Iterable[Tuple[str, str]],
) -> Tuple[int, bool]:
    adjacency: Dict[str, Set[str]] = {node_id: set() for node_id in node_ids}

    for a, b in edge_pairs:
        if a in adjacency and b in adjacency:
            adjacency[a].add(b)
            adjacency[b].add(a)

    visited: Set[str] = set()
    n_components = 0

    for start in adjacency:
        if start in visited:
            continue
        n_components += 1
        q = deque([start])
        visited.add(start)

        while q:
            cur = q.popleft()
            for nxt in adjacency[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)

    graph_connected = n_components == 1 if adjacency else False
    return n_components, graph_connected


def _resolve_config_names(weight_config_name: str) -> List[str]:
    if weight_config_name == "all":
        return list(WEIGHT_CONFIGS.keys())
    return [weight_config_name]


def run(weight_config_name: str, eps1: float, eps1_list: list = None) -> dict:
    """
    If eps1_list provided, run for each eps1 in the list.
    Returns dict of {(weight_config, eps1): stats_dict}.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    eps_values = [float(eps1)] if eps1_list is None else [float(v) for v in eps1_list]
    config_names = _resolve_config_names(weight_config_name)

    centroids_path = DERIVED_DIR / "block_centroids.csv"
    centroids_df = pd.read_csv(centroids_path)

    centroid_required = {"block_id", "lat", "lon"}
    missing_centroid = centroid_required - set(centroids_df.columns)
    if missing_centroid:
        raise ValueError(
            f"Missing required columns in {centroids_path.name}: {sorted(missing_centroid)}"
        )

    centroid_lookup = {
        row.block_id: (float(row.lat), float(row.lon))
        for row in centroids_df.itertuples(index=False)
    }

    n_nodes = len(centroid_lookup)
    results = {}

    for config_name in config_names:
        sharpness_path = PROCESSED_DIR / f"sharpness_{config_name}.csv"
        sharp_df = pd.read_csv(sharpness_path)

        sharp_required = {"block_a", "block_b", "sharpness_weight"}
        missing_sharp = sharp_required - set(sharp_df.columns)
        if missing_sharp:
            raise ValueError(
                f"Missing required columns in {sharpness_path.name}: {sorted(missing_sharp)}"
            )

        for eps_value in eps_values:
            rows = []
            missing_centroid_count = 0

            for edge in sharp_df.itertuples(index=False):
                block_a = edge.block_a
                block_b = edge.block_b

                if block_a not in centroid_lookup or block_b not in centroid_lookup:
                    missing_centroid_count += 1
                    continue

                lat_a, lon_a = centroid_lookup[block_a]
                lat_b, lon_b = centroid_lookup[block_b]

                distance_m = _distance_metres(lat_a, lon_a, lat_b, lon_b)
                if distance_m > eps_value:
                    continue

                rows.append(
                    {
                        "block_a": block_a,
                        "block_b": block_b,
                        "centroid_lat_a": lat_a,
                        "centroid_lon_a": lon_a,
                        "centroid_lat_b": lat_b,
                        "centroid_lon_b": lon_b,
                        "distance_m": distance_m,
                        "sharpness_weight": float(edge.sharpness_weight),
                        "segment_midpoint_lat": (lat_a + lat_b) / 2.0,
                        "segment_midpoint_lon": (lon_a + lon_b) / 2.0,
                    }
                )

            if missing_centroid_count > 0:
                log.warning(
                    "%s @ %.1fm: skipped %d edges due to missing centroids.",
                    config_name,
                    eps_value,
                    missing_centroid_count,
                )

            out_df = pd.DataFrame(
                rows,
                columns=[
                    "block_a",
                    "block_b",
                    "centroid_lat_a",
                    "centroid_lon_a",
                    "centroid_lat_b",
                    "centroid_lon_b",
                    "distance_m",
                    "sharpness_weight",
                    "segment_midpoint_lat",
                    "segment_midpoint_lon",
                ],
            )

            n_edges = int(len(out_df))
            degree = {node_id: 0 for node_id in centroid_lookup}
            edge_pairs: List[Tuple[str, str]] = []

            for row in out_df.itertuples(index=False):
                degree[row.block_a] += 1
                degree[row.block_b] += 1
                edge_pairs.append((row.block_a, row.block_b))

            n_isolated_nodes = int(sum(1 for d in degree.values() if d == 0))
            mean_degree = (2.0 * n_edges / n_nodes) if n_nodes > 0 else 0.0

            n_components, graph_connected = _graph_components(
                centroid_lookup.keys(),
                edge_pairs,
            )

            if n_nodes > 0 and n_isolated_nodes > (0.05 * n_nodes):
                health_status = "fragmented"
                print(
                    "WARNING: More than 5% of blocks are isolated. "
                    "Consider increasing eps1. "
                    f"Current eps1 = {eps_value}m. Typical Vancouver block "
                    "spacing is 80-120m."
                )
            elif mean_degree > 10:
                health_status = "over-connected"
                print(
                    "WARNING: Mean degree "
                    f"{mean_degree:.1f} suggests eps1 may be too large. "
                    "Blocks more than one street apart are being connected."
                )
            else:
                health_status = "healthy"
                print(
                    "INFO: Graph healthy. "
                    f"{n_nodes} nodes, {n_edges} edges, "
                    f"mean degree {mean_degree:.1f}."
                )

            config_safe = _safe_name(config_name)
            eps_tag = _eps_tag(eps_value)

            out_csv = PROCESSED_DIR / f"graph_{config_safe}_{eps_tag}m.csv"
            out_df.to_csv(out_csv, index=False)

            stats = {
                "eps1_metres": float(eps_value),
                "weight_config": config_name,
                "n_nodes": int(n_nodes),
                "n_edges": int(n_edges),
                "n_isolated_nodes": int(n_isolated_nodes),
                "mean_degree": float(mean_degree),
                "graph_connected": bool(graph_connected),
                "n_components": int(n_components),
                "health_status": health_status,
            }

            stats_path = PROCESSED_DIR / f"stage3_stats_{config_safe}_{eps_tag}m.json"
            stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

            result_key = f"{config_name}|{float(eps_value)}"
            results[result_key] = stats

    # Dashboard runs one config/eps1 at a time; return direct stats for JSON-safe persistence.
    if len(results) == 1:
        return next(iter(results.values()))

    return results
