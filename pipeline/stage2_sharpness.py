"""
pipeline/stage2_sharpness.py
Stage 2 - Sharpness Weights

For every spatially adjacent block pair, computes socioeconomic
sharpness as a weighted Euclidean distance across:

    - normalized property value difference (delta_v)
    - normalized building age difference (delta_a)
    - zoning-vector L2 difference (delta_z_l2)

Input:
    data/processed/block_attributes.csv
    data/derived/block_adjacency.csv

Outputs:
    data/processed/sharpness_{weight_config_name}.csv
    data/processed/stage2_stats_{weight_config_name}.json
"""

import json
import logging
import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from pipeline.config import DERIVED_DIR, PROCESSED_DIR, WEIGHT_CONFIGS

log = logging.getLogger(__name__)


def _validate_weight_sum(alpha: float, beta: float, gamma: float) -> None:
    total = alpha + beta + gamma
    if abs(total - 1.0) >= 1e-9:
        raise ValueError(
            "Invalid weights: alpha + beta + gamma must equal 1.0. "
            "These weights form a convex combination in the weighted "
            "Euclidean distance; violating this breaks comparability "
            "and the theoretical sharpness bounds."
        )


def _resolve_weight_configs(
    weight_config_name: str,
    alpha: float,
    beta: float,
    gamma: float,
) -> Dict[str, Tuple[float, float, float]]:
    custom_given = any(v is not None for v in (alpha, beta, gamma))

    if custom_given:
        if any(v is None for v in (alpha, beta, gamma)):
            raise ValueError(
                "Custom weights require all three values: alpha, beta, gamma."
            )
        config_name = weight_config_name if weight_config_name != "all" else "Custom"
        return {config_name: (float(alpha), float(beta), float(gamma))}

    if weight_config_name == "all":
        return {name: tuple(vals) for name, vals in WEIGHT_CONFIGS.items()}

    if weight_config_name in WEIGHT_CONFIGS:
        return {weight_config_name: tuple(WEIGHT_CONFIGS[weight_config_name])}

    raise ValueError(
        f"Unknown weight_config_name '{weight_config_name}'. "
        f"Expected one of {list(WEIGHT_CONFIGS.keys())}, 'all', "
        "or provide explicit alpha/beta/gamma."
    )


def _parse_zoning_vector(raw: str, block_id: str) -> np.ndarray:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid z_vec JSON for block {block_id}: {exc}") from exc

    vec = np.asarray(parsed, dtype=float)
    if vec.ndim != 1:
        raise ValueError(f"z_vec for block {block_id} must be a 1-D vector.")
    return vec


def _series_stats(values: pd.Series) -> Dict[str, float]:
    if values.empty:
        return {
            "sharpness_min": None,
            "sharpness_max": None,
            "sharpness_mean": None,
            "sharpness_median": None,
            "sharpness_p75": None,
            "sharpness_p90": None,
            "sharpness_p95": None,
        }

    return {
        "sharpness_min": float(values.min()),
        "sharpness_max": float(values.max()),
        "sharpness_mean": float(values.mean()),
        "sharpness_median": float(values.median()),
        "sharpness_p75": float(values.quantile(0.75)),
        "sharpness_p90": float(values.quantile(0.90)),
        "sharpness_p95": float(values.quantile(0.95)),
    }


def run(
    weight_config_name: str = "all",
    alpha: float = None,
    beta: float = None,
    gamma: float = None,
) -> dict:
    """
    If weight_config_name is a key in config.WEIGHT_CONFIGS, use those weights.
    If weight_config_name == "all", run all four standard configs.
    If alpha/beta/gamma provided explicitly, use those (custom config).
    Returns dict of {config_name: stats_dict}.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    attrs_path = PROCESSED_DIR / "block_attributes.csv"
    adj_path = DERIVED_DIR / "block_adjacency.csv"

    attrs_df = pd.read_csv(attrs_path)
    adjacency_df = pd.read_csv(adj_path)

    required_attr_cols = {"block_id", "v_hat", "a_hat", "z_vec"}
    required_adj_cols = {"block_a", "block_b"}

    missing_attr = required_attr_cols - set(attrs_df.columns)
    missing_adj = required_adj_cols - set(adjacency_df.columns)

    if missing_attr:
        raise ValueError(
            f"Missing required columns in {attrs_path.name}: {sorted(missing_attr)}"
        )
    if missing_adj:
        raise ValueError(
            f"Missing required columns in {adj_path.name}: {sorted(missing_adj)}"
        )

    block_lookup = {}
    z_dim = None

    for row in attrs_df.itertuples(index=False):
        block_id = row.block_id
        z_vec = _parse_zoning_vector(row.z_vec, block_id)

        if z_dim is None:
            z_dim = len(z_vec)
        elif len(z_vec) != z_dim:
            raise ValueError(
                f"Inconsistent z_vec length for block {block_id}: "
                f"expected {z_dim}, got {len(z_vec)}"
            )

        block_lookup[block_id] = (float(row.v_hat), float(row.a_hat), z_vec)

    config_map = _resolve_weight_configs(weight_config_name, alpha, beta, gamma)
    all_results = {}

    for config_name, (cfg_alpha, cfg_beta, cfg_gamma) in config_map.items():
        _validate_weight_sum(cfg_alpha, cfg_beta, cfg_gamma)

        rows = []
        unknown_blocks = set()

        for edge in adjacency_df.itertuples(index=False):
            block_a = edge.block_a
            block_b = edge.block_b

            if block_a not in block_lookup or block_b not in block_lookup:
                unknown_blocks.update(
                    b for b in (block_a, block_b) if b not in block_lookup
                )
                continue

            v_a, a_a, z_a = block_lookup[block_a]
            v_b, a_b, z_b = block_lookup[block_b]

            if len(z_a) != len(z_b):
                raise ValueError(
                    f"Zoning vector length mismatch for pair ({block_a}, {block_b})."
                )

            delta_v = v_a - v_b
            delta_a = a_a - a_b
            delta_z_l2 = float(np.linalg.norm(z_a - z_b))

            sharpness_weight = math.sqrt(
                (cfg_alpha * (delta_v ** 2))
                + (cfg_beta * (delta_a ** 2))
                + (cfg_gamma * (delta_z_l2 ** 2))
            )

            rows.append(
                {
                    "block_a": block_a,
                    "block_b": block_b,
                    "delta_v": delta_v,
                    "delta_a": delta_a,
                    "delta_z_l2": delta_z_l2,
                    "sharpness_weight": sharpness_weight,
                }
            )

        if unknown_blocks:
            sample = sorted(unknown_blocks)[:5]
            log.warning(
                "Skipped %d unknown blocks from adjacency file. Sample: %s",
                len(unknown_blocks),
                sample,
            )

        out_df = pd.DataFrame(
            rows,
            columns=[
                "block_a",
                "block_b",
                "delta_v",
                "delta_a",
                "delta_z_l2",
                "sharpness_weight",
            ],
        )

        w_max_theoretical = math.sqrt(
            (cfg_alpha * 1.0) + (cfg_beta * 1.0) + (cfg_gamma * 2.0)
        )

        if not out_df.empty:
            high_count = int(
                (out_df["sharpness_weight"] > (w_max_theoretical * 1.01)).sum()
            )
            if high_count > 0:
                log.warning(
                    "%s: %d sharpness values exceed theoretical max by >1%%. "
                    "Possible Stage 1 normalization bug.",
                    config_name,
                    high_count,
                )

            min_w = float(out_df["sharpness_weight"].min())
            max_w = float(out_df["sharpness_weight"].max())
            print(
                f"[{config_name}] sharpness range: [{min_w:.6f}, {max_w:.6f}] "
                f"(theoretical max: {w_max_theoretical:.6f})"
            )
        else:
            print(
                f"[{config_name}] sharpness range: [nan, nan] "
                f"(theoretical max: {w_max_theoretical:.6f})"
            )

        sharpness_path = PROCESSED_DIR / f"sharpness_{config_name}.csv"
        out_df.to_csv(sharpness_path, index=False)

        stats = {
            "weight_config": config_name,
            "alpha": float(cfg_alpha),
            "beta": float(cfg_beta),
            "gamma": float(cfg_gamma),
            "n_adjacent_pairs": int(len(out_df)),
            **_series_stats(out_df["sharpness_weight"]),
            "w_max_theoretical": float(w_max_theoretical),
        }

        stats_path = PROCESSED_DIR / f"stage2_stats_{config_name}.json"
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

        all_results[config_name] = stats

        print(
            f"Stage 2 complete [{config_name}]: {len(out_df)} adjacent pairs processed."
        )

    return all_results
