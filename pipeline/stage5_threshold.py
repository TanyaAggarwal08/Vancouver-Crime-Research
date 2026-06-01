"""
pipeline/stage5_threshold.py
Stage 5 - Automatic eps2 threshold derivation from H0 persistence gaps.
"""

import json
import re

import numpy as np
import pandas as pd

from pipeline.config import PROCESSED_DIR


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def _eps_tag(eps1: float) -> str:
    val = float(eps1)
    return str(int(val)) if val.is_integer() else str(val)


def run(
    weight_config_name: str,
    eps1: float,
    top_trim_pct: float,
    noise_floor_percentile: float,
    min_gap_fraction: float,
    fallback_percentile: float,
) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    config = _safe_name(weight_config_name)
    eps = _eps_tag(eps1)

    persistence_path = PROCESSED_DIR / f"persistence_h0_{config}_{eps}m.csv"
    if not persistence_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 4 persistence file: {persistence_path.name}"
        )

    df = pd.read_csv(persistence_path)
    if "death_value" not in df.columns:
        raise ValueError("persistence_h0 file must contain death_value column")

    vals = pd.to_numeric(df["death_value"], errors="coerce").dropna().to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]

    if vals.size == 0:
        raise ValueError("No finite death_value entries available for threshold derivation")

    vals_sorted = np.sort(vals)

    trim_frac = max(0.0, min(100.0, float(top_trim_pct))) / 100.0
    keep_n = max(2, int(np.floor(vals_sorted.size * (1.0 - trim_frac))))
    work = vals_sorted[:keep_n]

    noise_floor = float(np.percentile(work, float(noise_floor_percentile)))
    max_work = float(work.max())
    meaningful_range = max(0.0, max_work - noise_floor)
    min_gap_required = float(meaningful_range * (float(min_gap_fraction) / 100.0))

    gaps = []
    for i in range(len(work) - 1):
        left = float(work[i])
        right = float(work[i + 1])
        gap = right - left
        qualifies = (left >= noise_floor) and (gap >= min_gap_required)
        gaps.append(
            {
                "left": left,
                "right": right,
                "gap_size": float(gap),
                "qualifies": bool(qualifies),
            }
        )

    qualifying = [g for g in gaps if g["qualifies"]]

    if qualifying:
        best = max(qualifying, key=lambda g: g["gap_size"])
        eps2 = float((best["left"] + best["right"]) / 2.0)
        method = "gap"
        gap_found = True
    else:
        eps2 = float(np.percentile(work, float(fallback_percentile)))
        method = "fallback_percentile"
        gap_found = False

    gaps_sorted = sorted(gaps, key=lambda g: g["gap_size"], reverse=True)

    threshold = {
        "eps2": eps2,
        "method": method,
        "gap_found": bool(gap_found),
        "top_trim_pct": float(top_trim_pct),
        "noise_floor_percentile": float(noise_floor_percentile),
        "noise_floor_value": float(noise_floor),
        "min_gap_fraction": float(min_gap_fraction),
        "min_gap_required": float(min_gap_required),
        "fallback_percentile": float(fallback_percentile),
        "n_values_raw": int(vals_sorted.size),
        "n_values_after_trim": int(work.size),
        "all_gaps_top20": gaps_sorted[:20],
    }

    out_path = PROCESSED_DIR / f"threshold_{config}_{eps}m.json"
    out_path.write_text(json.dumps(threshold, indent=2), encoding="utf-8")

    stats_path = PROCESSED_DIR / f"stage5_stats_{config}_{eps}m.json"
    stats_path.write_text(json.dumps(threshold, indent=2), encoding="utf-8")

    print(
        f"Stage 5 complete: eps2={eps2:.4f} via {method}. "
        f"Gap found={gap_found}."
    )

    return threshold
