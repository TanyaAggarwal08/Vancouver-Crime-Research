"""
pipeline/stage10_permutation.py
Stage 10 - Permutation significance test for observed boundary ratio R.
"""

import json
import math
import re

import numpy as np
import pandas as pd

from pipeline.config import PROCESSED_DIR


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def _eps_tag(eps1: float) -> str:
    val = float(eps1)
    return str(int(val)) if val.is_integer() else str(val)


def _crime_tag(crime_type: str) -> str:
    return _safe_name(crime_type)


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def _compute_r(labels: np.ndarray, crimes: np.ndarray) -> float:
    boundary_mask = labels == "boundary"
    interior_mask = labels == "interior"

    eb = int(boundary_mask.sum())
    ei = int(interior_mask.sum())

    cb = float(crimes[boundary_mask].sum()) if eb else 0.0
    ci = float(crimes[interior_mask].sum()) if ei else 0.0

    rate_b = _safe_div(cb, eb)
    rate_i = _safe_div(ci, ei)

    if rate_i <= 0.0:
        return 0.0
    return float(rate_b / rate_i)


def run(
    weight_config_name: str,
    eps1: float,
    crime_type: str,
    n_permutations: int,
    random_seed: int = 42,
) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    config = _safe_name(weight_config_name)
    eps = _eps_tag(eps1)
    ctag = _crime_tag(crime_type)

    seg_counts_path = PROCESSED_DIR / f"segment_crime_counts_{config}_{eps}m_{ctag}.csv"
    ratio_path = PROCESSED_DIR / f"ratio_results_{config}_{eps}m_{ctag}.json"

    seg = pd.read_csv(seg_counts_path)
    ratio = json.loads(ratio_path.read_text(encoding="utf-8"))

    required = {"label", "crime_count"}
    miss = required - set(seg.columns)
    if miss:
        raise ValueError(f"Missing columns in {seg_counts_path.name}: {sorted(miss)}")

    observed_r = float((ratio.get("level1") or {}).get("R", 0.0))

    labels = seg["label"].astype(str).to_numpy()
    crimes = pd.to_numeric(seg["crime_count"], errors="coerce").fillna(0).to_numpy(dtype=float)

    n_perm = int(n_permutations)
    if n_perm <= 0:
        raise ValueError("n_permutations must be > 0")

    rng = np.random.default_rng(int(random_seed))

    null_vals = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        shuffled = rng.permutation(crimes)
        null_vals[i] = _compute_r(labels, shuffled)

    ge_count = int((null_vals >= observed_r).sum())
    p_value = float((ge_count + 1) / (n_perm + 1))

    null_mean = float(null_vals.mean())
    null_std = float(null_vals.std(ddof=1)) if n_perm > 1 else 0.0
    z_score = float((observed_r - null_mean) / null_std) if null_std > 0 else 0.0

    result = {
        "observed_R": float(observed_r),
        "null_mean": null_mean,
        "null_std": null_std,
        "z_score": z_score,
        "p_value": p_value,
        "n_permutations": int(n_perm),
        "one_sided_tail": "R_perm >= R_obs",
        "null_distribution": [float(x) for x in null_vals.tolist()],
    }

    out_path = PROCESSED_DIR / f"permutation_results_{config}_{eps}m_{ctag}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"Stage 10 complete: observed R={observed_r:.4f}, p={p_value:.6f}, "
        f"z={z_score:.3f} ({n_perm} permutations)."
    )

    return result
