"""
pipeline/stage1_attributes.py
Stage 1 — Block Attribute Vectors

Reads geocoded parcel data from Stage 0.  For each city block, computes
three normalised attributes:

    v_hat  — property value      (min-max normalised assessed value)
    a_hat  — building age        (min-max normalised mean age in years)
    z_vec  — zoning composition  (area-weighted fraction vector on simplex)

These become the feature vectors that define each block's socioeconomic
character and feed directly into the sharpness weight formula.

Input:   data/derived/parcels.csv
Outputs: data/processed/block_attributes.csv
         data/processed/zoning_categories.json
         data/processed/stage1_stats.json
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config import OUTLIER_SD_TRIM_DEFAULT, DERIVED_DIR, PROCESSED_DIR

log = logging.getLogger(__name__)


# ── helpers ───────────────────────────────────────────────────────────

def _trim_series(values: np.ndarray, sd_trim: float):
    """Return (trimmed_mean, n_before, n_after) for a 1-D array.

    Removes values more than ``sd_trim`` standard deviations from the
    mean.  Returns all values untouched when sd == 0 or when trimming
    would leave zero values.
    """
    n_before = len(values)
    mu = values.mean()
    sd = values.std()

    if sd == 0 or n_before == 0:
        return mu, n_before, n_before

    mask = np.abs(values - mu) <= sd_trim * sd
    n_after = int(mask.sum())

    if n_after < 1:
        log.warning(
            "Trimming would remove all %d parcels (sd_trim=%.1f). "
            "Keeping all.", n_before, sd_trim,
        )
        return mu, n_before, n_before

    return float(values[mask].mean()), n_before, n_after


# ── main entry point ─────────────────────────────────────────────────

def run(outlier_sd_trim: float = None) -> dict:
    """Run Stage 1.  If *outlier_sd_trim* is None, uses config default.

    Returns the stage1_stats dict.
    """
    if outlier_sd_trim is None:
        outlier_sd_trim = OUTLIER_SD_TRIM_DEFAULT

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # ── STEP 1: load parcels ──────────────────────────────────────────
    parcels_path = DERIVED_DIR / "parcels.csv"
    df = pd.read_csv(parcels_path)
    log.info("Loaded %d parcels from %s", len(df), parcels_path)

    # Determine survey year
    if "assessment_year" in df.columns:
        survey_year = int(df["assessment_year"].mode().iloc[0])
    else:
        max_yb = int(df["year_built"].dropna().max())
        survey_year = max_yb
        log.warning(
            "No assessment_year column found. Using max(year_built)=%d "
            "as proxy. This may inflate ages if there are recent "
            "constructions.",
            max_yb,
        )

    # Compute age; handle negative ages
    df["age"] = survey_year - df["year_built"]
    neg_mask = df["age"] < 0
    if neg_mask.any():
        log.warning(
            "%d parcels have year_built > survey_year (%d). "
            "Setting age = 0.",
            int(neg_mask.sum()), survey_year,
        )
        df.loc[neg_mask, "age"] = 0

    # ── STEP 2: zoning categories ─────────────────────────────────────
    zoning_categories = sorted(df["zoning_category"].dropna().unique().tolist())
    zoning_path = PROCESSED_DIR / "zoning_categories.json"
    zoning_path.write_text(json.dumps(zoning_categories, indent=2), encoding="utf-8")
    log.info("Zoning categories (%d): %s", len(zoning_categories), zoning_categories)

    # ── STEP 3: per-block aggregation ─────────────────────────────────
    # Check whether parcel_area_m2 is usable for area-weighting
    has_area = (
        "parcel_area_m2" in df.columns
        and df["parcel_area_m2"].notna().any()
    )
    if not has_area:
        log.warning(
            "parcel_area_m2 is missing or entirely null. "
            "Zoning vectors will be weighted by parcel count instead "
            "of area."
        )

    rows = []
    grouped = df.groupby("block_id")

    for block_id, grp in grouped:
        # 3a — property value
        vals = grp["assessed_value"].dropna().values
        if len(vals) == 0:
            v_raw, n_v_before, n_v_after = np.nan, 0, 0
        else:
            v_raw, n_v_before, n_v_after = _trim_series(vals, outlier_sd_trim)

        # 3b — building age
        ages = grp["age"].dropna().values
        if len(ages) == 0:
            a_raw, n_a_before, n_a_after = np.nan, 0, 0
        else:
            a_raw, n_a_before, n_a_after = _trim_series(ages, outlier_sd_trim)

        # Use the larger of the two "before" counts as total parcels for
        # the block (value and age may have different null counts).
        n_raw = len(grp)
        # Trimming stats: use average of the two trim counts
        n_trimmed = int(round((n_v_after + n_a_after) / 2)) if (n_v_after + n_a_after) > 0 else 0

        # 3c — zoning vector
        z_vec = []
        if has_area:
            total_area = grp["parcel_area_m2"].sum()
            for cat in zoning_categories:
                cat_area = grp.loc[grp["zoning_category"] == cat, "parcel_area_m2"].sum()
                z_vec.append(cat_area / total_area if total_area > 0 else 0.0)
        else:
            # Fallback: parcel-count weighting
            total_count = len(grp)
            for cat in zoning_categories:
                cat_count = (grp["zoning_category"] == cat).sum()
                z_vec.append(cat_count / total_count if total_count > 0 else 0.0)

        # Simplex sanity check
        z_sum = sum(z_vec)
        if abs(z_sum - 1.0) > 1e-6 and z_sum > 0:
            z_vec = [v / z_sum for v in z_vec]

        trim_rate = (1.0 - n_trimmed / n_raw) * 100.0 if n_raw > 0 else 0.0

        rows.append({
            "block_id":           block_id,
            "v_raw":              v_raw,
            "a_raw":              a_raw,
            "z_vec":              json.dumps(z_vec),
            "zoning_categories":  json.dumps(zoning_categories),
            "n_parcels_raw":      n_raw,
            "n_parcels_trimmed":  n_trimmed,
            "trim_rate_pct":      round(trim_rate, 2),
        })

    result_df = pd.DataFrame(rows)

    # ── STEP 4: global min-max normalisation ──────────────────────────
    v_min = result_df["v_raw"].min()
    v_max = result_df["v_raw"].max()
    a_min = result_df["a_raw"].min()
    a_max = result_df["a_raw"].max()

    if v_max == v_min:
        log.critical(
            "v_max == v_min (%.2f). All blocks have identical assessed "
            "value — possible data problem. Setting all v_hat = 0.5.",
            v_max,
        )
        result_df["v_hat"] = 0.5
    else:
        result_df["v_hat"] = (result_df["v_raw"] - v_min) / (v_max - v_min)

    if a_max == a_min:
        log.critical(
            "a_max == a_min (%.2f). All blocks have identical age — "
            "possible data problem. Setting all a_hat = 0.5.",
            a_max,
        )
        result_df["a_hat"] = 0.5
    else:
        result_df["a_hat"] = (result_df["a_raw"] - a_min) / (a_max - a_min)

    # Reorder columns
    result_df = result_df[[
        "block_id", "v_raw", "v_hat", "a_raw", "a_hat",
        "z_vec", "zoning_categories",
        "n_parcels_raw", "n_parcels_trimmed", "trim_rate_pct",
    ]]

    # ── STEP 5: save outputs ──────────────────────────────────────────
    out_csv = PROCESSED_DIR / "block_attributes.csv"
    result_df.to_csv(out_csv, index=False)
    log.info("Wrote %s (%d blocks)", out_csv, len(result_df))

    n_blocks = len(result_df)
    n_parcels_total = int(result_df["n_parcels_raw"].sum())
    mean_trim_rate = float(result_df["trim_rate_pct"].mean())
    n_blocks_high_trim = int((result_df["trim_rate_pct"] > 20).sum())

    stats = {
        "n_blocks":             n_blocks,
        "n_parcels_total":      n_parcels_total,
        "mean_trim_rate_pct":   round(mean_trim_rate, 2),
        "n_blocks_high_trim":   n_blocks_high_trim,
        "v_global_min":         round(float(v_min), 2),
        "v_global_max":         round(float(v_max), 2),
        "a_global_min":         round(float(a_min), 2),
        "a_global_max":         round(float(a_max), 2),
        "n_zoning_categories":  len(zoning_categories),
        "zoning_categories":    zoning_categories,
    }

    stats_path = PROCESSED_DIR / "stage1_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(
        f"Stage 1 complete: {n_blocks} blocks, {n_parcels_total} parcels.\n"
        f"  Mean trim rate: {mean_trim_rate:.1f}%.\n"
        f"  {n_blocks_high_trim} blocks had trim rate > 20% (flagged).\n"
        f"  Zoning categories found: {len(zoning_categories)}"
    )

    return stats
