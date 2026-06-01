"""
pipeline/stage12_sensitivity.py
Stage 12 - Build paper-ready sensitivity tables and summary text.
"""

import json
import re
from pathlib import Path

import pandas as pd

from pipeline.config import PROCESSED_DIR
from pipeline.run_store import load_all_runs


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def _eps_tag(eps1: float) -> str:
    val = float(eps1)
    return str(int(val)) if val.is_integer() else str(val)


def _crime_tag(crime_type: str) -> str:
    return _safe_name(crime_type)


def _latest_runs(rows: list[dict], keys: list[str]) -> list[dict]:
    df = pd.DataFrame(rows)
    if df.empty:
        return []
    df = df.sort_values("timestamp", ascending=False)
    latest = df.drop_duplicates(subset=keys, keep="first")
    return latest.to_dict(orient="records")


def _extract_row(run: dict) -> dict:
    params = run.get("params", {})
    results = run.get("results", {})
    stage5 = results.get("stage5") or {}
    stage8 = results.get("stage8") or {}
    stage9 = results.get("stage9") or {}
    stage10 = results.get("stage10") or {}
    l1 = stage9.get("level1") or {}

    return {
        "run_id": run.get("run_id"),
        "timestamp": run.get("timestamp"),
        "eps1": params.get("eps1"),
        "weight_config": params.get("weight_config_name"),
        "crime_type": params.get("crime_type"),
        "top_trim_pct": params.get("top_trim_pct"),
        "noise_floor_percentile": params.get("noise_floor_percentile"),
        "min_gap_fraction": params.get("min_gap_fraction"),
        "fallback_percentile": params.get("fallback_percentile"),
        "eps2": stage5.get("eps2"),
        "eps2_method": stage5.get("method"),
        "R": l1.get("R"),
        "lift_pp": l1.get("lift_pp"),
        "p_value": stage10.get("p_value"),
        "z_score": stage10.get("z_score"),
        "n_permutations": stage10.get("n_permutations"),
        "direct_match_rate_pct": stage8.get("direct_match_rate_pct"),
        "fallback_spatial": stage8.get("fallback_spatial"),
        "unmatched": stage8.get("unmatched"),
        "n_boundary": l1.get("Eb"),
        "n_interior": l1.get("Ei"),
    }


def _write_csv(path: Path, rows: list[dict], columns: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        df = pd.DataFrame(rows)
        for c in columns:
            if c not in df.columns:
                df[c] = None
        df = df[columns]
    else:
        df = pd.DataFrame(columns=columns)
    df.to_csv(path, index=False)


def _build_table_vi(weight_config_name: str, eps1: float, crime_type: str) -> list[dict]:
    config = _safe_name(weight_config_name)
    eps = _eps_tag(eps1)
    ctag = _crime_tag(crime_type)

    ratio_path = PROCESSED_DIR / f"ratio_results_{config}_{eps}m_{ctag}.json"
    if not ratio_path.exists():
        return []

    ratio = json.loads(ratio_path.read_text(encoding="utf-8"))
    lvl2 = ratio.get("level2", [])
    if not lvl2:
        return []

    df = pd.DataFrame(lvl2)
    if "cluster_persistence" not in df.columns or "R_cluster" not in df.columns:
        return []

    # Use qcut with duplicates="drop" to handle tied persistence values.
    try:
        df["persistence_quartile"] = pd.qcut(
            df["cluster_persistence"],
            q=4,
            labels=["Q1", "Q2", "Q3", "Q4"],
            duplicates="drop",
        )
    except Exception:
        df["persistence_quartile"] = "Q1"

    q_means = (
        df.groupby("persistence_quartile", as_index=False)["R_cluster"]
        .mean()
        .rename(columns={"R_cluster": "mean_R"})
    )

    out = df.merge(q_means, on="persistence_quartile", how="left")
    out = out.rename(columns={"R_cluster": "cluster_R"})

    cols = [
        "cluster_id",
        "cluster_persistence",
        "cluster_R",
        "persistence_quartile",
        "mean_R",
        "n_segments",
        "n_boundary_segments",
        "n_crimes",
        "centroid_lat",
        "centroid_lon",
    ]

    for c in cols:
        if c not in out.columns:
            out[c] = None

    return out[cols].to_dict(orient="records")


def run(weight_config_name: str, eps1: float, crime_type: str) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    runs = load_all_runs()
    rows = [_extract_row(r) for r in runs]

    # Table II: Weight sensitivity at same eps1 and crime type.
    t2_raw = [
        r
        for r in rows
        if r.get("eps1") == float(eps1) and r.get("crime_type") == str(crime_type)
    ]
    t2 = _latest_runs(t2_raw, ["weight_config"])

    # Table III: eps1 sensitivity for Equal weights and same crime type.
    t3_raw = [
        r
        for r in rows
        if r.get("weight_config") == "Equal" and r.get("crime_type") == str(crime_type)
    ]
    t3 = _latest_runs(t3_raw, ["eps1"])

    # Table IV: threshold parameter sensitivity.
    t4_raw = [
        r
        for r in rows
        if r.get("weight_config") == str(weight_config_name)
        and r.get("eps1") == float(eps1)
        and r.get("crime_type") == str(crime_type)
    ]
    t4 = _latest_runs(
        t4_raw,
        [
            "top_trim_pct",
            "noise_floor_percentile",
            "min_gap_fraction",
            "fallback_percentile",
        ],
    )

    # Table V: crime matching sensitivity.
    t5_raw = [
        r
        for r in rows
        if r.get("weight_config") == str(weight_config_name)
        and r.get("eps1") == float(eps1)
    ]
    t5 = _latest_runs(t5_raw, ["crime_type"])

    # Table VI: cluster-persistence quartiles for active run context.
    t6 = _build_table_vi(weight_config_name, eps1, crime_type)

    _write_csv(
        PROCESSED_DIR / "table_ii_weight_sensitivity.csv",
        t2,
        ["weight_config", "eps1", "crime_type", "R", "lift_pp", "p_value", "z_score", "eps2", "eps2_method", "run_id", "timestamp"],
    )
    _write_csv(
        PROCESSED_DIR / "table_iii_eps1_sensitivity.csv",
        t3,
        ["eps1", "crime_type", "R", "lift_pp", "p_value", "z_score", "eps2", "eps2_method", "run_id", "timestamp"],
    )
    _write_csv(
        PROCESSED_DIR / "table_iv_threshold_sensitivity.csv",
        t4,
        [
            "top_trim_pct",
            "noise_floor_percentile",
            "min_gap_fraction",
            "fallback_percentile",
            "eps2",
            "eps2_method",
            "R",
            "p_value",
            "run_id",
            "timestamp",
        ],
    )
    _write_csv(
        PROCESSED_DIR / "table_v_crime_matching_sensitivity.csv",
        t5,
        ["crime_type", "direct_match_rate_pct", "fallback_spatial", "unmatched", "R", "p_value", "run_id", "timestamp"],
    )
    _write_csv(
        PROCESSED_DIR / "table_vi_cluster_quartiles.csv",
        t6,
        [
            "cluster_id",
            "cluster_persistence",
            "cluster_R",
            "persistence_quartile",
            "mean_R",
            "n_segments",
            "n_boundary_segments",
            "n_crimes",
            "centroid_lat",
            "centroid_lon",
        ],
    )

    latest = rows[0] if rows else {}
    paper_numbers = [
        f"weight_config={latest.get('weight_config')}",
        f"eps1={latest.get('eps1')}",
        f"crime_type={latest.get('crime_type')}",
        f"eps2={latest.get('eps2')}",
        f"eps2_method={latest.get('eps2_method')}",
        f"R={latest.get('R')}",
        f"lift_pp={latest.get('lift_pp')}",
        f"p_value={latest.get('p_value')}",
        f"z_score={latest.get('z_score')}",
        f"n_permutations={latest.get('n_permutations')}",
    ]
    (PROCESSED_DIR / "paper_numbers.txt").write_text(
        "\n".join(paper_numbers) + "\n",
        encoding="utf-8",
    )

    stats = {
        "n_runs_seen": int(len(rows)),
        "table_ii_rows": int(len(t2)),
        "table_iii_rows": int(len(t3)),
        "table_iv_rows": int(len(t4)),
        "table_v_rows": int(len(t5)),
        "table_vi_rows": int(len(t6)),
    }

    out_path = PROCESSED_DIR / "stage12_stats.json"
    out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(
        "Stage 12 complete: "
        f"T2={stats['table_ii_rows']}, T3={stats['table_iii_rows']}, "
        f"T4={stats['table_iv_rows']}, T5={stats['table_v_rows']}, T6={stats['table_vi_rows']}"
    )

    return stats
