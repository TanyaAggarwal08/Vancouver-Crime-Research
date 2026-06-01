"""
Export dashboard figures for a saved run as white-background PNG images.

Usage:
  python -m pipeline.export_run_figures
  python -m pipeline.export_run_figures --run-id 20260406_074403_c774b458
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pipeline import config as cfg
from pipeline import run_store


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def _eps_tag(eps1: float) -> str:
    val = float(eps1)
    return str(int(val)) if val.is_integer() else str(val)


def _crime_tag(crime_type: str) -> str:
    return _safe_name(crime_type)


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _style_publication(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        # Transparent canvas so figures can be placed cleanly in papers/slides.
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "black", "size": 24},
        title={"font": {"color": "black", "size": 34}},
        legend={"font": {"color": "black", "size": 20}},
        margin={"l": 120, "r": 60, "t": 120, "b": 110},
    )
    fig.update_xaxes(
        showline=True,
        linecolor="black",
        mirror=True,
        ticks="outside",
        title_font={"color": "black", "size": 26},
        tickfont={"color": "black", "size": 20},
        tickcolor="black",
        gridcolor="rgba(0,0,0,0.12)",
        zerolinecolor="rgba(0,0,0,0.2)",
    )
    fig.update_yaxes(
        showline=True,
        linecolor="black",
        mirror=True,
        ticks="outside",
        title_font={"color": "black", "size": 26},
        tickfont={"color": "black", "size": 20},
        tickcolor="black",
        gridcolor="rgba(0,0,0,0.12)",
        zerolinecolor="rgba(0,0,0,0.2)",
    )
    return fig


def _build_paths(params: dict) -> dict[str, Path]:
    config = _safe_name(params["weight_config_name"])
    eps = _eps_tag(params["eps1"])
    ctag = _crime_tag(params["crime_type"])
    return {
        "betti": cfg.PROCESSED_DIR / f"betti_curve_{config}_{eps}m.csv",
        "threshold": cfg.PROCESSED_DIR / f"threshold_{config}_{eps}m.json",
        "sharpness_csv": cfg.PROCESSED_DIR / f"sharpness_{params['weight_config_name']}.csv",
        "segment_counts": cfg.PROCESSED_DIR / f"segment_crime_counts_{config}_{eps}m_{ctag}.csv",
        "perm_json": cfg.PROCESSED_DIR / f"permutation_results_{config}_{eps}m_{ctag}.json",
        "null_json": cfg.PROCESSED_DIR / f"null_model_results_{config}_{eps}m.json",
        "h1_csv": cfg.PROCESSED_DIR / f"h1_loops_{config}_{eps}m.csv",
        "table_vi": cfg.PROCESSED_DIR / "table_vi_cluster_quartiles.csv",
    }


def _save_figure(fig: go.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _style_publication(fig)
    fig.write_image(str(out_path), width=2400, height=1400, scale=3)


def _fig_betti(paths: dict[str, Path]) -> go.Figure | None:
    p = paths["betti"]
    t = _load_json(paths["threshold"])
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if df.empty or {"threshold", "n_components"} - set(df.columns):
        return None
    df = df.sort_values("threshold")
    fig = px.line(df, x="threshold", y="n_components", line_shape="hv")
    fig.update_traces(line={"width": 3, "color": "#1f77b4"}, name="beta_0(t)")
    fig.update_layout(
        title="H0 Betti Curve",
        xaxis_title="Filtration threshold t",
        yaxis_title="beta_0 (connected components)",
    )
    if t and "eps2" in t:
        fig.add_vline(x=float(t["eps2"]), line_dash="dash", line_color="black")
    return fig


def _fig_gap(paths: dict[str, Path]) -> go.Figure | None:
    t = _load_json(paths["threshold"])
    if not t:
        return None
    gaps = t.get("all_gaps_top20", [])
    if not gaps:
        return None
    gdf = pd.DataFrame(gaps)
    if gdf.empty or "gap_size" not in gdf.columns:
        return None
    fig = px.bar(gdf.head(30), x="gap_size", y=gdf.head(30).index.astype(str), orientation="h")
    fig.update_layout(title="Persistence Gap Spectrum", xaxis_title="Gap size", yaxis_title="Rank")
    if t.get("min_gap_required") is not None:
        fig.add_vline(x=float(t["min_gap_required"]), line_dash="dash", line_color="black")
    return fig


def _fig_sharpness_hist(paths: dict[str, Path]) -> go.Figure | None:
    p = paths["sharpness_csv"]
    t = _load_json(paths["threshold"])
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if "sharpness_weight" not in df.columns:
        return None
    fig = px.histogram(df, x="sharpness_weight", nbins=60)
    fig.update_layout(title="Sharpness Distribution", xaxis_title="Sharpness weight", yaxis_title="Count")
    if t and "eps2" in t:
        fig.add_vline(x=float(t["eps2"]), line_dash="dash", line_color="black")
    return fig


def _fig_crime_vs_sharpness(paths: dict[str, Path]) -> go.Figure | None:
    seg_path = paths["segment_counts"]
    if not seg_path.exists():
        return None
    df = pd.read_csv(seg_path)
    if {"sharpness_weight", "crime_count"} - set(df.columns):
        return None

    plot_df = df[["sharpness_weight", "crime_count"]].copy()
    plot_df["sharpness_weight"] = pd.to_numeric(plot_df["sharpness_weight"], errors="coerce")
    plot_df["crime_count"] = pd.to_numeric(plot_df["crime_count"], errors="coerce")
    plot_df = plot_df.dropna(subset=["sharpness_weight", "crime_count"])
    plot_df = plot_df[(plot_df["crime_count"] >= 0) & (plot_df["sharpness_weight"] >= 0)]
    if plot_df.empty:
        return None

    x = plot_df["sharpness_weight"].to_numpy(dtype=float)
    y = plot_df["crime_count"].to_numpy(dtype=float)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            name="Segments",
            marker={
                "size": 7,
                "opacity": 0.6,
                "color": "#4c78a8",
                "line": {"width": 0.4, "color": "black"},
            },
        )
    )

    if len(plot_df) >= 2 and plot_df["sharpness_weight"].nunique() >= 2:
        m, b = np.polyfit(x, y, 1)
        x_line = np.linspace(float(x.min()), float(x.max()), 200)
        y_line = (m * x_line) + b
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="Overall trend",
                line={"color": "black", "width": 3, "dash": "dash"},
            )
        )

    fig.update_layout(
        title="Crime Incidence vs Maximum Boundary Sharpness",
        xaxis_title="Maximum Boundary Sharpness",
        yaxis_title="Total Crime Count",
    )
    return fig


def _fig_r_vs_eps1(all_runs: list[dict]) -> go.Figure | None:
    rows = []
    for r in all_runs:
        params = r.get("params", {})
        res = r.get("results", {})
        l1 = (res.get("stage9") or {}).get("level1", {})
        rows.append({"eps1": params.get("eps1"), "R": l1.get("R")})

    if not rows:
        return None
    df = pd.DataFrame(rows)
    if {"eps1", "R"} - set(df.columns):
        return None
    df = df.dropna(subset=["eps1", "R"])
    if df.empty:
        return None

    fig = px.line(df.sort_values("eps1"), x="eps1", y="R", markers=True)
    fig.add_hline(y=1.0, line_dash="dash", line_color="black")
    fig.update_layout(title="Robustness of R across eps1", xaxis_title="eps1 (m)", yaxis_title="R")
    return fig


def _fig_r_by_weights(all_runs: list[dict]) -> go.Figure | None:
    rows = []
    for r in all_runs:
        params = r.get("params", {})
        res = r.get("results", {})
        l1 = (res.get("stage9") or {}).get("level1", {})
        rows.append({"config": params.get("weight_config_name"), "R": l1.get("R")})

    if not rows:
        return None
    df = pd.DataFrame(rows)
    if {"config", "R"} - set(df.columns):
        return None
    df = df.dropna(subset=["config", "R"]).drop_duplicates(subset=["config"], keep="last")
    if df.empty:
        return None

    fig = px.bar(df, x="config", y="R")
    fig.add_hline(y=1.0, line_dash="dash", line_color="black")
    fig.update_layout(title="R by Attribute Weight Configuration", xaxis_title="Configuration", yaxis_title="R")
    return fig


def _fig_cluster_quartile(paths: dict[str, Path]) -> go.Figure | None:
    p = paths["table_vi"]
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if df.empty or {"persistence_quartile", "mean_R"} - set(df.columns):
        return None
    fig = px.box(df, x="persistence_quartile", y="mean_R", points="all")
    fig.update_layout(title="Persistence Quartile vs Mean R", xaxis_title="Persistence quartile", yaxis_title="Mean R")
    return fig


def _fig_perm_null(paths: dict[str, Path]) -> go.Figure | None:
    j = _load_json(paths["perm_json"])
    if not j:
        return None
    arr = j.get("null_distribution", [])
    if not arr:
        return None
    fig = px.histogram(pd.DataFrame({"R_null": arr}), x="R_null", nbins=60)
    fig.add_vline(x=float(j.get("observed_R", 0.0)), line_color="black")
    fig.update_layout(title="Permutation Null Distribution", xaxis_title="R under null", yaxis_title="Count")
    return fig


def _fig_null_model(paths: dict[str, Path]) -> go.Figure | None:
    j = _load_json(paths["null_json"])
    if not j:
        return None
    null_vals = (j.get("null_distributions", {}) or {}).get("n_features_above_0.3", [])
    real = (j.get("real", {}) or {}).get("n_features_above_0.3")
    if not null_vals:
        return None
    fig = px.histogram(pd.DataFrame({"null": null_vals}), x="null", nbins=40)
    if real is not None:
        fig.add_vline(x=float(real), line_color="black")
    fig.update_layout(title="Real vs Null Persistent Features", xaxis_title="n_features_above_0.3", yaxis_title="Count")
    return fig


def _fig_h1_persistence(paths: dict[str, Path]) -> go.Figure | None:
    p = paths["h1_csv"]
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if df.empty or "persistence" not in df.columns:
        return None
    df["persistence"] = pd.to_numeric(df["persistence"], errors="coerce")
    df = df.dropna(subset=["persistence"])
    if df.empty:
        return None
    fig = px.histogram(df, x="persistence", nbins=40)
    fig.update_layout(
        title="H1 Persistence Distribution",
        xaxis_title="Persistence",
        yaxis_title="Number of loops",
    )
    return fig


def export_run_figures(run_id: str | None = None) -> Path:
    all_runs = run_store.load_all_runs()
    if not all_runs:
        raise RuntimeError("No saved runs found in runs/.")

    run = None
    if run_id:
        for r in all_runs:
            if r.get("run_id") == run_id:
                run = r
                break
        if run is None:
            raise RuntimeError(f"Run ID not found: {run_id}")
    else:
        run = all_runs[0]

    active_run_id = str(run.get("run_id"))
    params = run.get("params", {})
    if not params:
        raise RuntimeError(f"Run {active_run_id} has no params payload.")

    paths = _build_paths(params)
    results_dir = cfg.RUNS_DIR.parent / "results"
    out_dir = results_dir / f"figures_{active_run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    figures = {
        "h0_betti_curve": _fig_betti(paths),
        "persistence_gap_spectrum": _fig_gap(paths),
        "sharpness_distribution": _fig_sharpness_hist(paths),
        "crime_vs_sharpness": _fig_crime_vs_sharpness(paths),
        "r_vs_eps1": _fig_r_vs_eps1(all_runs),
        "r_by_weights": _fig_r_by_weights(all_runs),
        "cluster_quartile": _fig_cluster_quartile(paths),
        "permutation_null": _fig_perm_null(paths),
        "null_model": _fig_null_model(paths),
        "h1_persistence_distribution": _fig_h1_persistence(paths),
    }

    saved = []
    skipped = []
    for name, fig in figures.items():
        if fig is None:
            skipped.append(name)
            continue
        out = out_dir / f"{name}.png"
        _save_figure(fig, out)
        saved.append(out.name)

    manifest = {
        "run_id": active_run_id,
        "saved": saved,
        "skipped": skipped,
        "output_dir": str(out_dir),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Export complete for run {active_run_id}")
    print(f"Output directory: {out_dir}")
    print(f"Saved: {len(saved)} | Skipped: {len(skipped)}")
    if skipped:
        print("Skipped figures:", ", ".join(skipped))

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export dashboard figures as PNG for a saved run.")
    parser.add_argument("--run-id", type=str, default=None, help="Run ID to export. Default: latest run.")
    args = parser.parse_args()
    export_run_figures(run_id=args.run_id)


if __name__ == "__main__":
    main()
