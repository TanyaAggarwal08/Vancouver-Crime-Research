import sys
from pathlib import Path

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import importlib
import json
import re
import socket
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pipeline import run_store
from pipeline import config as cfg


st.set_page_config(page_title="Crime Pattern Dashboard", layout="wide")


_MAP_SERVER_LOCK = threading.Lock()
_MAP_SERVER = {
    "httpd": None,
    "thread": None,
    "port": None,
    "directory": None,
}


def _is_port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def _ensure_map_http_server(directory: Path, preferred_port: int = 8010) -> int:
    with _MAP_SERVER_LOCK:
        running = _MAP_SERVER.get("httpd") is not None and _MAP_SERVER.get("thread") is not None
        same_dir = _MAP_SERVER.get("directory") == str(directory.resolve())
        if running and same_dir:
            return int(_MAP_SERVER["port"])

        if running and _MAP_SERVER.get("httpd") is not None:
            try:
                _MAP_SERVER["httpd"].shutdown()
                _MAP_SERVER["httpd"].server_close()
            except Exception:
                pass

        port = int(preferred_port)
        while not _is_port_free(port):
            port += 1

        handler = partial(SimpleHTTPRequestHandler, directory=str(directory.resolve()))
        httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        _MAP_SERVER["httpd"] = httpd
        _MAP_SERVER["thread"] = thread
        _MAP_SERVER["port"] = port
        _MAP_SERVER["directory"] = str(directory.resolve())

        return port


def get_external_map_http_url(map_path: Path) -> str:
    port = _ensure_map_http_server(map_path.parent)
    return f"http://127.0.0.1:{port}/{quote(map_path.name)}"


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def eps_tag(eps1: float) -> str:
    val = float(eps1)
    return str(int(val)) if val.is_integer() else str(val)


def crime_tag(crime_type: str) -> str:
    return safe_name(crime_type)


def csv_download_button(path: Path, label: str, key: str):
    if path.exists():
        st.download_button(
            label=label,
            data=path.read_bytes(),
            file_name=path.name,
            mime="text/csv",
            key=key,
        )
    else:
        st.button(label, disabled=True, key=key)


def get_all_runs() -> list[dict]:
    try:
        return run_store.load_all_runs()
    except Exception:
        return []


def module_exists(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def import_stage(module_name: str):
    return importlib.import_module(module_name)


def preflight_required_stages() -> list[str]:
    required = [
        "pipeline.stage0_data_prep",
        "pipeline.stage1_attributes",
        "pipeline.stage2_sharpness",
        "pipeline.stage3_graph",
        "pipeline.stage4_h0_persistence",
        "pipeline.stage5_threshold",
        "pipeline.stage6_h1_persistence",
        "pipeline.stage7_classify",
        "pipeline.stage8_crime_mapping",
        "pipeline.stage9_ratio",
        "pipeline.stage10_permutation",
        "pipeline.stage11_null_model",
        "pipeline.stage12_sensitivity",
    ]
    missing = [m for m in required if not module_exists(m)]
    return missing


def load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def get_info_texts() -> dict[str, str]:
    return {
        "eps1": (
            "Controls which blocks can be boundary edges. Too small causes a fragmented graph. "
            "Too large connects blocks that are not functionally adjacent."
        ),
        "weights": (
            "alpha = property value weight, beta = building age weight, gamma = zoning composition weight. "
            "Weights must sum to 1."
        ),
        "top_trim_pct": "Prevents extreme high sharpness values from dominating gap search.",
        "noise_floor_percentile": "Suppresses tiny low-sharpness fluctuations that are likely sampling noise.",
        "min_gap_fraction": "Minimum gap size required as a fraction of meaningful range.",
        "fallback_percentile": "Used when no qualifying persistence gap is found.",
        "h1_persistence": "Minimum H1 persistence to keep loops considered structurally meaningful.",
        "h1_direction": (
            "Super-level: loops from high-sharpness edges (recommended for Crime Pattern Theory). "
            "Sub-level: loops from low-sharpness edges."
        ),
    }


def get_crime_types() -> list[str]:
    path = cfg.DERIVED_DIR / "vpd_crime.csv"
    if not path.exists():
        return [cfg.CRIME_TYPE_DEFAULT]
    try:
        df = pd.read_csv(path, usecols=["type"])
        vals = sorted(x for x in df["type"].dropna().astype(str).unique().tolist() if x)
        if not vals:
            return [cfg.CRIME_TYPE_DEFAULT]

        break_mask = ["break and enter" in v.lower() for v in vals]
        has_break = any(break_mask)
        filtered = [v for v, is_break in zip(vals, break_mask) if not is_break]
        if has_break:
            filtered.append("Break and Enter")

        deduped_sorted = sorted(dict.fromkeys(filtered))
        return deduped_sorted if deduped_sorted else [cfg.CRIME_TYPE_DEFAULT]
    except Exception:
        return [cfg.CRIME_TYPE_DEFAULT]


def map_crime_filter_query(selected_crime_type: str) -> str:
    if str(selected_crime_type).strip().lower() == "break and enter":
        return "Break and Enter"
    return str(selected_crime_type)


def stage0_already_done() -> bool:
    return (cfg.DERIVED_DIR / "stage0_stats.json").exists()


def run_pipeline(params: dict) -> tuple[str, dict]:
    missing = preflight_required_stages()
    if missing:
        raise RuntimeError(
            "RUN FULL PIPELINE hard-failed because required stage modules are missing:\n"
            + "\n".join(f"- {m}" for m in missing)
        )

    progress = st.progress(0)
    status = st.empty()

    results = {}

    stages = [
        ("Stage 0: Data preparation", "pipeline.stage0_data_prep", lambda mod: mod.run(), "stage0"),
        ("Stage 1: Block attributes", "pipeline.stage1_attributes", lambda mod: mod.run(params["outlier_sd_trim"]), "stage1"),
        (
            "Stage 2: Sharpness weights",
            "pipeline.stage2_sharpness",
            lambda mod: mod.run(
                weight_config_name=params["weight_config_name"],
                alpha=params.get("alpha"),
                beta=params.get("beta"),
                gamma=params.get("gamma"),
            ),
            "stage2",
        ),
        (
            "Stage 3: Spatial graph",
            "pipeline.stage3_graph",
            lambda mod: mod.run(weight_config_name=params["weight_config_name"], eps1=params["eps1"]),
            "stage3",
        ),
        (
            "Stage 4: H0 persistence",
            "pipeline.stage4_h0_persistence",
            lambda mod: mod.run(weight_config_name=params["weight_config_name"], eps1=params["eps1"]),
            "stage4",
        ),
        (
            "Stage 5: Threshold derivation",
            "pipeline.stage5_threshold",
            lambda mod: mod.run(
                weight_config_name=params["weight_config_name"],
                eps1=params["eps1"],
                top_trim_pct=params["top_trim_pct"],
                noise_floor_percentile=params["noise_floor_percentile"],
                min_gap_fraction=params["min_gap_fraction"],
                fallback_percentile=params["fallback_percentile"],
            ),
            "stage5",
        ),
        (
            "Stage 6: H1 persistence",
            "pipeline.stage6_h1_persistence",
            lambda mod: mod.run(
                weight_config_name=params["weight_config_name"],
                eps1=params["eps1"],
                h1_min_persistence=params["h1_min_persistence"],
                h1_filtration_direction=params["h1_filtration_direction"],
            ),
            "stage6",
        ),
        (
            "Stage 7: Classification",
            "pipeline.stage7_classify",
            lambda mod: mod.run(weight_config_name=params["weight_config_name"], eps1=params["eps1"]),
            "stage7",
        ),
        (
            "Stage 8: Crime mapping",
            "pipeline.stage8_crime_mapping",
            lambda mod: mod.run(
                weight_config_name=params["weight_config_name"],
                eps1=params["eps1"],
                crime_type=params["crime_type"],
                use_fallback_matches=params["use_fallback_matches"],
            ),
            "stage8",
        ),
        (
            "Stage 9: Ratios",
            "pipeline.stage9_ratio",
            lambda mod: mod.run(
                weight_config_name=params["weight_config_name"],
                eps1=params["eps1"],
                crime_type=params["crime_type"],
            ),
            "stage9",
        ),
        (
            "Stage 10: Permutation test",
            "pipeline.stage10_permutation",
            lambda mod: mod.run(
                weight_config_name=params["weight_config_name"],
                eps1=params["eps1"],
                crime_type=params["crime_type"],
                n_permutations=params["n_permutations"],
            ),
            "stage10",
        ),
        (
            "Stage 11: Null model",
            "pipeline.stage11_null_model",
            lambda mod: mod.run(
                weight_config_name=params["weight_config_name"],
                eps1=params["eps1"],
            ),
            "stage11",
        ),
        (
            "Stage 12: Sensitivity tables",
            "pipeline.stage12_sensitivity",
            lambda mod: mod.run(
                weight_config_name=params["weight_config_name"],
                eps1=params["eps1"],
                crime_type=params["crime_type"],
            ),
            "stage12",
        ),
    ]

    n = len(stages)
    for i, (title, mod_name, runner, key) in enumerate(stages, start=1):
        status.write(f"{title}...")
        if key == "stage0" and stage0_already_done():
            results[key] = {"skipped": True}
            status.write(f"{title}... ✓ (skipped)")
            progress.progress(i / n)
            continue
        mod = import_stage(mod_name)
        results[key] = runner(mod)
        status.write(f"{title}... ✓")
        progress.progress(i / n)

    # Persist one canonical run payload and force all display data to read only from it.
    run_id = run_store.save_run(params=params, results=results)
    return run_id, results


def build_output_paths(params: dict) -> dict:
    config = safe_name(params["weight_config_name"])
    eps = eps_tag(params["eps1"])
    ctag = crime_tag(params["crime_type"])
    return {
        "table_ii": cfg.PROCESSED_DIR / "table_ii_weight_sensitivity.csv",
        "table_iii": cfg.PROCESSED_DIR / "table_iii_eps1_sensitivity.csv",
        "table_iv": cfg.PROCESSED_DIR / "table_iv_threshold_sensitivity.csv",
        "table_v": cfg.PROCESSED_DIR / "table_v_crime_matching_sensitivity.csv",
        "table_vi": cfg.PROCESSED_DIR / "table_vi_cluster_quartiles.csv",
        "paper_numbers": cfg.PROCESSED_DIR / "paper_numbers.txt",
        "betti": cfg.PROCESSED_DIR / f"betti_curve_{config}_{eps}m.csv",
        "threshold": cfg.PROCESSED_DIR / f"threshold_{config}_{eps}m.json",
        "sharpness_stats": cfg.PROCESSED_DIR / f"stage2_stats_{config}.json",
        "sharpness_csv": cfg.PROCESSED_DIR / f"sharpness_{params['weight_config_name']}.csv",
        "segments_csv": cfg.PROCESSED_DIR / f"segments_{config}_{eps}m.csv",
        "ratio_json": cfg.PROCESSED_DIR / f"ratio_results_{config}_{eps}m_{ctag}.json",
        "perm_json": cfg.PROCESSED_DIR / f"permutation_results_{config}_{eps}m_{ctag}.json",
        "null_json": cfg.PROCESSED_DIR / f"null_model_results_{config}_{eps}m.json",
        "h1_csv": cfg.PROCESSED_DIR / f"h1_loops_{config}_{eps}m.csv",
        "segment_counts": cfg.PROCESSED_DIR / f"segment_crime_counts_{config}_{eps}m_{ctag}.csv",
        "crime_mapped": cfg.PROCESSED_DIR / f"crimes_mapped_{config}_{eps}m_{ctag}.csv",
        "stage8_stats": cfg.PROCESSED_DIR / f"stage8_stats_{config}_{eps}m_{ctag}.json",
    }


def init_state():
    st.session_state.setdefault("active_run_id", None)
    st.session_state.setdefault("active_run_record", None)
    st.session_state.setdefault("run_in_progress", False)


def load_active_run(run_id: str | None):
    if not run_id:
        return None
    try:
        return run_store.load_run(run_id)
    except Exception:
        return None


def render_placeholder(title: str, reason: str):
    st.subheader(title)
    st.info(reason)


def draw_betti_chart(paths: dict, active_params: dict, active_run_id: str | None):
    st.subheader("H0 Betti Curve - Connected Components Across Filtration")
    st.caption("Betti-0 filtration used in this pipeline: beta_0(t) = n_nodes - #{death_value <= t}")

    p = paths["betti"]
    t = load_json(paths["threshold"])
    if not p.exists():
        st.info("Betti curve file not available for active run.")
        return

    df = pd.read_csv(p)
    required = {"threshold", "n_components"}
    if df.empty or (required - set(df.columns)):
        st.info("Betti curve file is missing required columns.")
        return

    df = df.sort_values("threshold").copy()
    fig = px.line(df, x="threshold", y="n_components", line_shape="hv")
    fig.update_traces(
        line={"width": 2.5, "color": "#4C78A8"},
        name="beta_0(t)",
        hovertemplate="Threshold: %{x:.4f}<br>beta_0: %{y:.0f}<extra></extra>",
    )

    beta0_start = float(df["n_components"].iloc[0])
    beta0_end = float(df["n_components"].iloc[-1])
    eps2_text = "not available"
    beta0_eps2_text = "n/a"

    if t and "eps2" in t:
        eps2 = float(t["eps2"])
        eps2_text = f"{eps2:.4f}"
        fig.add_vline(x=eps2, line_dash="dash", line_color="orange")

        nearest_idx = (df["threshold"] - eps2).abs().idxmin()
        beta0_eps2 = float(df.loc[nearest_idx, "n_components"])
        beta0_eps2_text = f"{beta0_eps2:.0f}"

        fig.add_annotation(
            x=eps2,
            y=float(df["n_components"].max()),
            text=f"eps2={eps2:.3f}",
            showarrow=True,
            arrowhead=2,
            ax=40,
            ay=-30,
        )

    fig.update_layout(
        title="H0 Betti Curve (Reviewer View)",
        xaxis_title="Filtration threshold t",
        yaxis_title="Number of connected components (beta_0)",
    )

    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Interpretation: beta_0 decreases as threshold grows because components merge. "
        f"beta_0(0)={beta0_start:.0f}, beta_0(eps2)={beta0_eps2_text}, "
        f"beta_0(t_max)={beta0_end:.0f}, eps2={eps2_text}."
    )

    # Save chart artifact for this active dashboard configuration.
    try:
        results_dir = cfg.RUNS_DIR.parent / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        config_name = safe_name(active_params.get("weight_config_name", "Equal"))
        eps = eps_tag(active_params.get("eps1", cfg.EPS1_DEFAULT))
        ctag = crime_tag(active_params.get("crime_type", cfg.CRIME_TYPE_DEFAULT))
        run_tag = safe_name(active_run_id) if active_run_id else "latest"

        out_path = results_dir / f"betti_curve_{config_name}_{eps}m_{ctag}_{run_tag}.html"
        fig.write_html(str(out_path), include_plotlyjs="cdn")
        st.caption(f"Saved Betti chart to results: {out_path.name}")
    except Exception as e:
        st.info(f"Could not save Betti chart artifact: {e}")


def draw_gap_chart(paths: dict):
    st.subheader("Persistence gaps - basis for eps2 selection")
    t = load_json(paths["threshold"])
    if not t or "all_gaps_top20" not in t:
        st.info("Gap spectrum not available for active run.")
        return
    gaps = t.get("all_gaps_top20", [])
    if not gaps:
        st.info("No gap data available.")
        return
    gdf = pd.DataFrame(gaps)
    fig = px.bar(gdf.head(30), x="gap_size", y=gdf.head(30).index.astype(str), orientation="h")
    if t.get("gap_found"):
        fig.update_traces(marker_color="#4C78A8")
    else:
        fig.update_layout(annotations=[dict(text="No qualifying gap - fallback percentile used", x=0.5, y=1.08, xref="paper", yref="paper", showarrow=False)])
    if t.get("min_gap_required") is not None:
        fig.add_vline(x=float(t["min_gap_required"]), line_dash="dash", line_color="red")
    st.plotly_chart(fig, use_container_width=True)


def draw_sharpness_hist(paths: dict):
    st.subheader("Sharpness distribution")
    p = paths["sharpness_csv"]
    t = load_json(paths["threshold"])
    if not p.exists():
        st.info("Sharpness CSV not available for active run.")
        return
    df = pd.read_csv(p)
    if "sharpness_weight" not in df.columns:
        st.info("sharpness_weight column missing.")
        return
    fig = px.histogram(df, x="sharpness_weight", nbins=60)
    if t and "eps2" in t:
        fig.add_vline(x=float(t["eps2"]), line_dash="dash", line_color="orange")
    fig.update_xaxes(title_text="Sharpness weight w(A,B)")
    st.plotly_chart(fig, use_container_width=True)


def draw_crime_vs_sharpness(paths: dict, active_params: dict):
    st.subheader("Crime incidence vs. maximum boundary sharpness")
    seg_path = paths.get("segment_counts")
    crime_type = str(active_params.get("crime_type", "Unknown"))
    st.caption(f"Crime type: {crime_type}")

    if not seg_path or not seg_path.exists():
        st.info("Segment crime-count file not available for active run.")
        return

    df = pd.read_csv(seg_path)
    required = {"sharpness_weight", "crime_count"}
    if required - set(df.columns):
        st.info("Required columns missing: sharpness_weight and/or crime_count.")
        return

    plot_df = df[["sharpness_weight", "crime_count"]].copy()
    plot_df["sharpness_weight"] = pd.to_numeric(plot_df["sharpness_weight"], errors="coerce")
    plot_df["crime_count"] = pd.to_numeric(plot_df["crime_count"], errors="coerce")
    plot_df = plot_df.dropna(subset=["sharpness_weight", "crime_count"])
    plot_df = plot_df[plot_df["crime_count"] >= 0]
    plot_df = plot_df[plot_df["sharpness_weight"] >= 0]
    if plot_df.empty:
        st.info("No valid points available for crime vs sharpness chart.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        show_linear = st.toggle("Show linear trend", value=True)
        show_binned = st.toggle("Show binned mean trend", value=True)
    with c2:
        show_ci = st.toggle("Show 95% CI band", value=True)
        use_log_y = st.toggle("Use log-like crime axis", value=False)
    with c3:
        n_bins = int(st.slider("Sharpness bins", min_value=8, max_value=40, value=20, step=1))

    x = plot_df["sharpness_weight"].to_numpy(dtype=float)
    y_raw = plot_df["crime_count"].to_numpy(dtype=float)
    y = np.log1p(y_raw) if use_log_y else y_raw
    y_label = "log1p(Total Crime Count)" if use_log_y else "Total Crime Count"

    rank_x = plot_df["sharpness_weight"].rank(method="average")
    rank_y = plot_df["crime_count"].rank(method="average")
    spearman = float(rank_x.corr(rank_y, method="pearson"))
    pearson = float(plot_df["sharpness_weight"].corr(plot_df["crime_count"], method="pearson"))
    spearman_display = 0.0 if pd.isna(spearman) else spearman
    pearson_display = 0.0 if pd.isna(pearson) else pearson
    st.caption(
        "Point color encodes sharpness (x), not crime count (y). "
        f"Spearman rho={spearman_display:.3f}, Pearson r={pearson_display:.3f}."
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            name="Segments",
            marker={
                "size": 7,
                "opacity": 0.55,
                "color": x,
                "colorscale": "Viridis",
                "showscale": False,
                "line": {"width": 0.5, "color": "rgba(40,40,40,0.25)"},
            },
            hovertemplate="Sharpness: %{x:.3f}<br>Crime metric: %{y:.3f}<extra></extra>",
        )
    )

    if show_linear and len(plot_df) >= 2 and plot_df["sharpness_weight"].nunique() >= 2:
        m, b = np.polyfit(x, y, 1)
        x_line = np.linspace(float(x.min()), float(x.max()), 200)
        y_line = (m * x_line) + b
        y_hat = (m * x) + b
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="Overall trend",
                line={"color": "#F2B705", "width": 3, "dash": "dash"},
                hoverinfo="skip",
            )
        )
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.01,
            y=0.98,
            showarrow=False,
            align="left",
            text=f"Linear slope={m:.3f}<br>R²={r2:.3f}",
        )

    if show_binned and plot_df["sharpness_weight"].nunique() >= 2:
        x_min = float(np.min(x))
        x_max = float(np.max(x))
        if x_max > x_min:
            edges = np.linspace(x_min, x_max, n_bins + 1)
            binned_df = pd.DataFrame({"x": x, "y": y})
            binned_df["bin"] = pd.cut(binned_df["x"], bins=edges, include_lowest=True)
            grouped = binned_df.groupby("bin", observed=False)
            summary = grouped["y"].agg(["mean", "std", "count"]).reset_index()
            summary = summary[summary["count"] > 0].copy()

            if not summary.empty:
                summary["x_center"] = [float(iv.mid) for iv in summary["bin"]]
                summary = summary.sort_values("x_center")
                fig.add_trace(
                    go.Scatter(
                        x=summary["x_center"],
                        y=summary["mean"],
                        mode="lines+markers",
                        name="Average crime by sharpness bin",
                        line={"color": "#FFFFFF", "width": 2},
                        marker={"size": 6, "color": "#FFFFFF"},
                    )
                )

                if show_ci:
                    ci_df = summary[summary["count"] >= 2].copy()
                    if not ci_df.empty:
                        se = ci_df["std"] / np.sqrt(ci_df["count"])
                        ci_df["lower"] = ci_df["mean"] - (1.96 * se)
                        ci_df["upper"] = ci_df["mean"] + (1.96 * se)
                        fig.add_trace(
                            go.Scatter(
                                x=ci_df["x_center"],
                                y=ci_df["upper"],
                                mode="lines",
                                line={"width": 0},
                                hoverinfo="skip",
                                showlegend=False,
                            )
                        )
                        fig.add_trace(
                            go.Scatter(
                                x=ci_df["x_center"],
                                y=ci_df["lower"],
                                mode="lines",
                                line={"width": 0},
                                fill="tonexty",
                                fillcolor="rgba(255,255,255,0.16)",
                                name="95% CI (binned mean)",
                                hoverinfo="skip",
                            )
                        )

    fig.update_layout(
        title="Crime Incidence vs. Maximum Boundary Sharpness",
        xaxis_title="Maximum Boundary Sharpness",
        yaxis_title=y_label,
    )
    st.plotly_chart(fig, use_container_width=True)


def draw_r_vs_eps1(all_runs: list[dict]):
    st.subheader("Robustness of R across spatial connectivity threshold eps1")
    rows = []
    for r in all_runs:
        params = r.get("params", {})
        res = r.get("results", {})
        l1 = (res.get("stage9") or {}).get("level1", {})
        p = (res.get("stage10") or {}).get("p_value")
        std = (res.get("stage10") or {}).get("null_std")
        rows.append({
            "eps1": params.get("eps1"),
            "R": l1.get("R"),
            "p_value": p,
            "null_std": std,
            "n_boundary": l1.get("Eb"),
        })
    df = pd.DataFrame(rows).dropna(subset=["eps1", "R"])
    if df.empty:
        st.info("Not enough run history to render R vs eps1.")
        return
    fig = px.line(df.sort_values("eps1"), x="eps1", y="R", markers=True)
    fig.add_hline(y=1.0, line_dash="dash")
    st.plotly_chart(fig, use_container_width=True)


def draw_r_by_weights(all_runs: list[dict]):
    st.subheader("R by attribute weight configuration")
    rows = []
    for r in all_runs:
        params = r.get("params", {})
        res = r.get("results", {})
        l1 = (res.get("stage9") or {}).get("level1", {})
        rows.append({
            "config": params.get("weight_config_name"),
            "R": l1.get("R"),
            "p_value": (res.get("stage10") or {}).get("p_value"),
        })
    df = pd.DataFrame(rows).dropna(subset=["config", "R"]).drop_duplicates(subset=["config"], keep="last")
    if df.empty:
        st.info("No weight-configuration runs found.")
        return
    fig = px.bar(df, x="config", y="R")
    fig.add_hline(y=1.0, line_dash="dash")
    st.plotly_chart(fig, use_container_width=True)


def draw_cluster_quartile(paths: dict):
    st.subheader("Does higher persistence predict higher R?")
    p = paths["table_vi"]
    if not p.exists():
        st.info("Table VI not available.")
        return
    df = pd.read_csv(p)
    if df.empty or "persistence_quartile" not in df.columns or "mean_R" not in df.columns:
        st.info("Table VI has no plottable data.")
        return
    fig = px.box(df, x="persistence_quartile", y="mean_R", points="all")
    st.plotly_chart(fig, use_container_width=True)


def draw_perm_null(paths: dict):
    st.subheader("Permutation null distribution")
    j = load_json(paths["perm_json"])
    if not j:
        st.info("Permutation results unavailable.")
        return
    arr = j.get("null_distribution", [])
    if not arr:
        st.info("Null distribution list empty.")
        return
    fig = px.histogram(pd.DataFrame({"R_null": arr}), x="R_null", nbins=60)
    fig.add_vline(x=float(j.get("observed_R", 0.0)), line_color="red")
    st.plotly_chart(fig, use_container_width=True)


def draw_null_model(paths: dict):
    st.subheader("Real vs null persistence diagram structure")
    j = load_json(paths["null_json"])
    if not j:
        st.info("Null model results unavailable.")
        return
    null_vals = (j.get("null_distributions", {}) or {}).get("n_features_above_0.3", [])
    real = (j.get("real", {}) or {}).get("n_features_above_0.3")
    if not null_vals:
        st.info("Null model distributions unavailable.")
        return
    fig = px.histogram(pd.DataFrame({"null": null_vals}), x="null", nbins=40)
    if real is not None:
        fig.add_vline(x=float(real), line_color="orange")
    st.plotly_chart(fig, use_container_width=True)


def _make_line_trace(
    df: pd.DataFrame,
    coords: dict,
    color: str,
    width: float,
    name: str,
    showlegend: bool,
):
    lats = []
    lons = []
    for row in df.itertuples(index=False):
        a = str(row.block_a)
        b = str(row.block_b)
        if a not in coords or b not in coords:
            continue
        lat_a, lon_a = coords[a]
        lat_b, lon_b = coords[b]
        lats.extend([lat_a, lat_b, None])
        lons.extend([lon_a, lon_b, None])

    return go.Scattermapbox(
        lat=lats,
        lon=lons,
        mode="lines",
        line={"width": width, "color": color},
        name=name,
        hoverinfo="skip",
        showlegend=showlegend,
    )


def _line_rows_from_df(df: pd.DataFrame, coords: dict[str, tuple[float, float]]) -> list[list[float]]:
        rows = []
        for row in df.itertuples(index=False):
                a = str(row.block_a)
                b = str(row.block_b)
                if a not in coords or b not in coords:
                        continue
                lat_a, lon_a = coords[a]
                lat_b, lon_b = coords[b]
                rows.append([float(lat_a), float(lon_a), float(lat_b), float(lon_b)])
        return rows


def generate_external_osm_map(
        paths: dict,
        active_params: dict,
        run_id: str | None,
        max_h1_cycles: int = 120,
        boundary_only: bool = False,
) -> Path | None:
        seg_path = paths["segment_counts"] if paths["segment_counts"].exists() else paths["segments_csv"]
        centroids_path = cfg.DERIVED_DIR / "block_centroids.csv"
        graph_path = cfg.PROCESSED_DIR / (
                f"graph_{safe_name(active_params.get('weight_config_name', 'Equal'))}_"
                f"{eps_tag(active_params.get('eps1', cfg.EPS1_DEFAULT))}m.csv"
        )
        h1_path = paths["h1_csv"]

        if not seg_path.exists() or not centroids_path.exists():
                return None

        seg = pd.read_csv(seg_path)
        cent = pd.read_csv(centroids_path)
        if seg.empty or cent.empty:
                return None

        if "crime_count" not in seg.columns:
                seg["crime_count"] = 0

        seg["crime_count"] = pd.to_numeric(seg["crime_count"], errors="coerce").fillna(0).astype(int)

        if boundary_only:
                seg = seg[seg["label"].astype(str) == "boundary"].copy()

        coords = {
                str(r.block_id): (float(r.lat), float(r.lon))
                for r in cent.itertuples(index=False)
                if pd.notna(r.block_id) and pd.notna(r.lat) and pd.notna(r.lon)
        }

        bins = [
                (1, 1, "#4ADE80", 1.8, "1 crime"),
                (2, 3, "#FACC15", 2.6, "2-3 crimes"),
                (4, 6, "#FB923C", 3.4, "4-6 crimes"),
                (7, 10_000_000, "#F43F5E", 4.4, "7+ crimes"),
        ]
        crime_layers = []
        for lo, hi, color, width, label in bins:
                part = seg[(seg["crime_count"] >= lo) & (seg["crime_count"] <= hi)]
                rows = _line_rows_from_df(part, coords)
                if rows:
                        crime_layers.append(
                                {
                                        "label": label,
                                        "color": color,
                                        "width": width,
                                        "segments": rows,
                                }
                        )

        quiet = seg[seg["crime_count"] == 0]
        quiet_rows = _line_rows_from_df(quiet, coords)

        persistent_rows = []
        if graph_path.exists():
                graph_df = pd.read_csv(graph_path)
                if {"block_a", "block_b"}.issubset(graph_df.columns):
                        persistent_rows = _line_rows_from_df(graph_df, coords)

        h1_rows = []
        if h1_path.exists():
                h1 = pd.read_csv(h1_path)
                if "representative_cycle" in h1.columns:
                        h1_edges = []
                        for row in h1.head(int(max_h1_cycles)).itertuples(index=False):
                                try:
                                        cyc = json.loads(row.representative_cycle)
                                except Exception:
                                        continue
                                for e in cyc:
                                        if isinstance(e, list) and len(e) == 2:
                                                h1_edges.append({"block_a": str(e[0]), "block_b": str(e[1])})
                        if h1_edges:
                                h1_rows = _line_rows_from_df(pd.DataFrame(h1_edges), coords)

        centroid_points = [
                [float(r.lat), float(r.lon)]
                for r in cent.itertuples(index=False)
                if pd.notna(r.lat) and pd.notna(r.lon)
        ]

        center_lat = float(cent["lat"].mean())
        center_lon = float(cent["lon"].mean())

        map_payload = {
                "center": [center_lat, center_lon],
                "persistent": persistent_rows,
                "h1": h1_rows,
                "crime_layers": crime_layers,
                "quiet": quiet_rows,
                "centroids": centroid_points,
        }

        payload_json = json.dumps(map_payload, separators=(",", ":"))

        html = f"""<!doctype html>
<html>
<head>
    <meta charset=\"utf-8\" />
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
    <title>External OSM Map - {run_id or 'latest'}</title>
    <link rel=\"stylesheet\" href=\"https://unpkg.com/leaflet@1.9.4/dist/leaflet.css\" crossorigin=\"\"/>
    <script src=\"https://unpkg.com/leaflet@1.9.4/dist/leaflet.js\" crossorigin=\"\"></script>
    <style>
        html, body, #map {{ height: 100%; margin: 0; }}
        .leaflet-container {{ background: #0a0f1a; }}
        #legend {{
            background: white;
            padding: 12px 15px;
            border-radius: 5px;
            box-shadow: 0 0 15px rgba(0,0,0,0.2);
            font-family: Arial, sans-serif;
            font-size: 13px;
            line-height: 1.8;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            margin: 4px 0;
        }}
        .legend-color {{
            width: 18px;
            height: 18px;
            margin-right: 8px;
            border-radius: 2px;
            border: 1px solid #333;
        }}
        .legend-title {{
            font-weight: bold;
            margin-bottom: 8px;
            border-bottom: 1px solid #ccc;
            padding-bottom: 4px;
        }}
    </style>
</head>
<body>
    <div id=\"map\"></div>
    <script>
        const data = {payload_json};
        const map = L.map('map', {{ preferCanvas: true }}).setView(data.center, 12);
        const standard = L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
            maxZoom: 20,
            attribution: '&copy; OpenStreetMap contributors'
        }});

        const dark = L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
            maxZoom: 20,
            attribution: '&copy; OpenStreetMap contributors &copy; CARTO'
        }});

        const light = L.tileLayer('https://{{s}}.basemaps.cartocdn.com/light_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
            maxZoom: 20,
            attribution: '&copy; OpenStreetMap contributors &copy; CARTO'
        }});

        standard.addTo(map);

        const baseLayers = {{
            'Standard (OSM)': standard,
            'Dark Mode': dark,
            'Light Mode': light,
        }};

        function drawLines(rows, style) {{
            const group = L.layerGroup();
            for (const r of rows) {{
                L.polyline([[r[0], r[1]], [r[2], r[3]]], style).addTo(group);
            }}
            return group;
        }}

        const overlays = {{}};

        if (data.persistent.length) {{
            overlays['Persistent network'] = drawLines(data.persistent, {{ color: '#9CC7E8', weight: 1, opacity: 0.20 }});
            overlays['Persistent network'].addTo(map);
        }}

        if (data.h1.length) {{
            overlays['H1 links'] = drawLines(data.h1, {{ color: '#A0EBFF', weight: 1.2, opacity: 0.28 }});
            overlays['H1 links'].addTo(map);
        }}

        for (const layer of data.crime_layers) {{
            const g = drawLines(layer.segments, {{ color: layer.color, weight: layer.width, opacity: 0.90 }});
            overlays[layer.label] = g;
            g.addTo(map);
        }}

        if (data.quiet.length) {{
            overlays['0 crimes'] = drawLines(data.quiet, {{ color: '#7C8291', weight: 1, opacity: 0.35 }});
            overlays['0 crimes'].addTo(map);
        }}

        if (data.centroids.length) {{
            const cg = L.layerGroup();
            for (const p of data.centroids) {{
                L.circleMarker([p[0], p[1]], {{ radius: 2, color: '#D7E4F5', weight: 1, opacity: 0.50, fillOpacity: 0.25 }}).addTo(cg);
            }}
            overlays['Block centroids'] = cg;
            cg.addTo(map);
        }}

        L.control.layers(baseLayers, overlays, {{ collapsed: false }}).addTo(map);

        // Custom colored legend
        const legend = L.control({{ position: 'topright' }});
        legend.onAdd = function(map) {{
            const div = L.DomUtil.create('div', 'legend');
            div.id = 'legend';
            let html = '<div class="legend-title">Crime Count by Segment</div>';
            
            const crimeColors = [
                {{ color: '#4ADE80', label: '1 crime' }},
                {{ color: '#FACC15', label: '2-3 crimes' }},
                {{ color: '#FB923C', label: '4-6 crimes' }},
                {{ color: '#F43F5E', label: '7+ crimes' }},
                {{ color: '#7C8291', label: '0 crimes' }}
            ];
            
            crimeColors.forEach(item => {{
                html += '<div class="legend-item">' +
                    '<div class="legend-color" style="background-color: ' + item.color + ';"></div>' +
                    '<span>' + item.label + '</span>' +
                    '</div>';
            }});
            
            div.innerHTML = html;
            return div;
        }};
        legend.addTo(map);
    </script>
</body>
</html>
"""

        out_dir = cfg.PROCESSED_DIR / "external_maps"
        out_dir.mkdir(parents=True, exist_ok=True)
        file_stem = f"osm_map_{safe_name(run_id) if run_id else 'latest'}"
        out_path = out_dir / f"{file_stem}.html"
        out_path.write_text(html, encoding="utf-8")
        return out_path


def draw_map(
    paths: dict,
    show_crime_hotspots: bool,
    show_homology_links: bool,
    show_block_centroids: bool,
    boundary_only: bool,
):
    st.subheader("OpenStreetMap: persistent structure + sharp crime boundaries")

    seg_path = paths["segment_counts"] if paths["segment_counts"].exists() else paths["segments_csv"]
    if not seg_path.exists():
        st.info("Segment file unavailable for map.")
        return

    centroids_path = cfg.DERIVED_DIR / "block_centroids.csv"
    if not centroids_path.exists():
        st.info("Block centroids are missing.")
        return

    seg = pd.read_csv(seg_path)
    cent = pd.read_csv(centroids_path)

    if seg.empty:
        st.info("Segments file is empty.")
        return

    req_seg = {"block_a", "block_b", "label", "sharpness_weight"}
    if req_seg - set(seg.columns):
        st.info("Segments file does not have required columns for map rendering.")
        return

    if "crime_count" not in seg.columns:
        seg["crime_count"] = 0

    seg["crime_count"] = pd.to_numeric(seg["crime_count"], errors="coerce").fillna(0).astype(int)
    seg["sharpness_weight"] = pd.to_numeric(seg["sharpness_weight"], errors="coerce").fillna(0.0)
    seg["cluster_persistence"] = pd.to_numeric(seg.get("cluster_persistence", 0.0), errors="coerce").fillna(0.0)

    if boundary_only:
        seg = seg[seg["label"].astype(str) == "boundary"].copy()

    cent_req = {"block_id", "lat", "lon"}
    if cent_req - set(cent.columns):
        st.info("block_centroids.csv is missing required columns.")
        return

    coords = {
        str(r.block_id): (float(r.lat), float(r.lon))
        for r in cent.itertuples(index=False)
        if pd.notna(r.block_id) and pd.notna(r.lat) and pd.notna(r.lon)
    }

    fig = go.Figure()

    # Base persistent-network backbone: very light centroid connections.
    graph_path = paths["segments_csv"].with_name(
        f"graph_{safe_name(st.session_state.get('active_run_record', {}).get('params', {}).get('weight_config_name', 'Equal'))}_{eps_tag(st.session_state.get('active_run_record', {}).get('params', {}).get('eps1', cfg.EPS1_DEFAULT))}m.csv"
    )
    if show_homology_links and graph_path.exists():
        graph_df = pd.read_csv(graph_path)
        if {"block_a", "block_b"}.issubset(graph_df.columns):
            fig.add_trace(
                _make_line_trace(
                    graph_df,
                    coords,
                    color="rgba(180, 210, 235, 0.20)",
                    width=0.8,
                    name="Persistent network links",
                    showlegend=False,
                )
            )

    # Persistent H1 loops overlay in light cyan.
    h1_path = paths["h1_csv"]
    if show_homology_links and h1_path.exists():
        h1 = pd.read_csv(h1_path)
        if "representative_cycle" in h1.columns:
            for row in h1.head(300).itertuples(index=False):
                try:
                    cyc = json.loads(row.representative_cycle)
                except Exception:
                    continue
                cyc_df = pd.DataFrame(cyc, columns=["block_a", "block_b"])
                if cyc_df.empty:
                    continue
                fig.add_trace(
                    _make_line_trace(
                        cyc_df,
                        coords,
                        color="rgba(160, 235, 255, 0.25)",
                        width=1.2,
                        name="H1 cycle",
                        showlegend=False,
                    )
                )

    # Crime-intensity street highlighting.
    bins = [
        (1, 1, "#4ADE80", 1.6, "1 crime"),
        (2, 3, "#FACC15", 2.4, "2-3 crimes"),
        (4, 6, "#FB923C", 3.2, "4-6 crimes"),
        (7, 10_000_000, "#F43F5E", 4.2, "7+ crimes"),
    ]
    for lo, hi, color, width, label in bins:
        part = seg[(seg["crime_count"] >= lo) & (seg["crime_count"] <= hi)]
        if part.empty:
            continue
        fig.add_trace(
            _make_line_trace(
                part,
                coords,
                color=color,
                width=width,
                name=label,
                showlegend=True,
            )
        )

    # Optional low-crime/zero-crime streets for context.
    quiet = seg[seg["crime_count"] == 0]
    if not quiet.empty and not boundary_only:
        fig.add_trace(
            _make_line_trace(
                quiet,
                coords,
                color="rgba(120, 130, 145, 0.30)",
                width=0.9,
                name="0 crimes",
                showlegend=True,
            )
        )

    # Crime hotspot markers at segment midpoints for quick spatial scanning.
    if show_crime_hotspots and {"segment_midpoint_lat", "segment_midpoint_lon"}.issubset(seg.columns):
        hot = seg[seg["crime_count"] > 0].copy()
        if not hot.empty:
            hot["hover"] = (
                "Crimes: " + hot["crime_count"].astype(str)
                + "<br>Label: " + hot["label"].astype(str)
                + "<br>Sharpness: " + hot["sharpness_weight"].round(3).astype(str)
                + "<br>Persistence: " + hot["cluster_persistence"].round(3).astype(str)
            )
            fig.add_trace(
                go.Scattermapbox(
                    lat=hot["segment_midpoint_lat"],
                    lon=hot["segment_midpoint_lon"],
                    mode="markers",
                    marker={
                        "size": (4 + hot["crime_count"].clip(upper=12)).astype(float),
                        "color": "rgba(255, 90, 95, 0.45)",
                    },
                    text=hot["hover"],
                    hovertemplate="%{text}<extra></extra>",
                    name="Crime hotspots",
                    showlegend=False,
                )
            )

    # Block centroids for orientation.
    if show_block_centroids:
        fig.add_trace(
            go.Scattermapbox(
                lat=cent["lat"],
                lon=cent["lon"],
                mode="markers",
                marker={"size": 3, "color": "rgba(215, 228, 245, 0.55)"},
                hoverinfo="skip",
                name="Block centroids",
                showlegend=False,
            )
        )

    center_lat = float(cent["lat"].mean())
    center_lon = float(cent["lon"].mean())

    fig.update_layout(
        mapbox={
            "style": "open-street-map",
            "zoom": 10.8,
            "center": {"lat": center_lat, "lon": center_lon},
        },
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        height=620,
        legend={"orientation": "h", "y": 0.01, "x": 0.01},
    )

    st.plotly_chart(fig, use_container_width=True)


def draw_match_funnel(paths: dict):
    st.subheader("Crime matching funnel")
    s = load_json(paths["stage8_stats"])
    if not s:
        st.info("Stage 8 stats unavailable.")
        return
    total = int(s.get("total_input_crimes", 0))
    direct = int(s.get("direct_matches", 0))
    tie = int(s.get("proximity_tiebreak", 0))
    fallback = int(s.get("fallback_spatial", 0))
    unmatched = int(s.get("unmatched", 0))

    df = pd.DataFrame({
        "stage": ["Total", "Direct", "Tie", "Fallback", "Unmatched"],
        "count": [total, direct, tie, fallback, unmatched],
    })
    fig = px.bar(df, y="stage", x="count", orientation="h")
    st.plotly_chart(fig, use_container_width=True)


def render_tables(paths: dict):
    tabs = st.tabs(["Table II", "Table III", "Table IV", "Table V", "Table VI"])
    table_map = {
        "Table II": paths["table_ii"],
        "Table III": paths["table_iii"],
        "Table IV": paths["table_iv"],
        "Table V": paths["table_v"],
        "Table VI": paths["table_vi"],
    }
    for idx, tab in enumerate(tabs):
        label = list(table_map.keys())[idx]
        path = table_map[label]
        with tab:
            st.subheader(label)
            if path.exists():
                df = pd.read_csv(path)
                st.dataframe(df, use_container_width=True)
            else:
                st.info("No data yet for this table.")
            csv_download_button(path, "Export CSV", key=f"export_{idx}")


def stats_card(active_run: dict | None, paths: dict):
    st.subheader("Stats")

    ratio = load_json(paths["ratio_json"]) or {}
    l1 = ratio.get("level1", {})
    perm = load_json(paths["perm_json"]) or {}
    th = load_json(paths["threshold"]) or {}

    eps2 = th.get("eps2", "N/A")
    eps2_method = th.get("method", "N/A")
    n_boundary = l1.get("Eb", 0)
    n_interior = l1.get("Ei", 0)
    n_total = n_boundary + n_interior
    pct = l1.get("pct_boundary_segments", 0.0)

    st.markdown(
        f"**eps1 = {st.session_state.get('eps1', cfg.EPS1_DEFAULT)} m | eps2 = {eps2} ({eps2_method})**  "
        f"**Segments:** {n_total} total | {n_boundary} boundary ({float(pct):.1f}%) | {n_interior} interior"
    )

    table_df = pd.DataFrame(
        {
            "": ["Segments", "Crimes", "Rate/segment"],
            "Boundary": [l1.get("Eb", 0), l1.get("Cb", 0), l1.get("rate_boundary", 0.0)],
            "Interior": [l1.get("Ei", 0), l1.get("Ci", 0), l1.get("rate_interior", 0.0)],
        }
    )
    st.table(table_df)
    st.markdown(
        f"**R = {float(l1.get('R', 0.0)):.3f}   Lift = {float(l1.get('lift_pp', 0.0)):+.1f}pp**  "
        f"**p = {perm.get('p_value', 'N/A')}   z = {float(perm.get('z_score', 0.0)):.2f}   (N={perm.get('n_permutations', 'N/A')} permutations)**"
    )

    if float(pct) > 60.0:
        st.warning(
            "More than 60% of segments are boundary. R is still valid, "
            "but raw crime share statistics are less informative."
        )

    p_val = perm.get("p_value")
    if p_val is not None:
        try:
            if float(p_val) >= 0.05:
                st.error("p-value >= 0.05: result is not statistically significant at 5%.")
        except Exception:
            pass


def main():
    init_state()
    info = get_info_texts()

    all_runs = get_all_runs()

    # Active run defaults to latest available.
    if st.session_state["active_run_id"] is None and all_runs:
        st.session_state["active_run_id"] = all_runs[0].get("run_id")

    st.session_state["active_run_record"] = load_active_run(st.session_state["active_run_id"])

    active_run_id = st.session_state.get("active_run_id")
    st.markdown(
        f"## Active run_id: {active_run_id if active_run_id else 'None'}\n"
        f"### All numbers on this screen are from run: {active_run_id if active_run_id else 'None'}"
    )

    left, center, right = st.columns([1.15, 1.35, 1.5], gap="large")

    with left:
        st.header("Controls")

        # SECTION 1: Spatial parameters
        st.subheader("Spatial parameters")
        eps1 = st.slider("eps1 (metres)", min_value=cfg.EPS1_MIN, max_value=cfg.EPS1_MAX, value=cfg.EPS1_DEFAULT, step=cfg.EPS1_STEP)
        st.caption(f"Current eps1 = {eps1} m")
        with st.expander("Why this parameter?"):
            st.write(info["eps1"])

        prev_eps = sorted({r.get("params", {}).get("eps1") for r in all_runs if r.get("params", {}).get("eps1") is not None})
        st.caption(f"Previously run eps1 values: {prev_eps if prev_eps else 'None'}")

        # SECTION 2: Attribute weights
        st.subheader("Attribute weights")
        presets = ["Equal", "Value Only", "Age Only", "Zone Only", "Custom"]
        preset = st.radio("Preset", presets, horizontal=True)

        if preset != "Custom":
            alpha, beta, gamma = cfg.WEIGHT_CONFIGS[preset]
            st.caption(f"Using preset {preset}: alpha={alpha:.3f}, beta={beta:.3f}, gamma={gamma:.3f}")
            weight_config_name = preset
        else:
            alpha = st.slider("alpha", 0.0, 1.0, 1 / 3, 0.01)
            beta = st.slider("beta", 0.0, 1.0, 1 / 3, 0.01)
            gamma = st.slider("gamma", 0.0, 1.0, 1 / 3, 0.01)
            weight_config_name = "Custom"
        s = alpha + beta + gamma
        if abs(s - 1.0) > 1e-9:
            st.markdown(f":red[alpha + beta + gamma = {s:.3f} (must equal 1.0)]")
        else:
            st.markdown(f"alpha + beta + gamma = {s:.3f}")
        with st.expander("Why this parameter?"):
            st.write(info["weights"])

        # SECTION 3: Threshold derivation
        st.subheader("Threshold derivation")
        top_trim_pct = st.slider("top_trim_pct", float(cfg.TOP_TRIM_PCT_MIN), float(cfg.TOP_TRIM_PCT_MAX), float(cfg.TOP_TRIM_PCT_DEFAULT), float(cfg.TOP_TRIM_PCT_STEP))
        with st.expander("Why this parameter?"):
            st.write(info["top_trim_pct"])
        noise_floor_percentile = st.slider("noise_floor_percentile", int(cfg.NOISE_FLOOR_PERCENTILE_MIN), int(cfg.NOISE_FLOOR_PERCENTILE_MAX), int(cfg.NOISE_FLOOR_PERCENTILE_DEFAULT), int(cfg.NOISE_FLOOR_PERCENTILE_STEP))
        with st.expander("Why this parameter?"):
            st.write(info["noise_floor_percentile"])
        min_gap_fraction = st.slider("min_gap_fraction", int(cfg.MIN_GAP_FRACTION_MIN), int(cfg.MIN_GAP_FRACTION_MAX), int(cfg.MIN_GAP_FRACTION_DEFAULT), int(cfg.MIN_GAP_FRACTION_STEP))
        with st.expander("Why this parameter?"):
            st.write(info["min_gap_fraction"])
        fallback_percentile = st.slider("fallback_percentile", int(cfg.FALLBACK_PERCENTILE_MIN), int(cfg.FALLBACK_PERCENTILE_MAX), int(cfg.FALLBACK_PERCENTILE_DEFAULT), int(cfg.FALLBACK_PERCENTILE_STEP))
        with st.expander("Why this parameter?"):
            st.write(info["fallback_percentile"])

        # SECTION 4: H1 settings
        st.subheader("H1 settings")
        h1_min_persistence = st.slider("h1_min_persistence", 0.0, 1.0, float(cfg.H1_MIN_PERSISTENCE_DEFAULT), 0.01)
        with st.expander("Why this parameter?"):
            st.write(info["h1_persistence"])
        h1_filtration_direction_ui = st.radio(
            "h1_filtration_direction",
            ["Super-level (recommended)", "Sub-level"],
            horizontal=True,
        )
        h1_filtration_direction = "superlevel" if h1_filtration_direction_ui.startswith("Super") else "sublevel"
        with st.expander("Why this parameter?"):
            st.write(info["h1_direction"])

        # SECTION 5: Analysis settings
        st.subheader("Analysis settings")
        crime_types = get_crime_types()
        crime_type = st.selectbox("Crime type", crime_types, index=crime_types.index(cfg.CRIME_TYPE_DEFAULT) if cfg.CRIME_TYPE_DEFAULT in crime_types else 0)
        crime_query = map_crime_filter_query(str(crime_type))
        if crime_query == "Break and Enter":
            st.caption("Break and Enter includes all subtypes, including commercial and residential.")
        use_fallback_matches = st.toggle("Include fallback crime matches", value=True)
        n_permutations = st.number_input("n_permutations", min_value=int(cfg.N_PERMUTATIONS_MIN), max_value=int(cfg.N_PERMUTATIONS_MAX), value=int(cfg.N_PERMUTATIONS_DEFAULT), step=100)

        params = {
            "eps1": float(eps1),
            "outlier_sd_trim": float(cfg.OUTLIER_SD_TRIM_DEFAULT),
            "weight_config_name": weight_config_name if weight_config_name != "Custom" else "Equal",
            "alpha": float(alpha) if weight_config_name == "Custom" else None,
            "beta": float(beta) if weight_config_name == "Custom" else None,
            "gamma": float(gamma) if weight_config_name == "Custom" else None,
            "top_trim_pct": float(top_trim_pct),
            "noise_floor_percentile": float(noise_floor_percentile),
            "min_gap_fraction": float(min_gap_fraction),
            "fallback_percentile": float(fallback_percentile),
            "h1_min_persistence": float(h1_min_persistence),
            "h1_filtration_direction": h1_filtration_direction,
            "crime_type": crime_query,
            "use_fallback_matches": bool(use_fallback_matches),
            "n_permutations": int(n_permutations),
        }

        run_clicked = st.button("RUN FULL PIPELINE", type="primary", use_container_width=True)
        if run_clicked:
            if abs((params.get("alpha") or 0.0) + (params.get("beta") or 0.0) + (params.get("gamma") or 0.0) - 1.0) > 1e-9 and weight_config_name == "Custom":
                st.error("Custom alpha/beta/gamma must sum to 1.0.")
            else:
                try:
                    run_id, _results = run_pipeline(params)
                    st.session_state["active_run_id"] = run_id
                    st.session_state["active_run_record"] = load_active_run(run_id)
                    st.success(f"Run complete: {run_id}")
                except Exception as e:
                    st.error(str(e))

    active_run = st.session_state.get("active_run_record")
    active_params = active_run.get("params", params) if active_run else params
    paths = build_output_paths(active_params)

    with center:
        st.header("Stats + Tables")
        stats_card(active_run, paths)
        render_tables(paths)

        st.subheader("Run history")
        if all_runs:
            rows = []
            for r in all_runs:
                rp = r.get("params", {})
                rr = r.get("results", {})
                l1 = (rr.get("stage9") or {}).get("level1", {})
                p = (rr.get("stage10") or {}).get("p_value")
                eps2 = (rr.get("stage5") or {}).get("eps2")
                rows.append(
                    {
                        "run_id": r.get("run_id"),
                        "timestamp": r.get("timestamp"),
                        "eps1": rp.get("eps1"),
                        "weight_config": rp.get("weight_config_name"),
                        "eps2": eps2,
                        "R": l1.get("R"),
                        "p": p,
                    }
                )
            hdf = pd.DataFrame(rows)
            st.dataframe(hdf, use_container_width=True, hide_index=True)
            selected_id = st.selectbox("Select run_id", options=hdf["run_id"].tolist(), index=0)
            if st.button("Load selected run", use_container_width=True):
                st.session_state["active_run_id"] = selected_id
                st.session_state["active_run_record"] = load_active_run(selected_id)
                st.rerun()
        else:
            st.info("No run history yet.")

        if paths["paper_numbers"].exists():
            st.download_button(
                "Export paper_numbers.txt for this run",
                data=paths["paper_numbers"].read_bytes(),
                file_name=paths["paper_numbers"].name,
                mime="text/plain",
            )
        else:
            st.button("Export paper_numbers.txt for this run", disabled=True)

    with right:
        st.header("Charts")
        draw_betti_chart(paths, active_params, active_run_id)
        draw_gap_chart(paths)
        draw_sharpness_hist(paths)
        draw_crime_vs_sharpness(paths, active_params)
        draw_r_vs_eps1(all_runs)
        draw_r_by_weights(all_runs)
        draw_cluster_quartile(paths)
        draw_perm_null(paths)
        draw_null_model(paths)

        map_col1, map_col2 = st.columns(2)
        with map_col1:
            show_crime_hotspots = st.toggle("Crime hotspot markers", value=True)
            show_homology_links = st.toggle("Persistent links", value=True)
        with map_col2:
            show_block_centroids = st.toggle("Block centroids", value=True)
            boundary_only = st.toggle("Boundary only", value=False)
        draw_map(paths, show_crime_hotspots, show_homology_links, show_block_centroids, boundary_only)

        st.markdown("### External OSM Link")
        if st.button("Generate External OSM Map (Current Run)", use_container_width=True):
            out_map = generate_external_osm_map(paths, active_params, active_run_id, max_h1_cycles=120, boundary_only=boundary_only)
            if out_map is None:
                st.error("Could not generate external map. Ensure segment/count/centroid files exist for this run.")
            else:
                st.session_state["external_map_path"] = str(out_map)

        map_path_raw = st.session_state.get("external_map_path")
        if map_path_raw:
            map_path = Path(map_path_raw)
            if map_path.exists():
                try:
                    map_url = get_external_map_http_url(map_path)
                    st.link_button("Open external map in browser", map_url, use_container_width=True)
                    st.caption(f"Served via local HTTP: {map_url}")
                except Exception:
                    map_uri = map_path.resolve().as_uri()
                    st.markdown(f"[Open external map in browser]({map_uri})")
                st.download_button(
                    "Download external map HTML",
                    data=map_path.read_bytes(),
                    file_name=map_path.name,
                    mime="text/html",
                    use_container_width=True,
                )

        draw_match_funnel(paths)


if __name__ == "__main__":
    main()
