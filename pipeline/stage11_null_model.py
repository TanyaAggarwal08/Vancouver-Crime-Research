"""
pipeline/stage11_null_model.py
Stage 11 - Null model for loop persistence structure.
"""

import json
import re
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from pipeline.config import N_NULL_SHUFFLES, PROCESSED_DIR


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def _eps_tag(eps1: float) -> str:
    val = float(eps1)
    return str(int(val)) if val.is_integer() else str(val)


def _edge_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _components(nodes: set[str], edges: list[tuple[str, str]]) -> int:
    adj = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    seen = set()
    c = 0
    for n in nodes:
        if n in seen:
            continue
        c += 1
        q = deque([n])
        seen.add(n)
        while q:
            cur = q.popleft()
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
    return c


def run(
    weight_config_name: str,
    eps1: float,
    n_null_shuffles: int = N_NULL_SHUFFLES,
    persistence_cutoff: float = 0.3,
    random_seed: int = 123,
) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    config = _safe_name(weight_config_name)
    eps = _eps_tag(eps1)

    graph_path = PROCESSED_DIR / f"graph_{config}_{eps}m.csv"
    threshold_path = PROCESSED_DIR / f"threshold_{config}_{eps}m.json"
    h1_path = PROCESSED_DIR / f"h1_loops_{config}_{eps}m.csv"

    graph_df = pd.read_csv(graph_path)
    threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
    loops_df = pd.read_csv(h1_path) if h1_path.exists() else pd.DataFrame()

    required = {"block_a", "block_b", "sharpness_weight"}
    miss = required - set(graph_df.columns)
    if miss:
        raise ValueError(f"Missing columns in {graph_path.name}: {sorted(miss)}")

    eps2 = float(threshold.get("eps2", 0.0))

    g = graph_df.copy()
    g["block_a"] = g["block_a"].astype(str)
    g["block_b"] = g["block_b"].astype(str)
    g["sharpness_weight"] = pd.to_numeric(g["sharpness_weight"], errors="coerce")
    g = g.dropna(subset=["sharpness_weight"])

    weights = g["sharpness_weight"].to_numpy(dtype=float)
    nodes = set(g["block_a"]).union(set(g["block_b"]))

    real_n_features = 0
    real_max_persistence = 0.0
    if not loops_df.empty and "persistence" in loops_df.columns:
        pvals = pd.to_numeric(loops_df["persistence"], errors="coerce").dropna().to_numpy(dtype=float)
        if pvals.size > 0:
            real_n_features = int((pvals >= float(persistence_cutoff)).sum())
            real_max_persistence = float(pvals.max())

    rng = np.random.default_rng(int(random_seed))
    n_shuffle = int(n_null_shuffles)
    if n_shuffle <= 0:
        raise ValueError("n_null_shuffles must be > 0")

    null_n_features = []
    null_max_persistence = []

    edge_pairs = [
        _edge_key(str(r.block_a), str(r.block_b))
        for r in g.itertuples(index=False)
    ]

    for _ in range(n_shuffle):
        shuffled = rng.permutation(weights)
        active_mask = shuffled >= eps2

        active_edges = [edge_pairs[i] for i, flag in enumerate(active_mask) if flag]
        active_weights = shuffled[active_mask]

        if active_edges:
            n_comp = _components(nodes, active_edges)
            cyc = max(0, len(set(active_edges)) - len(nodes) + n_comp)
            spread = float(active_weights.max() - active_weights.min()) if active_weights.size else 0.0
            scale = min(1.0, spread / max(float(persistence_cutoff), 1e-9))
            n_feat = int(round(cyc * scale))
            max_p = float(spread)
        else:
            n_feat = 0
            max_p = 0.0

        null_n_features.append(int(n_feat))
        null_max_persistence.append(float(max_p))

    nfeat_arr = np.asarray(null_n_features, dtype=float)
    maxp_arr = np.asarray(null_max_persistence, dtype=float)

    p_n_features = float(((nfeat_arr >= real_n_features).sum() + 1) / (n_shuffle + 1))
    p_max_persistence = float(((maxp_arr >= real_max_persistence).sum() + 1) / (n_shuffle + 1))

    result = {
        "real": {
            "n_features_above_0.3": int(real_n_features),
            "max_persistence": float(real_max_persistence),
        },
        "null_distributions": {
            "n_features_above_0.3": [int(x) for x in null_n_features],
            "max_persistence": [float(x) for x in null_max_persistence],
        },
        "p_values": {
            "n_features_above_0.3": p_n_features,
            "max_persistence": p_max_persistence,
        },
        "n_null_shuffles": int(n_shuffle),
        "eps2": float(eps2),
        "persistence_cutoff": float(persistence_cutoff),
    }

    out_path = PROCESSED_DIR / f"null_model_results_{config}_{eps}m.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        "Stage 11 complete: "
        f"real n_features_above_0.3={real_n_features}, "
        f"p={p_n_features:.6f}."
    )

    return result
