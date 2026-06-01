"""
pipeline/stage6_h1_persistence.py
Stage 6 - Strict H1 extraction using Gudhi SimplexTree on thresholded graph.
"""

import json
import math
import re
from collections import defaultdict, deque

import pandas as pd

from pipeline.config import DERIVED_DIR, PROCESSED_DIR

try:
    import gudhi
except Exception:
    gudhi = None


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def _eps_tag(eps1: float) -> str:
    val = float(eps1)
    return str(int(val)) if val.is_integer() else str(val)


def _edge_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _to_filtration_value(weight: float, direction: str) -> float:
    return -float(weight) if direction == "superlevel" else float(weight)


def _from_filtration_value(value: float, direction: str) -> float:
    return -float(value) if direction == "superlevel" else float(value)


def _path_between(adj: dict[str, set[str]], start: str, goal: str) -> list[str] | None:
    if start == goal:
        return [start]
    q = deque([start])
    parent = {start: None}
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, set()):
            if nxt in parent:
                continue
            parent[nxt] = cur
            if nxt == goal:
                path = [goal]
                while path[-1] is not None:
                    prev = parent[path[-1]]
                    if prev is None:
                        break
                    path.append(prev)
                path.reverse()
                return path
            q.append(nxt)
    return None


def _graph_components(nodes: set[str], edges: list[tuple[str, str]]) -> int:
    adj = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)

    visited = set()
    comps = 0
    for n in nodes:
        if n in visited:
            continue
        comps += 1
        q = deque([n])
        visited.add(n)
        while q:
            cur = q.popleft()
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
    return comps


def _build_simplex_tree(
    nodes: set[str],
    edge_filtration: dict[tuple[str, str], float],
):
    if gudhi is None:
        raise ImportError(
            "Gudhi is required for Stage 6. Install it with `pip install gudhi>=3.7`."
        )

    st = gudhi.SimplexTree()
    node_list = sorted(nodes)
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    idx_to_node = {i: n for n, i in node_to_idx.items()}

    min_edge_f = min(edge_filtration.values()) if edge_filtration else 0.0
    vertex_f = min_edge_f - 1.0

    for node in node_list:
        st.insert([node_to_idx[node]], filtration=vertex_f)

    for (a, b), f in edge_filtration.items():
        st.insert([node_to_idx[a], node_to_idx[b]], filtration=float(f))

    # Add 2-simplices from graph cliques so H1 classes can die in filtration.
    st.expansion(2)
    st.make_filtration_non_decreasing()
    return st, idx_to_node


def _reconstruct_cycle_edges(
    birth_edge: tuple[str, str],
    birth_filtration: float,
    edge_filtration: dict[tuple[str, str], float],
) -> list[tuple[str, str]]:
    a, b = birth_edge
    adj = defaultdict(set)
    tol = 1e-12

    for (u, v), f in edge_filtration.items():
        if _edge_key(u, v) == birth_edge:
            continue
        if float(f) <= float(birth_filtration) + tol:
            adj[u].add(v)
            adj[v].add(u)

    path = _path_between(adj, a, b)
    if path is None or len(path) < 2:
        return []

    cyc_edges = []
    for i in range(len(path) - 1):
        cyc_edges.append(_edge_key(path[i], path[i + 1]))
    cyc_edges.append(birth_edge)
    return sorted(set(cyc_edges))


def _extract_h1_pairs(
    st,
    idx_to_node: dict[int, str],
    direction: str,
    min_persistence: float,
    edge_filtration: dict[tuple[str, str], float],
) -> list[dict]:
    st.persistence()
    rows = []
    seen = set()

    for birth_simplex, death_simplex in st.persistence_pairs():
        birth_simplex = list(birth_simplex)
        death_simplex = list(death_simplex)

        # H1 classes are born on edges (1-simplices).
        if len(birth_simplex) != 2:
            continue

        birth_f = float(st.filtration(birth_simplex))
        death_f = float(st.filtration(death_simplex)) if death_simplex else math.inf
        if not math.isfinite(death_f):
            # Keep finite intervals only for downstream ratio/null-model consistency.
            continue

        persistence_f = float(death_f - birth_f)
        if persistence_f < float(min_persistence):
            continue

        u = idx_to_node[int(birth_simplex[0])]
        v = idx_to_node[int(birth_simplex[1])]
        birth_edge = _edge_key(u, v)

        birth = _from_filtration_value(birth_f, direction)
        death = _from_filtration_value(death_f, direction)
        if direction == "superlevel":
            persistence = max(0.0, float(birth - death))
        else:
            persistence = max(0.0, float(death - birth))

        # Best-effort cycle geometry for downstream visualization and Level 3 ratios.
        cyc_edges = _reconstruct_cycle_edges(birth_edge, birth_f, edge_filtration)

        sig = (
            round(float(birth), 12),
            round(float(death), 12),
            birth_edge,
            tuple(cyc_edges),
        )
        if sig in seen:
            continue
        seen.add(sig)

        rows.append(
            {
                "birth": float(birth),
                "death": float(death),
                "persistence": float(persistence),
                "n_edges": int(len(cyc_edges)),
                "representative_edges": cyc_edges,
                "birth_edge": birth_edge,
            }
        )

    rows.sort(key=lambda x: (-x["persistence"], -x["birth"], x["death"], x["birth_edge"]))
    return rows


def run(
    weight_config_name: str,
    eps1: float,
    h1_min_persistence: float,
    h1_filtration_direction: str = "superlevel",
) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    config = _safe_name(weight_config_name)
    eps = _eps_tag(eps1)

    graph_path = PROCESSED_DIR / f"graph_{config}_{eps}m.csv"
    threshold_path = PROCESSED_DIR / f"threshold_{config}_{eps}m.json"
    centroids_path = DERIVED_DIR / "block_centroids.csv"

    graph_df = pd.read_csv(graph_path)
    threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
    cent_df = pd.read_csv(centroids_path)

    req = {"block_a", "block_b", "sharpness_weight"}
    miss = req - set(graph_df.columns)
    if miss:
        raise ValueError(f"Missing columns in {graph_path.name}: {sorted(miss)}")

    eps2 = float(threshold["eps2"])
    direction = str(h1_filtration_direction).strip().lower()
    if direction not in {"superlevel", "sublevel"}:
        raise ValueError("h1_filtration_direction must be 'superlevel' or 'sublevel'")

    centroids = {
        str(r.block_id): (float(r.lat), float(r.lon))
        for r in cent_df.itertuples(index=False)
        if pd.notna(r.block_id) and pd.notna(r.lat) and pd.notna(r.lon)
    }

    g = graph_df.copy()
    g["block_a"] = g["block_a"].astype(str)
    g["block_b"] = g["block_b"].astype(str)
    g["sharpness_weight"] = pd.to_numeric(g["sharpness_weight"], errors="coerce")
    g = g.dropna(subset=["sharpness_weight"])

    if direction == "superlevel":
        active = g[g["sharpness_weight"] >= eps2].copy()
    else:
        active = g[g["sharpness_weight"] <= eps2].copy()

    edge_filtration = {}
    for row in active.itertuples(index=False):
        a = str(row.block_a)
        b = str(row.block_b)
        w = float(row.sharpness_weight)
        ek = _edge_key(a, b)
        f_val = _to_filtration_value(w, direction)
        prev = edge_filtration.get(ek)
        if prev is None or f_val < prev:
            edge_filtration[ek] = float(f_val)

    nodes = set()
    for a, b in edge_filtration:
        nodes.add(a)
        nodes.add(b)

    if edge_filtration:
        st, idx_to_node = _build_simplex_tree(nodes, edge_filtration)
        h1_rows = _extract_h1_pairs(
            st=st,
            idx_to_node=idx_to_node,
            direction=direction,
            min_persistence=float(h1_min_persistence),
            edge_filtration=edge_filtration,
        )
    else:
        h1_rows = []

    loops = []
    for i, row in enumerate(h1_rows):
        cyc_edges = row["representative_edges"]
        vertices = set()
        for x, y in cyc_edges:
            vertices.add(x)
            vertices.add(y)
        if not vertices:
            vertices = set(row["birth_edge"])

        lat_vals = [centroids[v][0] for v in vertices if v in centroids]
        lon_vals = [centroids[v][1] for v in vertices if v in centroids]
        c_lat = float(sum(lat_vals) / len(lat_vals)) if lat_vals else 0.0
        c_lon = float(sum(lon_vals) / len(lon_vals)) if lon_vals else 0.0

        loops.append(
            {
                "loop_id": int(i),
                "birth": float(row["birth"]),
                "death": float(row["death"]),
                "persistence": float(row["persistence"]),
                "n_edges": int(row["n_edges"]),
                "loop_centroid_lat": c_lat,
                "loop_centroid_lon": c_lon,
                "representative_cycle": json.dumps(
                    [[u, v] for (u, v) in cyc_edges],
                    ensure_ascii=True,
                ),
            }
        )

    loops_df = pd.DataFrame(
        loops,
        columns=[
            "loop_id",
            "birth",
            "death",
            "persistence",
            "n_edges",
            "loop_centroid_lat",
            "loop_centroid_lon",
            "representative_cycle",
        ],
    )

    out_csv = PROCESSED_DIR / f"h1_loops_{config}_{eps}m.csv"
    loops_df.to_csv(out_csv, index=False)

    edges = list(edge_filtration.keys())
    n_components = _graph_components(nodes, edges) if nodes else 0
    cyclomatic = max(0, len(edges) - len(nodes) + n_components) if nodes else 0

    stats = {
        "h1_filtration_direction": direction,
        "eps2": eps2,
        "h1_min_persistence": float(h1_min_persistence),
        "n_active_edges": int(len(active)),
        "n_loops_reported": int(len(loops_df)),
        "cyclomatic_number_active": int(cyclomatic),
        "max_persistence": float(loops_df["persistence"].max()) if not loops_df.empty else 0.0,
        "mean_persistence": float(loops_df["persistence"].mean()) if not loops_df.empty else 0.0,
    }

    out_json = PROCESSED_DIR / f"stage6_stats_{config}_{eps}m.json"
    out_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(
        f"Stage 6 complete: {stats['n_loops_reported']} loops, "
        f"max persistence {stats['max_persistence']:.4f}."
    )

    return stats
