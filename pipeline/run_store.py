"""
Run persistence — save, load, query, and delete pipeline runs.

Every run is saved as a JSON file in runs/.  Runs are NEVER overwritten;
each gets a unique ID derived from timestamp + parameter hash.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from pipeline.config import RUNS_DIR


def _ensure_dir() -> Path:
    """Create the runs directory if it does not exist."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return RUNS_DIR


def _run_path(run_id: str) -> Path:
    return RUNS_DIR / f"{run_id}.json"


def _param_hash(params: dict) -> str:
    """Deterministic 8-char hex hash of the parameter dict."""
    blob = json.dumps(params, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:8]


# ── public API ────────────────────────────────────────────────────────

def save_run(params: dict, results: dict) -> str:
    """Persist a pipeline run.

    Parameters
    ----------
    params : dict
        All parameter values used for this run.
    results : dict
        All computed outputs (stats, file paths, metrics, etc.).

    Returns
    -------
    str
        The unique run_id.
    """
    _ensure_dir()
    now = datetime.now(timezone.utc)
    run_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{_param_hash(params)}"

    record = {
        "run_id":    run_id,
        "timestamp": now.isoformat(),
        "params":    params,
        "results":   results,
    }

    path = _run_path(run_id)
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return run_id


def load_run(run_id: str) -> dict:
    """Load and return a single run by its ID.

    Raises FileNotFoundError if the run does not exist.
    """
    path = _run_path(run_id)
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_runs() -> list[dict]:
    """Return every saved run, sorted by timestamp descending (newest first)."""
    _ensure_dir()
    runs = []
    for p in RUNS_DIR.glob("*.json"):
        try:
            runs.append(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue
    runs.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
    return runs


def load_runs_by_param(param_name: str, param_value) -> list[dict]:
    """Return all runs where ``params[param_name] == param_value``.

    Useful for assembling sensitivity tables (e.g. all runs with a
    specific eps1 or weight configuration).
    """
    return [
        r for r in load_all_runs()
        if r.get("params", {}).get(param_name) == param_value
    ]


def get_runs_summary() -> list[dict]:
    """Lightweight summary of every run for the dashboard history panel.

    Returns a list of dicts, each containing:
        run_id, timestamp, eps1, weight_config, eps2, R, p_value
    """
    summaries = []
    for r in load_all_runs():
        params  = r.get("params", {})
        results = r.get("results", {})
        summaries.append({
            "run_id":        r.get("run_id"),
            "timestamp":     r.get("timestamp"),
            "eps1":          params.get("eps1"),
            "weight_config": params.get("weight_config"),
            "eps2":          results.get("eps2"),
            "R":             results.get("R"),
            "p_value":       results.get("p_value"),
        })
    return summaries


def delete_run(run_id: str) -> None:
    """Delete a run JSON file.  Used for cleaning up test runs.

    Raises FileNotFoundError if the run does not exist.
    """
    _run_path(run_id).unlink()
