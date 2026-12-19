"""
Experiment Tracking System for Phase 8 Research Features:
Persists ML/DL/RAG/Inference experiment runs, hyperparameters, metrics, and comparisons.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_EXPERIMENTS_FILE = Path(__file__).resolve().parent.parent / "data" / "research_experiments.json"


def get_experiments_path() -> Path:
    p = Path(os.getenv("DATALYZE_RESEARCH_EXPERIMENTS_PATH") or DEFAULT_EXPERIMENTS_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_runs() -> List[Dict[str, Any]]:
    path = get_experiments_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_runs(runs: List[Dict[str, Any]]) -> None:
    get_experiments_path().write_text(json.dumps(runs[:300], indent=2), encoding="utf-8")


def log_experiment_run(
    *,
    experiment_name: str,
    run_type: str,
    params: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    tags: Optional[List[str]] = None,
    duration_ms: float = 0.0,
    status: str = "completed",
    notes: str = "",
) -> Dict[str, Any]:
    run = {
        "run_id": f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
        "experiment_name": str(experiment_name or "default_experiment").strip(),
        "run_type": str(run_type or "general").strip().lower(),
        "params": params or {},
        "metrics": metrics or {},
        "tags": tags or [],
        "duration_ms": round(float(duration_ms), 2),
        "status": status,
        "notes": str(notes or "")[:400],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    runs = _load_runs()
    runs.insert(0, run)
    _save_runs(runs)
    return run


def list_experiment_runs(
    *,
    run_type: Optional[str] = None,
    experiment_name: Optional[str] = None,
    limit: int = 60,
) -> List[Dict[str, Any]]:
    runs = _load_runs()
    out = []
    for r in runs:
        if run_type and run_type != "all" and r.get("run_type") != run_type:
            continue
        if experiment_name and experiment_name.lower() not in str(r.get("experiment_name") or "").lower():
            continue
        out.append(r)
    return out[:limit]


def compare_experiment_runs(run_ids: List[str]) -> Dict[str, Any]:
    runs = _load_runs()
    by_id = {r["run_id"]: r for r in runs}
    selected = [by_id[rid] for rid in run_ids if rid in by_id]
    if len(selected) < 2:
        raise ValueError("Provide at least 2 valid experiment run IDs to compare.")

    metric_keys = sorted({k for r in selected for k in (r.get("metrics") or {}).keys()})
    matrix = []
    for mk in metric_keys:
        row: Dict[str, Any] = {"metric": mk, "values": {}}
        numeric_vals = {}
        for r in selected:
            v = (r.get("metrics") or {}).get(mk)
            row["values"][r["run_id"]] = v
            if isinstance(v, (int, float)):
                numeric_vals[r["run_id"]] = float(v)
        if numeric_vals:
            row["best_run_id"] = max(numeric_vals, key=lambda k: numeric_vals[k])
        matrix.append(row)

    return {
        "success": True,
        "runs": selected,
        "metric_comparison": matrix,
    }


def delete_experiment_run(run_id: str) -> bool:
    runs = _load_runs()
    next_runs = [r for r in runs if r.get("run_id") != run_id]
    if len(next_runs) == len(runs):
        return False
    _save_runs(next_runs)
    return True
