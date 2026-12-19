"""
Phase 7 Multi-Agent Observability:
Tracks workflow duration, agent latency, agent utilization, retries, failures,
token usage, cost estimation, and workflow success rate.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_AGENT_OBS_FILE = Path(__file__).resolve().parent.parent / "data" / "agent_observability.json"


def get_agent_obs_path() -> Path:
    p = Path(os.getenv("DATALYZE_AGENT_OBS_PATH") or DEFAULT_AGENT_OBS_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_obs() -> Dict[str, Any]:
    path = get_agent_obs_path()
    if not path.exists():
        return {"workflows": [], "agent_steps": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("workflows", [])
            data.setdefault("agent_steps", [])
            return data
    except Exception:
        pass
    return {"workflows": [], "agent_steps": []}


def record_agent_step_metric(
    *,
    workflow_id: str,
    agent_id: str,
    latency_ms: float,
    tokens_used: int = 0,
    retries: int = 0,
    status: str = "completed",
) -> None:
    obs = _load_obs()
    obs["agent_steps"].insert(0, {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "workflow_id": workflow_id,
        "agent_id": agent_id,
        "latency_ms": round(float(latency_ms), 2),
        "tokens_used": int(tokens_used),
        "retries": int(retries),
        "status": status,
    })
    obs["agent_steps"] = obs["agent_steps"][:500]
    get_agent_obs_path().write_text(json.dumps(obs, indent=2), encoding="utf-8")


def record_workflow_metric(
    *,
    workflow_id: str,
    framework: str,
    duration_ms: float,
    tokens_used: int,
    retries: int,
    status: str,
    steps_completed: int,
) -> None:
    obs = _load_obs()
    cost_usd = round((tokens_used / 1_000_000.0) * 0.25, 6)
    obs["workflows"].insert(0, {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "workflow_id": workflow_id,
        "framework": framework,
        "duration_ms": round(float(duration_ms), 2),
        "tokens_used": int(tokens_used),
        "estimated_cost_usd": cost_usd,
        "retries": int(retries),
        "status": status,
        "steps_completed": int(steps_completed),
    })
    obs["workflows"] = obs["workflows"][:200]
    get_agent_obs_path().write_text(json.dumps(obs, indent=2), encoding="utf-8")


def get_agent_observability() -> Dict[str, Any]:
    obs = _load_obs()
    wfs = obs["workflows"]
    steps = obs["agent_steps"]

    wf_count = len(wfs)
    wf_success = sum(1 for w in wfs if w.get("status") == "completed")
    wf_failed = sum(1 for w in wfs if w.get("status") == "failed")
    avg_duration = round(sum(float(w.get("duration_ms", 0)) for w in wfs) / max(wf_count, 1), 2)
    tot_tokens = sum(int(s.get("tokens_used", 0)) for s in steps)
    tot_retries = sum(int(s.get("retries", 0)) for s in steps)
    tot_cost = round(sum(float(w.get("estimated_cost_usd", 0)) for w in wfs), 6)

    utilization: Dict[str, Dict[str, Any]] = {}
    for s in steps:
        aid = s.get("agent_id", "unknown")
        bucket = utilization.setdefault(aid, {"runs": 0, "failures": 0, "avg_latency_ms": 0.0, "_sum": 0.0})
        bucket["runs"] += 1
        if s.get("status") == "failed":
            bucket["failures"] += 1
        bucket["_sum"] += float(s.get("latency_ms", 0.0))

    for bucket in utilization.values():
        bucket["avg_latency_ms"] = round(bucket["_sum"] / max(bucket["runs"], 1), 2)
        del bucket["_sum"]

    return {
        "success": True,
        "totals": {
            "workflows": wf_count,
            "completed": wf_success,
            "failed": wf_failed,
            "success_rate_pct": round((wf_success / max(wf_count, 1)) * 100.0, 2) if wf_count else 100.0,
            "avg_workflow_duration_ms": avg_duration,
            "total_agent_steps": len(steps),
            "total_retries": tot_retries,
            "total_tokens": tot_tokens,
            "estimated_cost_usd": tot_cost,
        },
        "agent_utilization": utilization,
        "recent_workflows": wfs[:20],
        "recent_steps": steps[:30],
    }
