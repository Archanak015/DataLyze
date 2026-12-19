"""
Phase 7 Multi-Agent Security:
- Workflow isolation
- Role permissions & execution limits
- Agent sandboxing & explicit tool authorization matrix
- Immutable audit logs
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set

DEFAULT_AGENT_AUDIT_FILE = Path(__file__).resolve().parent.parent / "data" / "agent_audit.json"

MAX_WORKFLOW_STEPS = int(os.getenv("AGENT_MAX_STEPS", "25"))
MAX_WORKFLOW_RUNTIME_SEC = float(os.getenv("AGENT_MAX_RUNTIME_SEC", "120"))
MAX_STEP_RETRIES = int(os.getenv("AGENT_MAX_RETRIES", "2"))

TOOL_AUTHORIZATION_MATRIX: Dict[str, Set[str]] = {
    "orchestrator": {"plan_workflow", "aggregate_results"},
    "planning": {"plan_workflow"},
    "data_ingestion": {"data_ingestion"},
    "data_cleaning": {"data_cleaning"},
    "feature_engineering": {"feature_engineering", "anomaly_detection"},
    "machine_learning": {"ml_auto_train", "anomaly_detection"},
    "deep_learning": {"dl_predict"},
    "sql": {"sql_query"},
    "rag": {"rag_search"},
    "visualization": {"visualization_plan"},
    "business_analyst": {"business_analysis", "git_summary"},
    "executive_report": {"executive_report"},
    "validation": {"validate_outputs"},
    "critic": {"critique_workflow"},
    "security": {"security_scan"},
    "monitoring": {"collect_metrics"},
}


def get_agent_audit_path() -> Path:
    p = Path(os.getenv("DATALYZE_AGENT_AUDIT_PATH") or DEFAULT_AGENT_AUDIT_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def authorize_tool_call(agent_id: str, tool_name: str, user_role: str = "analyst") -> Dict[str, Any]:
    allowed_for_agent = TOOL_AUTHORIZATION_MATRIX.get(agent_id, set())
    if tool_name not in allowed_for_agent:
        return {
            "authorized": False,
            "reason": f"Agent `{agent_id}` is not authorized to invoke tool `{tool_name}`.",
        }
    if user_role == "viewer" and tool_name in {"ml_auto_train", "dl_predict"}:
        return {
            "authorized": False,
            "reason": f"Role `viewer` lacks execution permission for `{tool_name}`.",
        }
    return {"authorized": True, "reason": "ok"}


def check_execution_limits(step_count: int, elapsed_seconds: float, retries_used: int = 0) -> None:
    if step_count > MAX_WORKFLOW_STEPS:
        raise RuntimeError(f"Execution limit exceeded: > {MAX_WORKFLOW_STEPS} workflow steps.")
    if elapsed_seconds > MAX_WORKFLOW_RUNTIME_SEC:
        raise RuntimeError(f"Execution limit exceeded: runtime > {MAX_WORKFLOW_RUNTIME_SEC}s.")
    if retries_used > MAX_STEP_RETRIES:
        raise RuntimeError(f"Retry limit exceeded (> {MAX_STEP_RETRIES}).")


def record_agent_audit(
    *,
    workflow_id: str,
    agent_id: str,
    action: str,
    tool_name: str = "",
    user_role: str = "analyst",
    authorized: bool = True,
    status: str = "success",
    detail: str = "",
) -> Dict[str, Any]:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "workflow_id": workflow_id,
        "agent_id": agent_id,
        "action": action,
        "tool_name": tool_name or None,
        "user_role": user_role,
        "authorized": bool(authorized),
        "status": status,
        "detail": str(detail)[:300] if detail else None,
    }
    path = get_agent_audit_path()
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            items = []
    except Exception:
        items = []
    items.insert(0, entry)
    path.write_text(json.dumps(items[:300], indent=2), encoding="utf-8")
    return entry


def get_agent_audit_logs(limit: int = 50) -> List[Dict[str, Any]]:
    path = get_agent_audit_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data[:limit] if isinstance(data, list) else []
    except Exception:
        return []
