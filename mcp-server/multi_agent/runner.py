"""
CLI Runner for Phase 7 Multi-Agent Orchestration System.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

MCP_ROOT = Path(__file__).resolve().parent.parent
if str(MCP_ROOT) not in sys.path:
    sys.path.insert(0, str(MCP_ROOT))

from multi_agent.agents import get_agent_registry  # noqa: E402
from multi_agent.frameworks import get_framework_config, set_framework_config  # noqa: E402
from multi_agent.memory import get_memory_snapshot  # noqa: E402
from multi_agent.observability import get_agent_observability  # noqa: E402
from multi_agent.orchestrator import (  # noqa: E402
    cancel_workflow,
    create_workflow,
    get_workflow_artifacts,
    get_workflow_status,
    get_workflow_trace,
    list_workflows,
    pause_workflow,
    resume_workflow,
    run_workflow,
    submit_approval,
)
from multi_agent.security import get_agent_audit_logs  # noqa: E402


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "item"):
        return _sanitize_json(obj.item())
    return obj


def _compact_workflow(wf: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(wf)
    if "shared_workspace" in out:
        sw = dict(out["shared_workspace"])
        if isinstance(sw.get("rows"), list) and len(sw["rows"]) > 30:
            sw["rows"] = sw["rows"][:30]
        out["shared_workspace"] = sw
    return {"success": True, "workflow": out}


def execute_multi_agent_action(action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = payload or {}

    if action == "registry":
        return {"success": True, "agents": get_agent_registry()}

    if action == "framework_get":
        return get_framework_config()

    if action == "framework_set":
        return set_framework_config(payload.get("framework") or "langgraph")

    if action == "create":
        wf = create_workflow(
            goal=payload.get("goal") or "Analyze this sales dataset.",
            rows=payload.get("rows"),
            dataset_name=payload.get("datasetName") or "sales_dataset",
            framework=payload.get("framework"),
            custom_tasks=payload.get("customTasks"),
            require_approval=bool(payload.get("requireApproval", False)),
            user_role=str(payload.get("userRole") or "analyst"),
            params=payload.get("params"),
        )
        if payload.get("autoRun"):
            wf = run_workflow(wf["workflow_id"], simulate_fail_task_id=payload.get("simulateFailTaskId"))
        return _compact_workflow(wf)

    if action == "run":
        if payload.get("workflowId"):
            wf = run_workflow(payload["workflowId"], simulate_fail_task_id=payload.get("simulateFailTaskId"))
        else:
            wf = create_workflow(
                goal=payload.get("goal") or "Analyze this sales dataset.",
                rows=payload.get("rows"),
                dataset_name=payload.get("datasetName") or "sales_dataset",
                framework=payload.get("framework"),
                custom_tasks=payload.get("customTasks"),
                require_approval=bool(payload.get("requireApproval", False)),
                user_role=str(payload.get("userRole") or "analyst"),
                params=payload.get("params"),
            )
            wf = run_workflow(wf["workflow_id"], simulate_fail_task_id=payload.get("simulateFailTaskId"))
        return _compact_workflow(wf)

    if action == "pause":
        return _compact_workflow(pause_workflow(payload.get("workflowId") or ""))

    if action == "resume":
        return _compact_workflow(resume_workflow(payload.get("workflowId") or "", overrides=payload.get("overrides")))

    if action == "cancel":
        return _compact_workflow(cancel_workflow(payload.get("workflowId") or ""))

    if action == "approve":
        wf = submit_approval(
            payload.get("workflowId") or "",
            approved=bool(payload.get("approved", True)),
            overrides=payload.get("overrides"),
            comment=str(payload.get("comment") or ""),
            auto_resume=bool(payload.get("autoResume", True)),
        )
        return _compact_workflow(wf)

    if action == "status":
        return _compact_workflow(get_workflow_status(payload.get("workflowId") or ""))

    if action == "history":
        return {"success": True, "workflows": list_workflows()}

    if action == "logs":
        wf = get_workflow_status(payload.get("workflowId") or "")
        return {"success": True, "workflow_id": wf["workflow_id"], "agent_logs": wf.get("agent_logs", [])}

    if action == "trace":
        return get_workflow_trace(payload.get("workflowId") or "")

    if action == "artifacts":
        return get_workflow_artifacts(payload.get("workflowId") or "")

    if action == "memory":
        return get_memory_snapshot(payload.get("workflowId"))

    if action == "observability":
        obs = get_agent_observability()
        obs["audit_logs"] = get_agent_audit_logs(25)
        return obs

    raise ValueError(f"Unknown multi-agent action: {action}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if len(sys.argv) < 2:
        print(json.dumps({"success": False, "error": "Multi-agent action required"}))
        return 1

    action = sys.argv[1]
    payload: Dict[str, Any] = {}
    if len(sys.argv) >= 3 and sys.argv[2] and os.path.exists(sys.argv[2]):
        with open(sys.argv[2], "r", encoding="utf-8") as f:
            payload = json.load(f)

    try:
        result = execute_multi_agent_action(action, payload)
        print(json.dumps(_sanitize_json(result), ensure_ascii=False, default=str))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
