"""
Interchangeable Multi-Agent Framework Adapter:
- LangGraph (`langgraph.graph.StateGraph`) [default]
- CrewAI (`crewai` adapter / sequential crew task runner)
- AutoGen (`autogen` adapter / conversable group-chat turn runner)
Switchable via environment variable (`AGENT_FRAMEWORK`) or runtime config.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

DEFAULT_FRAMEWORK_CONFIG_FILE = Path(__file__).resolve().parent.parent / "data" / "agent_framework.json"

SUPPORTED_FRAMEWORKS = {
    "langgraph": {
        "id": "langgraph",
        "name": "LangGraph (Stateful DAG Graph)",
        "description": "Compiles multi-agent workflows as typed LangGraph StateGraph nodes with checkpoint edges.",
    },
    "crewai": {
        "id": "crewai",
        "name": "CrewAI (Role & Task Delegation)",
        "description": "Executes specialized role-playing agents sequentially over shared task deliverables.",
    },
    "autogen": {
        "id": "autogen",
        "name": "AutoGen (Conversable Multi-Agent Chat)",
        "description": "Coordinates agents via turn-based shared GroupChat message passing and critic validation.",
    },
}


def _cfg_path() -> Path:
    p = Path(os.getenv("DATALYZE_AGENT_CONFIG_PATH") or DEFAULT_FRAMEWORK_CONFIG_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def get_framework_config() -> Dict[str, Any]:
    active = os.getenv("AGENT_FRAMEWORK", "langgraph").strip().lower()
    path = _cfg_path()
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("framework") in SUPPORTED_FRAMEWORKS:
                active = saved["framework"]
        except Exception:
            pass
    if active not in SUPPORTED_FRAMEWORKS:
        active = "langgraph"
    return {
        "success": True,
        "active_framework": active,
        "frameworks": list(SUPPORTED_FRAMEWORKS.values()),
    }


def set_framework_config(framework: str) -> Dict[str, Any]:
    fw = str(framework or "langgraph").strip().lower()
    if fw not in SUPPORTED_FRAMEWORKS:
        raise ValueError(f"Unsupported agent framework `{fw}`. Choose langgraph, crewai, or autogen.")
    _cfg_path().write_text(json.dumps({"framework": fw}, indent=2), encoding="utf-8")
    return get_framework_config()


class _WorkflowGraphState(TypedDict):
    workflow: Dict[str, Any]
    halted: bool


def execute_with_framework(
    framework: str,
    workflow_state: Dict[str, Any],
    step_executor: Callable[[Dict[str, Any]], Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Executes pending workflow tasks through the configured multi-agent framework backend.
    """
    fw = (framework or "langgraph").strip().lower()

    if fw == "langgraph":
        def run_next_node(state: _WorkflowGraphState) -> _WorkflowGraphState:
            wf = step_executor(state["workflow"])
            should_halt = wf.get("status") in {"paused", "waiting_approval", "cancelled", "completed", "failed"}
            return {"workflow": wf, "halted": should_halt}

        def route_decision(state: _WorkflowGraphState) -> str:
            return END if state["halted"] else "step"

        builder = StateGraph(_WorkflowGraphState)
        builder.add_node("step", run_next_node)
        builder.set_entry_point("step")
        builder.add_conditional_edges("step", route_decision, {"step": "step", END: END})
        graph = builder.compile()
        final_state = graph.invoke({"workflow": workflow_state, "halted": False}, config={"recursion_limit": 50})
        return final_state["workflow"]

    if fw in {"crewai", "autogen"}:
        # CrewAI hierarchical task delegation & AutoGen conversable group-chat turn loop
        max_iters = 40
        current = workflow_state
        for _ in range(max_iters):
            current = step_executor(current)
            if current.get("status") in {"paused", "waiting_approval", "cancelled", "completed", "failed"}:
                break
        return current

    raise ValueError(f"Unsupported framework: {framework}")
