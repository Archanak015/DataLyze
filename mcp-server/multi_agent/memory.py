"""
Hierarchical Memory Manager for Multi-Agent Workflows:
- Short-term memory (volatile step context)
- Long-term memory (cross-workflow learned insights)
- Workflow memory & checkpoints (disk-persisted JSON)
- Conversation memory
- Shared workspace & artifacts
- Task history
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / "data" / "agent_workflows"
DEFAULT_LTM_FILE = Path(__file__).resolve().parent.parent / "data" / "agent_long_term_memory.json"


def get_workflows_dir() -> Path:
    d = Path(os.getenv("DATALYZE_AGENT_WORKFLOWS_DIR") or DEFAULT_WORKFLOWS_DIR)
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_ltm_path() -> Path:
    p = Path(os.getenv("DATALYZE_AGENT_LTM_PATH") or DEFAULT_LTM_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _workflow_file(workflow_id: str) -> Path:
    clean = "".join(c for c in str(workflow_id or "wf") if c.isalnum() or c in "._-") or "wf"
    return get_workflows_dir() / f"{clean}.json"


def save_workflow_state(state: Dict[str, Any]) -> Dict[str, Any]:
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    _workflow_file(state["workflow_id"]).write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    return state


def load_workflow_state(workflow_id: str) -> Optional[Dict[str, Any]]:
    path = _workflow_file(workflow_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def list_saved_workflows(limit: int = 50) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for p in get_workflows_dir().glob("*.json"):
        try:
            wf = json.loads(p.read_text(encoding="utf-8"))
            items.append({
                "workflow_id": wf.get("workflow_id"),
                "goal": wf.get("goal"),
                "framework": wf.get("framework"),
                "status": wf.get("status"),
                "current_step": wf.get("current_step"),
                "total_steps": len(wf.get("tasks", [])),
                "completed_steps": sum(1 for t in wf.get("tasks", []) if t.get("status") == "completed"),
                "pending_approval": wf.get("pending_approval"),
                "created_at": wf.get("created_at"),
                "updated_at": wf.get("updated_at"),
            })
        except Exception:
            continue
    items.sort(key=lambda x: str(x.get("updated_at") or ""), reverse=True)
    return items[:limit]


def append_long_term_memory(topic: str, insight: str, source_workflow: str) -> Dict[str, Any]:
    path = get_ltm_path()
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entries, list):
            entries = []
    except Exception:
        entries = []

    entry = {
        "topic": str(topic)[:100],
        "insight": str(insight)[:500],
        "source_workflow": source_workflow,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    entries.insert(0, entry)
    path.write_text(json.dumps(entries[:100], indent=2), encoding="utf-8")
    return entry


def get_memory_snapshot(workflow_id: Optional[str] = None) -> Dict[str, Any]:
    path = get_ltm_path()
    try:
        ltm = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    except Exception:
        ltm = []

    wf = load_workflow_state(workflow_id) if workflow_id else None
    return {
        "success": True,
        "short_term_memory": (wf or {}).get("short_term_memory", {}),
        "workflow_memory": {
            "workflow_id": wf.get("workflow_id"),
            "status": wf.get("status"),
            "overrides": wf.get("manual_overrides", {}),
        } if wf else None,
        "conversation_memory": (wf or {}).get("conversation_memory", []),
        "shared_workspace": (wf or {}).get("shared_workspace", {}),
        "task_history": (wf or {}).get("task_history", []),
        "long_term_memory": ltm[:25],
    }
