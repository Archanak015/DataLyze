"""
Autonomous Multi-Agent Orchestrator & Workflow Engine:
- Dynamic goal decomposition ("Analyze this sales dataset.") & custom DAG builder support
- Dependency resolution, retries & failure recovery
- Human-in-the-Loop (HITL) checkpoints, approvals, manual overrides, pause/resume/cancel
- Agent communication via EventBus, AgentMessage & hierarchical memory
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .agents import instantiate_all_agents
from .communication import AgentMessage, DependencyTaskQueue, EventBus
from .frameworks import execute_with_framework, get_framework_config
from .memory import append_long_term_memory, load_workflow_state, save_workflow_state
from .observability import record_agent_step_metric, record_workflow_metric
from .security import MAX_STEP_RETRIES, check_execution_limits


def _build_default_tasks_for_goal(goal: str, require_approval: bool = False) -> List[Dict[str, Any]]:
    g_low = str(goal or "").lower()
    tasks: List[Dict[str, Any]] = [
        {"task_id": "t_security", "agent_id": "security", "title": "Security & Sandbox Pre-Check", "depends_on": []},
        {"task_id": "t_plan", "agent_id": "planning", "title": "Plan Analytical DAG", "depends_on": ["t_security"]},
        {"task_id": "t_ingest", "agent_id": "data_ingestion", "title": "Inspect & Profile Dataset", "depends_on": ["t_plan"]},
        {"task_id": "t_clean", "agent_id": "data_cleaning", "title": "Clean & Impute Dataset", "depends_on": ["t_ingest"]},
        {"task_id": "t_features", "agent_id": "feature_engineering", "title": "Engineer Features & Detect Anomalies", "depends_on": ["t_clean"]},
        {"task_id": "t_ml", "agent_id": "machine_learning", "title": "Build & Compare ML Models", "depends_on": ["t_features"], "checkpoint": bool(require_approval)},
    ]

    last_modeling_dep = "t_ml"
    if any(k in g_low for k in ("deep learning", "neural", "pytorch")):
        tasks.append({"task_id": "t_dl", "agent_id": "deep_learning", "title": "Train Neural Predictor", "depends_on": ["t_features"]})
        last_modeling_dep = "t_dl"

    if any(k in g_low for k in ("sql", "database", "warehouse", "orders")):
        tasks.append({"task_id": "t_sql", "agent_id": "sql", "title": "Run NL2SQL Warehouse Query", "depends_on": ["t_plan"]})

    if any(k in g_low for k in ("document", "pdf", "rag", "report", "research")):
        tasks.append({"task_id": "t_rag", "agent_id": "rag", "title": "Search Knowledge Base Documents", "depends_on": ["t_plan"]})

    tasks.extend([
        {"task_id": "t_viz", "agent_id": "visualization", "title": "Generate Charts & Dashboard Spec", "depends_on": ["t_clean"]},
        {"task_id": "t_biz", "agent_id": "business_analyst", "title": "Analyze KPIs & Recommend Actions", "depends_on": [last_modeling_dep, "t_viz"]},
        {"task_id": "t_validate", "agent_id": "validation", "title": "Validate Analytical Integrity", "depends_on": ["t_biz"]},
        {"task_id": "t_critic", "agent_id": "critic", "title": "Critic Peer Review", "depends_on": ["t_validate"]},
        {"task_id": "t_exec", "agent_id": "executive_report", "title": "Generate Executive Summary & Report", "depends_on": ["t_critic"]},
        {"task_id": "t_monitor", "agent_id": "monitoring", "title": "Record Telemetry & Finalize", "depends_on": ["t_exec"]},
    ])
    return tasks


def create_workflow(
    *,
    goal: str,
    rows: Optional[List[Dict[str, Any]]] = None,
    dataset_name: str = "sales_dataset",
    framework: Optional[str] = None,
    custom_tasks: Optional[List[Dict[str, Any]]] = None,
    require_approval: bool = False,
    user_role: str = "analyst",
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    clean_goal = str(goal or "").strip() or "Analyze this sales dataset."
    fw = (framework or get_framework_config()["active_framework"]).strip().lower()
    wf_id = f"wf_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    raw_tasks = custom_tasks if (isinstance(custom_tasks, list) and len(custom_tasks) > 0) else _build_default_tasks_for_goal(clean_goal, require_approval=require_approval)
    normalized_tasks: List[Dict[str, Any]] = []
    for idx, t in enumerate(raw_tasks):
        normalized_tasks.append({
            "task_id": t.get("task_id") or f"task_{idx + 1}",
            "agent_id": t.get("agent_id") or "orchestrator",
            "title": t.get("title") or t.get("agent_id") or f"Step {idx + 1}",
            "depends_on": list(t.get("depends_on") or []),
            "checkpoint": bool(t.get("checkpoint", False)),
            "status": "pending",
            "retries": 0,
            "error": None,
            "output": None,
            "latency_ms": 0.0,
        })

    now = datetime.now(timezone.utc).isoformat()
    state: Dict[str, Any] = {
        "workflow_id": wf_id,
        "goal": clean_goal,
        "dataset_name": dataset_name,
        "framework": fw,
        "user_role": user_role,
        "status": "created",
        "current_step": None,
        "pending_approval": None,
        "manual_overrides": {},
        "tasks": normalized_tasks,
        "short_term_memory": {"goal": clean_goal},
        "conversation_memory": [{"role": "user", "content": clean_goal, "timestamp": now}],
        "shared_workspace": {
            "goal": clean_goal,
            "dataset_name": dataset_name,
            "rows": rows or [],
            "artifacts": {},
        },
        "params": params or {},
        "messages": [],
        "events": [],
        "agent_logs": [],
        "task_history": [],
        "metrics": {
            "total_tokens": 0,
            "total_retries": 0,
            "duration_ms": 0.0,
        },
        "created_at": now,
        "updated_at": now,
    }
    save_workflow_state(state)
    return state


def _run_workflow_internal(wf: Dict[str, Any], simulate_fail_task_id: Optional[str] = None) -> Dict[str, Any]:
    wf["status"] = "running"
    t_start = time.perf_counter()
    agents = instantiate_all_agents()
    bus = EventBus(wf.get("events", []))
    bus.publish("workflow_started", "orchestrator", {"workflow_id": wf["workflow_id"], "framework": wf["framework"]})

    def _step_executor(state: Dict[str, Any]) -> Dict[str, Any]:
        # Re-load latest disk status so external pause/cancel signals are honored
        latest = load_workflow_state(state["workflow_id"])
        if latest and latest.get("status") in {"paused", "cancelled"}:
            state["status"] = latest["status"]
            return state

        queue = DependencyTaskQueue(state["tasks"])
        next_task = queue.next_ready_task()
        if next_task is None:
            if queue.has_blocked_deadlock():
                state["status"] = "failed"
                bus.publish("workflow_failed", "orchestrator", {"reason": "Blocked task dependencies"})
            else:
                state["status"] = "completed"
                state["current_step"] = None
                bus.publish("workflow_finished", "orchestrator", {"workflow_id": state["workflow_id"]})
            return state

        tid = next_task["task_id"]
        aid = next_task["agent_id"]
        state["current_step"] = tid
        next_task["status"] = "running"

        check_execution_limits(
            step_count=len(state["task_history"]) + 1,
            elapsed_seconds=time.perf_counter() - t_start,
            retries_used=next_task.get("retries", 0),
        )

        # Apply any human-in-the-loop manual overrides for this task or global params
        merged_params = {
            **(state.get("params") or {}),
            **(state.get("manual_overrides") or {}),
            **(next_task.get("override_params") or {}),
        }

        bus.publish("task_started", aid, {"task_id": tid, "title": next_task["title"]})
        agent = agents.get(aid) or agents["orchestrator"]

        succeeded = False
        last_err = ""
        for attempt in range(MAX_STEP_RETRIES + 1):
            try:
                if simulate_fail_task_id and tid == simulate_fail_task_id and attempt == 0:
                    raise RuntimeError("Simulated transient failure to verify automatic retry")
                step_res = agent.execute_step(
                    workflow_id=state["workflow_id"],
                    goal=state["goal"],
                    shared_workspace=state["shared_workspace"],
                    params=merged_params,
                    user_role=state.get("user_role", "analyst"),
                )
                next_task["status"] = "completed"
                next_task["output"] = step_res["outputs"]
                next_task["latency_ms"] = step_res["latency_ms"]
                state["shared_workspace"]["artifacts"][aid] = step_res["outputs"]
                state["short_term_memory"][tid] = step_res["reasoning"]
                state["agent_logs"].append(step_res["log"])
                state["task_history"].append({
                    "task_id": tid,
                    "agent_id": aid,
                    "title": next_task["title"],
                    "status": "completed",
                    "latency_ms": step_res["latency_ms"],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                state["metrics"]["total_tokens"] += int(step_res["tokens_used"])

                msg = AgentMessage(
                    sender=aid,
                    recipient="orchestrator",
                    topic="artifact_ready",
                    payload={"task_id": tid, "keys": list(step_res["outputs"].keys())},
                )
                state["messages"].append(msg.to_dict())
                bus.publish("task_completed", aid, {"task_id": tid, "latency_ms": step_res["latency_ms"]})
                record_agent_step_metric(
                    workflow_id=state["workflow_id"],
                    agent_id=aid,
                    latency_ms=step_res["latency_ms"],
                    tokens_used=step_res["tokens_used"],
                    retries=next_task["retries"],
                    status="completed",
                )
                succeeded = True
                break
            except Exception as exc:
                last_err = str(exc)
                next_task["retries"] = int(next_task.get("retries", 0)) + 1
                state["metrics"]["total_retries"] += 1
                bus.publish("task_retry", aid, {"task_id": tid, "attempt": attempt + 1, "error": last_err})

        if not succeeded:
            next_task["status"] = "failed"
            next_task["error"] = last_err
            state["status"] = "failed"
            state["task_history"].append({
                "task_id": tid,
                "agent_id": aid,
                "title": next_task["title"],
                "status": "failed",
                "error": last_err,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            record_agent_step_metric(
                workflow_id=state["workflow_id"],
                agent_id=aid,
                latency_ms=0.0,
                retries=next_task["retries"],
                status="failed",
            )
            save_workflow_state(state)
            return state

        # Human-in-the-Loop approval checkpoint pause
        if next_task.get("checkpoint") and not next_task.get("approved"):
            state["status"] = "waiting_approval"
            state["pending_approval"] = {
                "task_id": tid,
                "agent_id": aid,
                "title": next_task["title"],
                "requested_at": datetime.now(timezone.utc).isoformat(),
                "summary": f"Checkpoint reached after `{next_task['title']}`. Review artifacts before continuing.",
            }
            bus.publish("approval_requested", aid, state["pending_approval"])

        state["events"] = bus.events
        save_workflow_state(state)
        return state

    final_wf = execute_with_framework(wf["framework"], wf, _step_executor)
    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    final_wf["events"] = bus.events
    final_wf["metrics"]["duration_ms"] = round(float(final_wf["metrics"].get("duration_ms", 0.0)) + elapsed_ms, 2)
    save_workflow_state(final_wf)

    if final_wf["status"] in {"completed", "failed"}:
        exec_block = final_wf["shared_workspace"].get("artifacts", {}).get("executive_report") or {}
        exec_out = exec_block.get("executive_report") or exec_block
        exec_summary = exec_out.get("summary_markdown") or exec_out.get("report_markdown")
        if exec_summary and final_wf["status"] == "completed":
            append_long_term_memory(final_wf["dataset_name"], exec_summary[:350], final_wf["workflow_id"])
        record_workflow_metric(
            workflow_id=final_wf["workflow_id"],
            framework=final_wf["framework"],
            duration_ms=final_wf["metrics"]["duration_ms"],
            tokens_used=final_wf["metrics"]["total_tokens"],
            retries=final_wf["metrics"]["total_retries"],
            status=final_wf["status"],
            steps_completed=sum(1 for t in final_wf["tasks"] if t.get("status") == "completed"),
        )

    return final_wf


def run_workflow(workflow_id: str, *, simulate_fail_task_id: Optional[str] = None) -> Dict[str, Any]:
    wf = load_workflow_state(workflow_id)
    if not wf:
        raise ValueError(f"Workflow `{workflow_id}` not found.")
    if wf.get("status") == "cancelled":
        raise ValueError(f"Workflow `{workflow_id}` was cancelled.")
    return _run_workflow_internal(wf, simulate_fail_task_id=simulate_fail_task_id)


def pause_workflow(workflow_id: str) -> Dict[str, Any]:
    wf = load_workflow_state(workflow_id)
    if not wf:
        raise ValueError(f"Workflow `{workflow_id}` not found.")
    if wf.get("status") not in {"completed", "cancelled", "failed"}:
        wf["status"] = "paused"
    return save_workflow_state(wf)


def submit_approval(
    workflow_id: str,
    *,
    approved: bool = True,
    overrides: Optional[Dict[str, Any]] = None,
    comment: str = "",
    auto_resume: bool = True,
) -> Dict[str, Any]:
    wf = load_workflow_state(workflow_id)
    if not wf:
        raise ValueError(f"Workflow `{workflow_id}` not found.")
    if overrides:
        wf["manual_overrides"].update(overrides)
    if comment:
        wf["conversation_memory"].append({
            "role": "human_reviewer",
            "content": comment,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
    pending = wf.get("pending_approval")
    if pending:
        for t in wf["tasks"]:
            if t["task_id"] == pending["task_id"]:
                t["approved"] = bool(approved)
        wf["pending_approval"] = None

    if not approved:
        wf["status"] = "cancelled"
        return save_workflow_state(wf)

    save_workflow_state(wf)
    if auto_resume:
        return _run_workflow_internal(wf)
    wf["status"] = "paused"
    return save_workflow_state(wf)


def resume_workflow(workflow_id: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    wf = load_workflow_state(workflow_id)
    if not wf:
        raise ValueError(f"Workflow `{workflow_id}` not found.")
    if wf.get("status") == "cancelled":
        raise ValueError(f"Cannot resume cancelled workflow `{workflow_id}`.")
    if overrides:
        wf["manual_overrides"].update(overrides)
    if wf.get("pending_approval"):
        return submit_approval(workflow_id, approved=True, overrides=overrides, auto_resume=True)
    save_workflow_state(wf)
    return _run_workflow_internal(wf)


def cancel_workflow(workflow_id: str) -> Dict[str, Any]:
    wf = load_workflow_state(workflow_id)
    if not wf:
        raise ValueError(f"Workflow `{workflow_id}` not found.")
    wf["status"] = "cancelled"
    wf["pending_approval"] = None
    for t in wf["tasks"]:
        if t["status"] in {"pending", "running"}:
            t["status"] = "cancelled"
    return save_workflow_state(wf)


def get_workflow_status(workflow_id: str) -> Dict[str, Any]:
    wf = load_workflow_state(workflow_id)
    if not wf:
        raise ValueError(f"Workflow `{workflow_id}` not found.")
    return wf


def list_workflows() -> List[Dict[str, Any]]:
    from .memory import list_saved_workflows
    return list_saved_workflows()


def get_workflow_trace(workflow_id: str) -> Dict[str, Any]:
    wf = get_workflow_status(workflow_id)
    return {
        "success": True,
        "workflow_id": workflow_id,
        "framework": wf.get("framework"),
        "status": wf.get("status"),
        "tasks": [
            {k: t.get(k) for k in ("task_id", "agent_id", "title", "depends_on", "status", "retries", "latency_ms", "error")}
            for t in wf.get("tasks", [])
        ],
        "messages": wf.get("messages", []),
        "events": wf.get("events", []),
        "agent_logs": wf.get("agent_logs", []),
    }


def get_workflow_artifacts(workflow_id: str) -> Dict[str, Any]:
    wf = get_workflow_status(workflow_id)
    return {
        "success": True,
        "workflow_id": workflow_id,
        "artifacts": wf.get("shared_workspace", {}).get("artifacts", {}),
    }
