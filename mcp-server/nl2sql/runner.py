"""
CLI runner for Phase 5 Natural Language to SQL & LangChain SQL Agent.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

MCP_ROOT = Path(__file__).resolve().parent.parent
if str(MCP_ROOT) not in sys.path:
    sys.path.insert(0, str(MCP_ROOT))

from nl2sql.agent import SQLAgent, ask_nl2sql  # noqa: E402
from nl2sql.connections import (  # noqa: E402
    delete_connection,
    execute_sql_on_connection,
    get_connection,
    list_connections,
    save_connection,
    test_connection_profile,
)
from nl2sql.explainer import explain_sql_query  # noqa: E402
from nl2sql.observability import get_nl2sql_observability, record_nl2sql_metric  # noqa: E402
from nl2sql.optimizer import analyze_query_performance  # noqa: E402
from nl2sql.schema_intel import inspect_database_schema  # noqa: E402
from nl2sql.security import get_audit_logs, record_audit_event, validate_sql_query  # noqa: E402
from nl2sql.storage import (  # noqa: E402
    add_query_history,
    clear_query_history,
    delete_saved_query,
    list_query_history,
    list_saved_queries,
    save_query,
)
from nl2sql.visualizer import recommend_visualizations  # noqa: E402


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


def execute_nl2sql_action(action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = payload or {}
    connection_id = payload.get("connectionId")
    inline_config = payload.get("connectionConfig")
    provider = payload.get("provider") or None
    model = payload.get("model") or None
    allow_write = bool(payload.get("allowWrite", False))
    user_role = str(payload.get("userRole") or "viewer")

    if action == "ask":
        return ask_nl2sql(
            payload.get("question", ""),
            connection_id=connection_id,
            inline_config=inline_config,
            session_id=payload.get("sessionId") or "default",
            limit=int(payload.get("limit") or 500),
            allow_write=allow_write,
            user_role=user_role,
            preferred_chart=payload.get("preferredChart"),
            provider=provider,
            model=model,
        )

    if action == "generate":
        agent = SQLAgent(connection_id=connection_id, inline_config=inline_config, provider=provider, model=model)
        return agent.generate_sql(payload.get("question", ""), session_id=payload.get("sessionId") or "default")

    if action == "validate":
        conn = get_connection(connection_id, inline_config)
        dialect = str(conn.get("type") or "sqlite").lower()
        sqlite_path = conn.get("path") if dialect == "sqlite" else None
        res = validate_sql_query(
            payload.get("sql", ""),
            dialect=dialect,
            allow_write=allow_write,
            user_role=user_role,
            sqlite_db_path=sqlite_path,
        )
        return {"success": True, **res}

    if action == "execute":
        t0 = time.perf_counter()
        conn = get_connection(connection_id, inline_config)
        dialect = str(conn.get("type") or "sqlite").lower()
        sqlite_path = conn.get("path") if dialect == "sqlite" else None
        sql = str(payload.get("sql") or "")
        validation = validate_sql_query(
            sql,
            dialect=dialect,
            allow_write=allow_write,
            user_role=user_role,
            sqlite_db_path=sqlite_path,
        )
        if not validation["valid"]:
            msg = "; ".join(validation["errors"])
            record_audit_event(
                action="execute_sql",
                connection_id=conn.get("id", "unknown"),
                dialect=dialect,
                sql=sql,
                user_role=user_role,
                allowed=False,
                status="blocked",
                error=msg,
            )
            record_nl2sql_metric(
                action="execute",
                dialect=dialect,
                connection_id=conn.get("id", "unknown"),
                status="blocked",
                error=msg,
            )
            raise ValueError(msg)

        exec_res = execute_sql_on_connection(
            conn,
            validation["normalized_sql"],
            limit=int(payload.get("limit") or 500),
            read_only=not (allow_write and validation["write_permitted"]),
        )
        viz = recommend_visualizations(
            exec_res["rows"],
            question=payload.get("question", ""),
            preferred_chart=payload.get("preferredChart"),
        )
        opt = analyze_query_performance(validation["normalized_sql"], connection_id=conn.get("id"), inline_config=conn)
        add_query_history(
            question=payload.get("question", ""),
            sql=validation["normalized_sql"],
            connection_id=conn.get("id", "unknown"),
            dialect=dialect,
            row_count=exec_res["row_count"],
            status="success",
            chart_type=viz["recommended_chart"],
            sql_latency_ms=exec_res["sql_latency_ms"],
        )
        record_audit_event(
            action="execute_sql",
            connection_id=conn.get("id", "unknown"),
            dialect=dialect,
            sql=validation["normalized_sql"],
            user_role=user_role,
            allowed=True,
            status="success",
            row_count=exec_res["row_count"],
        )
        record_nl2sql_metric(
            action="execute",
            dialect=dialect,
            connection_id=conn.get("id", "unknown"),
            status="success",
            sql_latency_ms=exec_res["sql_latency_ms"],
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            row_count=exec_res["row_count"],
            chart_type=viz["recommended_chart"],
        )
        return {
            "success": True,
            "sql": validation["normalized_sql"],
            "validation": validation,
            "columns": exec_res["columns"],
            "rows": exec_res["rows"],
            "row_count": exec_res["row_count"],
            "translated_pipeline": exec_res.get("translated_pipeline"),
            "sql_latency_ms": exec_res["sql_latency_ms"],
            "visualization": viz,
            "optimization": opt,
        }

    if action == "explain":
        schema_info = inspect_database_schema(connection_id, inline_config)
        return explain_sql_query(
            payload.get("sql", ""),
            question=payload.get("question", ""),
            schema_summary=schema_info["summary_text"],
            result_columns=payload.get("columns"),
            provider=provider,
            model=model,
        )

    if action == "optimize":
        return analyze_query_performance(
            payload.get("sql", ""),
            connection_id=connection_id,
            inline_config=inline_config,
        )

    if action == "visualize":
        viz = recommend_visualizations(
            payload.get("rows") or [],
            question=payload.get("question", ""),
            preferred_chart=payload.get("preferredChart"),
        )
        return {"success": True, **viz}

    if action == "schema":
        return inspect_database_schema(connection_id, inline_config)

    if action == "connections_list":
        return {"success": True, "connections": list_connections()}

    if action == "connections_save":
        saved = save_connection(payload)
        return {"success": True, "connection": saved}

    if action == "connections_test":
        conn = get_connection(connection_id, inline_config)
        return test_connection_profile(conn)

    if action == "connections_delete":
        deleted = delete_connection(payload.get("connectionId") or "")
        return {"success": deleted, "deleted": deleted}

    if action == "history_list":
        return {"success": True, "history": list_query_history()}

    if action == "history_clear":
        clear_query_history()
        return {"success": True, "cleared": True}

    if action == "saved_list":
        return {"success": True, "saved": list_saved_queries()}

    if action == "saved_add":
        item = save_query(
            title=payload.get("title", ""),
            sql=payload.get("sql", ""),
            question=payload.get("question", ""),
            connection_id=payload.get("connectionId") or "sample_ecommerce",
            tags=payload.get("tags"),
        )
        return {"success": True, "query": item}

    if action == "saved_delete":
        deleted = delete_saved_query(payload.get("queryId") or "")
        return {"success": deleted, "deleted": deleted}

    if action == "observability":
        obs = get_nl2sql_observability()
        obs["audit_logs"] = get_audit_logs(25)
        return obs

    raise ValueError(f"Unknown nl2sql action: {action}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if len(sys.argv) < 2:
        print(json.dumps({"success": False, "error": "NL2SQL action required"}))
        return 1

    action = sys.argv[1]
    payload: Dict[str, Any] = {}
    if len(sys.argv) >= 3 and sys.argv[2] and os.path.exists(sys.argv[2]):
        with open(sys.argv[2], "r", encoding="utf-8") as f:
            payload = json.load(f)

    try:
        result = execute_nl2sql_action(action, payload)
        print(json.dumps(_sanitize_json(result), ensure_ascii=False, default=str))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
