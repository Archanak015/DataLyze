"""
NL2SQL & SQL Agent Observability Telemetry:
Tracks SQL latency, AI latency, token usage, query success/failure counts,
and visualization generation metrics.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_NL2SQL_OBS_FILE = Path(__file__).resolve().parent.parent / "data" / "nl2sql_observability.json"


def get_nl2sql_obs_path() -> Path:
    env_p = os.getenv("DATALYZE_NL2SQL_OBS_PATH")
    p = Path(env_p) if env_p else DEFAULT_NL2SQL_OBS_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_obs_events() -> List[Dict[str, Any]]:
    path = get_nl2sql_obs_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def record_nl2sql_metric(
    *,
    action: str,
    dialect: str,
    connection_id: str,
    status: str = "success",
    ai_latency_ms: float = 0.0,
    sql_latency_ms: float = 0.0,
    total_latency_ms: float = 0.0,
    tokens_used: int = 0,
    row_count: int = 0,
    chart_type: str = "",
    error: str = "",
) -> Dict[str, Any]:
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "dialect": dialect,
        "connection_id": connection_id,
        "status": status,
        "ai_latency_ms": round(float(ai_latency_ms), 2),
        "sql_latency_ms": round(float(sql_latency_ms), 2),
        "total_latency_ms": round(float(total_latency_ms), 2),
        "tokens_used": int(tokens_used),
        "row_count": int(row_count),
        "chart_type": chart_type or None,
        "error": error[:300] if error else None,
    }
    events = _load_obs_events()
    events.insert(0, event)
    get_nl2sql_obs_path().write_text(json.dumps(events[:300], indent=2), encoding="utf-8")
    return event


def get_nl2sql_observability() -> Dict[str, Any]:
    events = _load_obs_events()
    total = len(events)
    if total == 0:
        return {
            "success": True,
            "totals": {
                "queries": 0,
                "success_count": 0,
                "failure_count": 0,
                "success_rate_pct": 100.0,
                "total_tokens": 0,
                "avg_ai_latency_ms": 0.0,
                "avg_sql_latency_ms": 0.0,
                "avg_total_latency_ms": 0.0,
                "visualizations_generated": 0,
            },
            "by_chart_type": {},
            "by_dialect": {},
            "recent_events": [],
        }

    success_cnt = sum(1 for e in events if e.get("status") == "success")
    fail_cnt = total - success_cnt
    tot_tokens = sum(int(e.get("tokens_used", 0)) for e in events)
    avg_ai = round(sum(float(e.get("ai_latency_ms", 0.0)) for e in events) / total, 2)
    avg_sql = round(sum(float(e.get("sql_latency_ms", 0.0)) for e in events) / total, 2)
    avg_tot = round(sum(float(e.get("total_latency_ms", 0.0)) for e in events) / total, 2)

    by_chart: Dict[str, int] = {}
    by_dialect: Dict[str, Dict[str, Any]] = {}
    viz_count = 0

    for e in events:
        ct = e.get("chart_type")
        if ct:
            viz_count += 1
            by_chart[ct] = by_chart.get(ct, 0) + 1
        d = e.get("dialect") or "unknown"
        bucket = by_dialect.setdefault(d, {"queries": 0, "failures": 0, "avg_sql_latency_ms": 0.0, "_sum_sql": 0.0})
        bucket["queries"] += 1
        if e.get("status") != "success":
            bucket["failures"] += 1
        bucket["_sum_sql"] += float(e.get("sql_latency_ms", 0.0))

    for bucket in by_dialect.values():
        bucket["avg_sql_latency_ms"] = round(bucket["_sum_sql"] / max(bucket["queries"], 1), 2)
        del bucket["_sum_sql"]

    return {
        "success": True,
        "totals": {
            "queries": total,
            "success_count": success_cnt,
            "failure_count": fail_cnt,
            "success_rate_pct": round((success_cnt / total) * 100.0, 2),
            "total_tokens": tot_tokens,
            "avg_ai_latency_ms": avg_ai,
            "avg_sql_latency_ms": avg_sql,
            "avg_total_latency_ms": avg_tot,
            "visualizations_generated": viz_count,
        },
        "by_chart_type": by_chart,
        "by_dialect": by_dialect,
        "recent_events": events[:25],
    }
