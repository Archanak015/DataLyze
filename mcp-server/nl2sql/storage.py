"""
NL2SQL Persistence: Query History, Saved Queries, and Multi-turn Agent Memory.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_HISTORY_FILE = Path(__file__).resolve().parent.parent / "data" / "nl2sql_history.json"
DEFAULT_SAVED_FILE = Path(__file__).resolve().parent.parent / "data" / "nl2sql_saved.json"
DEFAULT_MEMORY_DIR = Path(__file__).resolve().parent.parent / "data" / "nl2sql_memory"


def get_history_path() -> Path:
    p = Path(os.getenv("DATALYZE_NL2SQL_HISTORY_PATH") or DEFAULT_HISTORY_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def get_saved_path() -> Path:
    p = Path(os.getenv("DATALYZE_NL2SQL_SAVED_PATH") or DEFAULT_SAVED_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def get_memory_dir() -> Path:
    d = Path(os.getenv("DATALYZE_NL2SQL_MEMORY_DIR") or DEFAULT_MEMORY_DIR)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_json_list(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def add_query_history(
    *,
    question: Optional[str],
    sql: str,
    connection_id: str,
    dialect: str,
    row_count: int = 0,
    status: str = "success",
    chart_type: Optional[str] = None,
    sql_latency_ms: float = 0.0,
) -> Dict[str, Any]:
    entry = {
        "id": f"hist_{int(time.time() * 1000)}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question or "",
        "sql": sql,
        "connection_id": connection_id,
        "dialect": dialect,
        "row_count": int(row_count),
        "status": status,
        "chart_type": chart_type,
        "sql_latency_ms": round(float(sql_latency_ms), 2),
    }
    items = _read_json_list(get_history_path())
    items.insert(0, entry)
    get_history_path().write_text(json.dumps(items[:150], indent=2), encoding="utf-8")
    return entry


def list_query_history(limit: int = 40) -> List[Dict[str, Any]]:
    return _read_json_list(get_history_path())[:limit]


def clear_query_history() -> bool:
    get_history_path().write_text("[]", encoding="utf-8")
    return True


def save_query(
    *,
    title: str,
    sql: str,
    question: str = "",
    connection_id: str = "sample_ecommerce",
    tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    clean_title = str(title or "").strip()
    if not clean_title:
        raise ValueError("Saved query title is required.")
    if not str(sql or "").strip():
        raise ValueError("SQL statement is required.")

    entry = {
        "id": f"sq_{int(time.time() * 1000)}",
        "title": clean_title,
        "sql": sql.strip(),
        "question": question.strip(),
        "connection_id": connection_id,
        "tags": tags or [],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    items = _read_json_list(get_saved_path())
    items.insert(0, entry)
    get_saved_path().write_text(json.dumps(items, indent=2), encoding="utf-8")
    return entry


def list_saved_queries() -> List[Dict[str, Any]]:
    return _read_json_list(get_saved_path())


def delete_saved_query(query_id: str) -> bool:
    items = _read_json_list(get_saved_path())
    remaining = [q for q in items if q.get("id") != query_id]
    if len(remaining) == len(items):
        return False
    get_saved_path().write_text(json.dumps(remaining, indent=2), encoding="utf-8")
    return True


def load_sql_memory(session_id: str) -> List[Dict[str, str]]:
    safe_id = "".join(c for c in str(session_id or "default") if c.isalnum() or c in "._-") or "default"
    path = get_memory_dir() / f"{safe_id}.json"
    return _read_json_list(path)[-8:]


def append_sql_memory(session_id: str, question: str, sql: str, explanation: str = "") -> None:
    safe_id = "".join(c for c in str(session_id or "default") if c.isalnum() or c in "._-") or "default"
    path = get_memory_dir() / f"{safe_id}.json"
    items = _read_json_list(path)
    items.append({
        "question": question,
        "sql": sql,
        "summary": explanation[:240],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    path.write_text(json.dumps(items[-20:], indent=2), encoding="utf-8")
