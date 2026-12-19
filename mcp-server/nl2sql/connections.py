"""
Multi-Database Connection Isolation & Safe Execution Engine:
Supports SQLite, PostgreSQL, MySQL, and MongoDB (including SQL->Aggregation translation).
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from utils.sql_runner import get_default_sample_db

DEFAULT_CONN_FILE = Path(__file__).resolve().parent.parent / "data" / "nl2sql_connections.json"
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_QUERY_TIMEOUT = float(os.getenv("NL2SQL_QUERY_TIMEOUT_SEC", "10.0"))


def get_connections_path() -> Path:
    env_p = os.getenv("DATALYZE_NL2SQL_CONN_PATH")
    p = Path(env_p) if env_p else DEFAULT_CONN_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _builtin_connections() -> List[Dict[str, Any]]:
    sample_db = get_default_sample_db()
    students_db = PROJECT_ROOT / "DB" / "Students.db"
    items: List[Dict[str, Any]] = [
        {
            "id": "sample_ecommerce",
            "name": "Sample E-Commerce (SQLite)",
            "type": "sqlite",
            "path": sample_db,
            "builtin": True,
            "read_only": True,
        }
    ]
    if students_db.exists():
        items.append({
            "id": "students_db",
            "name": "Students Database (SQLite)",
            "type": "sqlite",
            "path": str(students_db),
            "builtin": True,
            "read_only": True,
        })
    return items


def _load_saved_connections() -> List[Dict[str, Any]]:
    path = get_connections_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _mask_connection(conn: Dict[str, Any]) -> Dict[str, Any]:
    masked = {k: v for k, v in conn.items() if k not in {"password", "uri"}}
    masked["has_password"] = bool(conn.get("password"))
    masked["has_uri"] = bool(conn.get("uri"))
    return masked


def list_connections() -> List[Dict[str, Any]]:
    all_conns = _builtin_connections() + _load_saved_connections()
    return [_mask_connection(c) for c in all_conns]


def get_connection(connection_id: Optional[str] = None, inline_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if inline_config and inline_config.get("type"):
        cfg = dict(inline_config)
        cfg.setdefault("id", inline_config.get("id") or f"inline_{cfg['type']}")
        if cfg["type"] == "sqlite" and (not cfg.get("path") or str(cfg["path"]).lower() in {"sample", "sample_ecommerce", "default"}):
            cfg["path"] = get_default_sample_db()
        return cfg

    cid = (connection_id or "sample_ecommerce").strip()
    for c in _builtin_connections() + _load_saved_connections():
        if c.get("id") == cid:
            return dict(c)

    if cid in {"sample", "default"}:
        return _builtin_connections()[0]

    raise ValueError(f"Database connection `{cid}` not found.")


def save_connection(payload: Dict[str, Any]) -> Dict[str, Any]:
    conn_type = str(payload.get("type") or "").strip().lower()
    if conn_type not in {"sqlite", "postgres", "mysql", "mongodb"}:
        raise ValueError("Connection type must be sqlite, postgres, mysql, or mongodb.")

    cid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(payload.get("id") or payload.get("name") or f"db_{int(time.time())}")).strip("_").lower()
    if cid in {"sample_ecommerce", "students_db"}:
        raise ValueError(f"Cannot overwrite built-in connection `{cid}`.")

    entry: Dict[str, Any] = {
        "id": cid,
        "name": str(payload.get("name") or cid).strip(),
        "type": conn_type,
        "host": payload.get("host"),
        "port": payload.get("port"),
        "user": payload.get("user"),
        "password": payload.get("password"),
        "database": payload.get("database"),
        "path": payload.get("path"),
        "uri": payload.get("uri"),
        "ssl": bool(payload.get("ssl", False)),
        "read_only": bool(payload.get("read_only", True)),
        "builtin": False,
    }
    saved = [c for c in _load_saved_connections() if c.get("id") != cid]
    saved.append(entry)
    get_connections_path().write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return _mask_connection(entry)


def delete_connection(connection_id: str) -> bool:
    saved = _load_saved_connections()
    remaining = [c for c in saved if c.get("id") != connection_id]
    if len(remaining) == len(saved):
        return False
    get_connections_path().write_text(json.dumps(remaining, indent=2), encoding="utf-8")
    return True


def _coerce_literal(val: str) -> Any:
    v = val.strip()
    if (v.startswith("'") and v.endswith("'")) or (v.startswith('"') and v.endswith('"')):
        return v[1:-1]
    if v.lower() == "true":
        return True
    if v.lower() == "false":
        return False
    try:
        if "." in v:
            return float(v)
        return int(v)
    except ValueError:
        return v


def translate_sql_to_mongo_pipeline(sql: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Translates standard analytics SELECT SQL queries into MongoDB aggregation pipelines:
    Supports SELECT fields & aggregates (COUNT/SUM/AVG/MIN/MAX), FROM collection,
    WHERE comparisons (=, !=, >, >=, <, <=, LIKE), GROUP BY, HAVING, ORDER BY, and LIMIT.
    """
    cleaned = " ".join(str(sql or "").strip().rstrip(";").split())
    match_sel = re.match(
        r"^SELECT\s+(?P<select>.+?)\s+FROM\s+(?P<collection>[A-Za-z0-9_.\-]+)(?P<rest>.*)$",
        cleaned,
        re.I,
    )
    if not match_sel:
        raise ValueError("MongoDB translator expects `SELECT ... FROM <collection> ...` syntax.")

    collection = match_sel.group("collection").strip('"`[]')
    select_raw = match_sel.group("select").strip()
    rest = match_sel.group("rest").strip()

    def _extract_clause(text: str, kw: str, stops: List[str]) -> str:
        stop_alt = "|".join(rf"\b{s}\b" for s in stops)
        pat = rf"\b{kw}\b\s+(?P<body>.+?)(?=(?:{stop_alt}|$))"
        m = re.search(pat, text, re.I)
        return m.group("body").strip() if m else ""

    where_raw = _extract_clause(rest, "WHERE", ["GROUP\\s+BY", "HAVING", "ORDER\\s+BY", "LIMIT", "OFFSET"])
    group_raw = _extract_clause(rest, "GROUP\\s+BY", ["HAVING", "ORDER\\s+BY", "LIMIT", "OFFSET"])
    order_raw = _extract_clause(rest, "ORDER\\s+BY", ["LIMIT", "OFFSET"])
    limit_raw = _extract_clause(rest, "LIMIT", ["OFFSET"])
    offset_raw = _extract_clause(rest, "OFFSET", [])

    pipeline: List[Dict[str, Any]] = []

    if where_raw:
        and_parts = re.split(r"\s+\bAND\b\s+", where_raw, flags=re.I)
        match_doc: Dict[str, Any] = {}
        op_map = {">=": "$gte", "<=": "$lte", "!=": "$ne", "<>": "$ne", "=": "$eq", ">": "$gt", "<": "$lt"}
        for part in and_parts:
            m_like = re.match(r"^([A-Za-z0-9_.]+)\s+LIKE\s+(.+)$", part.strip(), re.I)
            if m_like:
                col = m_like.group(1).strip('"`')
                pat = str(_coerce_literal(m_like.group(2))).replace("%", ".*")
                match_doc[col] = {"$regex": f"^{pat}$", "$options": "i"}
                continue
            m_cmp = re.match(r"^([A-Za-z0-9_.]+)\s*(>=|<=|!=|<>|=|>|<)\s*(.+)$", part.strip())
            if m_cmp:
                col = m_cmp.group(1).strip('"`')
                op = op_map[m_cmp.group(2)]
                val = _coerce_literal(m_cmp.group(3))
                match_doc[col] = val if op == "$eq" else {op: val}
        if match_doc:
            pipeline.append({"$match": match_doc})

    select_items = [s.strip() for s in select_raw.split(",") if s.strip()]
    has_agg = any(re.search(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", item, re.I) for item in select_items)

    if group_raw or has_agg:
        group_cols = [g.strip().strip('"`') for g in group_raw.split(",") if g.strip()] if group_raw else []
        group_id: Any = None
        if len(group_cols) == 1:
            group_id = f"${group_cols[0]}"
        elif len(group_cols) > 1:
            group_id = {c: f"${c}" for c in group_cols}

        group_stage: Dict[str, Any] = {"_id": group_id}
        project_stage: Dict[str, Any] = {"_id": 0}
        if len(group_cols) == 1:
            project_stage[group_cols[0]] = "$_id"
        elif len(group_cols) > 1:
            for c in group_cols:
                project_stage[c] = f"$_id.{c}"

        agg_map = {"SUM": "$sum", "AVG": "$avg", "MIN": "$min", "MAX": "$max"}
        for idx, item in enumerate(select_items):
            alias_match = re.match(r"^(?P<expr>.+?)\s+AS\s+(?P<alias>[A-Za-z0-9_]+)$", item, re.I)
            expr = (alias_match.group("expr") if alias_match else item).strip()
            alias = (alias_match.group("alias") if alias_match else f"col_{idx}").strip('"`')

            agg_m = re.match(r"^(COUNT|SUM|AVG|MIN|MAX)\s*\(\s*([^)]+)\s*\)$", expr, re.I)
            if agg_m:
                fn = agg_m.group(1).upper()
                col_arg = agg_m.group(2).strip().strip('"`')
                out_name = alias if alias_match else f"{fn.lower()}_{'rows' if col_arg == '*' else col_arg}"
                if fn == "COUNT":
                    group_stage[out_name] = {"$sum": 1}
                else:
                    group_stage[out_name] = {agg_map[fn]: f"${col_arg}"}
                project_stage[out_name] = 1
            elif expr not in group_cols:
                clean_col = expr.strip('"`')
                if clean_col in group_cols:
                    project_stage[alias] = f"$_id.{clean_col}" if len(group_cols) > 1 else "$_id"

        pipeline.append({"$group": group_stage})
        pipeline.append({"$project": project_stage})
    elif select_raw != "*":
        proj = {"_id": 0}
        for item in select_items:
            alias_m = re.match(r"^([A-Za-z0-9_.`\"]+)\s+AS\s+([A-Za-z0-9_]+)$", item, re.I)
            if alias_m:
                src = alias_m.group(1).strip('"`')
                proj[alias_m.group(2)] = f"${src}"
            else:
                proj[item.strip('"`')] = 1
        pipeline.append({"$project": proj})
    else:
        pipeline.append({"$project": {"_id": 0}})

    if order_raw:
        sort_doc: Dict[str, int] = {}
        for part in order_raw.split(","):
            segs = part.strip().split()
            if segs:
                col = segs[0].strip('"`')
                direction = -1 if len(segs) > 1 and segs[1].upper() == "DESC" else 1
                sort_doc[col] = direction
        if sort_doc:
            pipeline.append({"$sort": sort_doc})

    if offset_raw and offset_raw.isdigit():
        pipeline.append({"$skip": int(offset_raw)})

    limit_num = int(limit_raw) if (limit_raw and limit_raw.isdigit()) else 500
    pipeline.append({"$limit": min(limit_num, 2000)})

    return collection, pipeline


def execute_sql_on_connection(
    connection: Dict[str, Any],
    sql: str,
    *,
    limit: int = 1000,
    timeout_seconds: float = DEFAULT_QUERY_TIMEOUT,
    read_only: bool = True,
) -> Dict[str, Any]:
    """
    Executes validated SQL (or translated MongoDB aggregation pipeline) against
    the target database connection with timeout guards and row limits.
    """
    db_type = str(connection.get("type") or "sqlite").lower()
    capped_limit = max(1, min(int(limit), 5000))
    t0 = time.perf_counter()

    if db_type == "sqlite":
        db_path = connection.get("path") or get_default_sample_db()
        if str(db_path).lower() in {"sample", "sample_ecommerce", "default"}:
            db_path = get_default_sample_db()
        if not os.path.exists(db_path):
            raise FileNotFoundError(f"SQLite database not found: {db_path}")

        uri_mode = "ro" if read_only else "rwc"
        conn = sqlite3.connect(f"file:{db_path}?mode={uri_mode}", uri=True, timeout=timeout_seconds)
        deadline = time.monotonic() + timeout_seconds
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 5000)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            cur.execute(sql)
            rows_raw = cur.fetchmany(capped_limit) if cur.description else []
            columns = [d[0] for d in cur.description] if cur.description else []
            if not read_only and cur.description is None:
                conn.commit()
            rows = [dict(r) for r in rows_raw]
        finally:
            conn.close()

        return {
            "success": True,
            "dialect": "sqlite",
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "sql_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if db_type == "postgres":
        import psycopg2

        conn = psycopg2.connect(
            host=connection.get("host") or "127.0.0.1",
            port=int(connection.get("port") or 5432),
            user=connection.get("user") or "postgres",
            password=connection.get("password") or "",
            dbname=connection.get("database") or "postgres",
            connect_timeout=int(max(2, timeout_seconds)),
            options=f"-c statement_timeout={int(timeout_seconds * 1000)}",
        )
        try:
            conn.set_session(readonly=read_only)
            with conn.cursor() as cur:
                cur.execute(sql)
                rows_raw = cur.fetchmany(capped_limit) if cur.description else []
                columns = [d[0] for d in cur.description] if cur.description else []
                rows = [dict(zip(columns, r)) for r in rows_raw]
        finally:
            conn.close()

        return {
            "success": True,
            "dialect": "postgres",
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "sql_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if db_type == "mysql":
        import mysql.connector

        conn = mysql.connector.connect(
            host=connection.get("host") or "127.0.0.1",
            port=int(connection.get("port") or 3306),
            user=connection.get("user") or "root",
            password=connection.get("password") or "",
            database=connection.get("database") or "",
            connection_timeout=int(max(2, timeout_seconds)),
        )
        try:
            cur = conn.cursor(dictionary=True)
            cur.execute(sql)
            rows = cur.fetchmany(capped_limit) if cur.description else []
            columns = [d[0] for d in cur.description] if cur.description else []
        finally:
            conn.close()

        return {
            "success": True,
            "dialect": "mysql",
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "sql_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if db_type == "mongodb":
        from pymongo import MongoClient

        uri = connection.get("uri") or os.getenv("MONGODB_URI") or "mongodb://127.0.0.1:27017"
        db_name = connection.get("database") or "datalyze"
        collection_name, pipeline = translate_sql_to_mongo_pipeline(sql)
        client = MongoClient(uri, serverSelectionTimeoutMS=int(timeout_seconds * 1000))
        try:
            db = client[db_name]
            docs = list(db[collection_name].aggregate(pipeline, maxTimeMS=int(timeout_seconds * 1000)))
            clean_docs = []
            for doc in docs[:capped_limit]:
                clean_docs.append({k: (str(v) if k == "_id" else v) for k, v in doc.items()})
            columns = list(clean_docs[0].keys()) if clean_docs else []
        finally:
            client.close()

        return {
            "success": True,
            "dialect": "mongodb",
            "translated_pipeline": {"collection": collection_name, "pipeline": pipeline},
            "columns": columns,
            "rows": clean_docs,
            "row_count": len(clean_docs),
            "sql_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    raise ValueError(f"Unsupported database type: {db_type}")


def test_connection_profile(connection: Dict[str, Any]) -> Dict[str, Any]:
    db_type = str(connection.get("type") or "sqlite").lower()
    if db_type == "mongodb":
        from pymongo import MongoClient

        uri = connection.get("uri") or os.getenv("MONGODB_URI") or "mongodb://127.0.0.1:27017"
        db_name = connection.get("database") or "datalyze"
        client = MongoClient(uri, serverSelectionTimeoutMS=3000)
        try:
            cols = client[db_name].list_collection_names()
            return {"success": True, "dialect": "mongodb", "message": f"Connected to MongoDB `{db_name}` ({len(cols)} collections)"}
        finally:
            client.close()

    res = execute_sql_on_connection(connection, "SELECT 1 AS ok;", limit=1, timeout_seconds=3.0)
    return {"success": True, "dialect": db_type, "message": f"Connected to {db_type.upper()} successfully", "probe": res["rows"]}
