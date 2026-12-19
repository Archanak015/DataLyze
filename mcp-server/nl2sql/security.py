"""
SQL Security, Syntax Validation, Write-Permission Enforcement,
SQL Injection Prevention, and Audit Logging for Phase 5 NL2SQL.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_AUDIT_FILE = Path(__file__).resolve().parent.parent / "data" / "nl2sql_audit.json"

DESTRUCTIVE_KEYWORDS = {
    "DROP",
    "TRUNCATE",
    "ALTER",
    "CREATE",
    "REPLACE",
    "ATTACH",
    "DETACH",
    "GRANT",
    "REVOKE",
    "EXEC",
    "EXECUTE",
    "CALL",
    "VACUUM",
    "REINDEX",
}

WRITE_KEYWORDS = {"INSERT", "UPDATE", "DELETE", "MERGE", "UPSERT"}

READ_START_KEYWORDS = {"SELECT", "WITH", "EXPLAIN", "SHOW", "DESCRIBE", "DESC"}

INJECTION_PATTERNS = [
    (re.compile(r";\s*(?:DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|EXEC)\b", re.I), "Stacked destructive SQL statement detected"),
    (re.compile(r"\bOR\s+1\s*=\s*1\b", re.I), "Tautology SQL injection pattern (`OR 1=1`) detected"),
    (re.compile(r"\bOR\s+'[^']*'\s*=\s*'[^']*'", re.I), "String tautology injection pattern detected"),
    (re.compile(r"\b(?:SLEEP|BENCHMARK|PG_SLEEP|WAITFOR\s+DELAY)\s*\(", re.I), "Time-based blind SQL injection function detected"),
    (re.compile(r"\bINTO\s+(?:OUTFILE|DUMPFILE)\b", re.I), "Filesystem exfiltration clause (`INTO OUTFILE`) blocked"),
    (re.compile(r"\bLOAD_EXTENSION\s*\(", re.I), "Arbitrary native extension loading blocked"),
]


def get_audit_path() -> Path:
    env_p = os.getenv("DATALYZE_NL2SQL_AUDIT_PATH")
    p = Path(env_p) if env_p else DEFAULT_AUDIT_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _strip_comments_and_strings(sql: str) -> str:
    """Removes string literals and SQL comments so keyword scanning ignores literal text values."""
    without_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    without_line = re.sub(r"--[^\n]*", " ", without_block)
    without_single = re.sub(r"'(?:''|[^'])*'", "''", without_line)
    without_double = re.sub(r'"(?:""|[^"])*"', '""', without_single)
    return without_double


def _split_statements(sql: str) -> List[str]:
    """Splits SQL into non-empty statements outside string literals and comments."""
    statements: List[str] = []
    current: List[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'" and not in_double:
            if in_single and i + 1 < n and sql[i + 1] == "'":
                current.append("''")
                i += 2
                continue
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ";" and not in_single and not in_double:
            stmt = "".join(current).strip()
            if stmt:
                statements.append(stmt)
            current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    tail = "".join(current).strip()
    if tail:
        statements.append(tail)
    return statements


def _check_balanced_delimiters(sql: str) -> Optional[str]:
    """Ensures parentheses and single quotes are balanced cleanly outside quotes."""
    depth = 0
    in_single = False
    in_double = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'" and not in_double:
            if in_single and i + 1 < n and sql[i + 1] == "'":
                i += 2
                continue
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return "Unbalanced closing parenthesis `)` in SQL."
        i += 1
    if in_single:
        return "Unterminated single-quoted string literal."
    if in_double:
        return "Unterminated double-quoted identifier."
    if depth != 0:
        return "Unclosed opening parenthesis `(` in SQL."
    return None


def validate_sql_query(
    sql: str,
    *,
    dialect: str = "sqlite",
    allow_write: Optional[bool] = None,
    user_role: str = "viewer",
    sqlite_db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Performs syntax validation, SQL injection scanning, multi-statement prevention,
    and configurable read-only / RBAC write policy enforcement.
    """
    raw = str(sql or "").strip()
    if not raw:
        return {
            "valid": False,
            "safe": False,
            "operation": "unknown",
            "errors": ["SQL query cannot be empty."],
            "warnings": [],
            "normalized_sql": "",
        }

    # Global env override or explicit flag (defaults to strict read-only)
    env_write = os.getenv("NL2SQL_ALLOW_WRITE", "false").strip().lower() == "true"
    write_requested = env_write if allow_write is None else bool(allow_write)
    role_norm = str(user_role or "viewer").strip().lower()
    write_permitted = write_requested and role_norm in {"admin", "editor", "analyst_write"}

    errors: List[str] = []
    warnings: List[str] = []

    delim_err = _check_balanced_delimiters(raw)
    if delim_err:
        errors.append(delim_err)

    for pattern, message in INJECTION_PATTERNS:
        if pattern.search(raw):
            errors.append(message)

    statements = _split_statements(raw)
    if len(statements) > 1:
        errors.append("Multiple SQL statements are blocked for safety; execute one statement at a time.")

    stripped = _strip_comments_and_strings(statements[0] if statements else raw).strip()
    tokens = re.findall(r"[A-Z_][A-Z0-9_]*", stripped.upper())
    first_kw = tokens[0] if tokens else ""

    if not first_kw:
        errors.append("No recognizable SQL keyword found.")

    # Inspect write pragma assignments (e.g. PRAGMA writable_schema = ON)
    if first_kw == "PRAGMA" and "=" in stripped:
        errors.append("Modifying database PRAGMA state is blocked.")

    blocked_ddl = [kw for kw in tokens if kw in DESTRUCTIVE_KEYWORDS]
    if blocked_ddl:
        errors.append(f"Destructive/DDL operation `{blocked_ddl[0]}` is strictly blocked.")

    write_ops = [kw for kw in tokens if kw in WRITE_KEYWORDS]
    is_write = bool(write_ops) or first_kw in WRITE_KEYWORDS

    if is_write and not write_permitted:
        if write_requested:
            errors.append(
                f"Write query (`{write_ops[0] if write_ops else first_kw}`) denied for role `{role_norm}`; admin/editor role required."
            )
        else:
            errors.append(
                f"Read-only mode active: `{write_ops[0] if write_ops else first_kw}` mutations are blocked unless write permissions are enabled."
            )

    if not errors and first_kw not in READ_START_KEYWORDS and first_kw != "PRAGMA" and not is_write:
        errors.append(f"Unsupported leading SQL command `{first_kw}`.")

    # Optional SQLite EXPLAIN syntax verification when local db path is provided
    if not errors and dialect == "sqlite" and sqlite_db_path and os.path.exists(sqlite_db_path):
        try:
            conn = sqlite3.connect(f"file:{sqlite_db_path}?mode=ro", uri=True, timeout=2.0)
            cur = conn.cursor()
            cur.execute(f"EXPLAIN QUERY PLAN {statements[0]}")
            conn.close()
        except sqlite3.Error as exc:
            errors.append(f"SQL syntax/schema error: {exc}")

    # Helpful static quality warnings
    if re.search(r"\bSELECT\s+\*\b", stripped, re.I) and "COUNT(*)" not in stripped.upper():
        warnings.append("Using `SELECT *` fetches all columns; consider selecting explicit columns for optimal performance.")
    if first_kw == "SELECT" and "LIMIT" not in tokens and "GROUP" not in tokens:
        warnings.append("No `LIMIT` clause detected on non-aggregated query; results will be capped automatically.")

    normalized_sql = statements[0] if statements else raw
    operation = "write" if is_write else ("read" if first_kw in READ_START_KEYWORDS or first_kw == "PRAGMA" else "other")

    return {
        "valid": len(errors) == 0,
        "safe": len(errors) == 0,
        "operation": operation,
        "first_keyword": first_kw,
        "write_permitted": write_permitted,
        "errors": errors,
        "warnings": warnings,
        "normalized_sql": normalized_sql,
    }


def record_audit_event(
    *,
    action: str,
    connection_id: str,
    dialect: str,
    sql: str,
    question: Optional[str] = None,
    user_role: str = "viewer",
    allowed: bool = True,
    status: str = "success",
    row_count: int = 0,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Appends an immutable audit entry for every NL2SQL / SQL execution action."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "connection_id": connection_id,
        "dialect": dialect,
        "user_role": user_role,
        "allowed": bool(allowed),
        "status": status,
        "row_count": int(row_count),
        "question": (question or "")[:300] or None,
        "sql_preview": (sql or "")[:500],
        "error": str(error)[:400] if error else None,
    }
    path = get_audit_path()
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            items = []
    except Exception:
        items = []
    items.insert(0, entry)
    path.write_text(json.dumps(items[:300], indent=2), encoding="utf-8")
    return entry


def get_audit_logs(limit: int = 50) -> List[Dict[str, Any]]:
    path = get_audit_path()
    if not path.exists():
        return []
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        return items[:limit] if isinstance(items, list) else []
    except Exception:
        return []
