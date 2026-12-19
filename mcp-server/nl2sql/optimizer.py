"""
SQL Optimization & Execution Plan Analyzer:
- Runs EXPLAIN QUERY PLAN / EXPLAIN on target connections
- Detects anti-patterns & inefficient queries
- Produces efficiency score & actionable optimization suggestions
"""

from __future__ import annotations

import os
import re
import sqlite3
from typing import Any, Dict, List, Optional

from utils.sql_runner import get_default_sample_db
from .connections import get_connection, translate_sql_to_mongo_pipeline


def analyze_query_performance(
    sql: str,
    *,
    connection_id: Optional[str] = None,
    inline_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    raw_sql = str(sql or "").strip().rstrip(";")
    conn = get_connection(connection_id, inline_config)
    dialect = str(conn.get("type") or "sqlite").lower()

    plan_steps: List[Dict[str, Any]] = []
    warnings: List[str] = []
    suggestions: List[str] = []
    score = 100

    # Static anti-pattern checks
    upper_sql = raw_sql.upper()
    if re.search(r"\bSELECT\s+\*", upper_sql) and "COUNT(*)" not in upper_sql:
        score -= 12
        warnings.append("Query uses `SELECT *` instead of explicit column projection.")
        suggestions.append("Project only required columns to minimize network I/O and memory usage.")

    if "CROSS JOIN" in upper_sql or re.search(r"\bJOIN\b(?![^;]*\bON\b)", upper_sql):
        score -= 22
        warnings.append("Potential Cartesian / Cross Join detected without an explicit `ON` predicate.")
        suggestions.append("Add explicit `JOIN ... ON <left_key> = <right_key>` conditions.")

    if re.search(r"\bLIKE\s+'%[^']*'", upper_sql):
        score -= 12
        warnings.append("Leading wildcard `LIKE '%...'` prevents B-tree index usage.")
        suggestions.append("Use prefix matching (`LIKE 'term%'`) or full-text indexing where supported.")

    if "GROUP BY" not in upper_sql and not re.search(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", upper_sql) and "LIMIT" not in upper_sql:
        score -= 10
        warnings.append("Unbounded result query without `LIMIT` clause.")
        suggestions.append("Append `LIMIT` (and `OFFSET` for pagination) to keep latency predictable.")

    if re.search(r"\bWHERE\b[^;]*\b(?:LOWER|UPPER|SUBSTR|COALESCE)\s*\(", upper_sql):
        score -= 8
        warnings.append("Function wrapped around a filter column in `WHERE` (non-sargable predicate).")
        suggestions.append("Prefer direct range predicates or expression indexes for faster filtering.")

    # Dialect EXPLAIN plan
    if dialect == "sqlite":
        db_path = conn.get("path") or get_default_sample_db()
        if str(db_path).lower() in {"sample", "sample_ecommerce", "default"}:
            db_path = get_default_sample_db()
        if os.path.exists(db_path):
            sq_conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0)
            try:
                cur = sq_conn.cursor()
                cur.execute(f"EXPLAIN QUERY PLAN {raw_sql}")
                for row in cur.fetchall():
                    detail = str(row[3] if len(row) > 3 else row[-1])
                    plan_steps.append({
                        "id": row[0],
                        "parent": row[1] if len(row) > 1 else 0,
                        "detail": detail,
                    })
                    if detail.startswith("SCAN ") and "WHERE" in upper_sql and "USING INDEX" not in detail:
                        score -= 10
                        table_token = detail.split()[1] if len(detail.split()) > 1 else "table"
                        warnings.append(f"Full table scan (`{detail}`) detected despite `WHERE` filter.")
                        suggestions.append(
                            f"Consider indexing filtered/join columns on `{table_token}` (e.g., `CREATE INDEX idx_{table_token}_lookup ON {table_token}(...);`)."
                        )
            except sqlite3.Error as exc:
                plan_steps.append({"id": 0, "parent": 0, "detail": f"EXPLAIN unavailable: {exc}"})
            finally:
                sq_conn.close()
    elif dialect == "mongodb":
        col_name, pipeline = translate_sql_to_mongo_pipeline(raw_sql)
        plan_steps = [
            {"id": i, "parent": 0, "detail": f"[{col_name}] Stage {i + 1}: {list(stage.keys())[0]}"}
            for i, stage in enumerate(pipeline)
        ]
        if not any("$match" in st for st in pipeline):
            score -= 8
            suggestions.append("Add a `WHERE` filter (`$match`) before `$group` to leverage MongoDB collection indexes.")
    else:
        plan_steps.append({"id": 0, "parent": 0, "detail": f"Static optimization analysis completed for `{dialect}`."})

    if not suggestions:
        suggestions.append("Query structure is efficient: selective columns/aggregations and clean predicates.")

    return {
        "success": True,
        "dialect": dialect,
        "efficiency_score": max(10, min(100, int(score))),
        "execution_plan": plan_steps,
        "warnings": list(dict.fromkeys(warnings)),
        "suggestions": list(dict.fromkeys(suggestions)),
    }
