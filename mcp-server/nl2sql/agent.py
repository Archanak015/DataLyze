"""
LangChain-Integrated SQLDatabase, SQLDatabaseToolkit, Memory, Tool Calling,
and Multi-Step Self-Repairing SQL Agent for Phase 5 NL2SQL.
"""

from __future__ import annotations

import difflib
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import StructuredTool

from llm.providers import invoke_llm_with_observability
from .connections import execute_sql_on_connection, get_connection
from .explainer import explain_sql_query
from .observability import record_nl2sql_metric
from .optimizer import analyze_query_performance
from .schema_intel import inspect_database_schema, retrieve_relevant_tables
from .security import record_audit_event, validate_sql_query
from .storage import add_query_history, append_sql_memory, load_sql_memory
from .visualizer import recommend_visualizations


NL2SQL_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are DataLyze LangChain SQL Agent for dialect `{dialect}`.\n"
        "Use ONLY verified tables and columns from the schema below. Never invent columns.\n"
        "Rules:\n"
        "- Generate a single safe read-only SQL query unless write permissions were explicitly unlocked.\n"
        "- Use JOINs when combining customer/product/order entities based on detected relationships.\n"
        "- Use GROUP BY + HAVING for filtered aggregates, CTEs/subqueries for comparisons against averages, "
        "and window functions (RANK()/ROW_NUMBER()/SUM() OVER) for rankings or running totals.\n"
        "- Return ONLY the SQL query (no markdown prose).\n\n"
        "Schema Summary:\n{schema_summary}\n\n"
        "Conversation Context:\n{memory_context}",
    ),
    ("human", "Convert this request into {dialect} SQL: {question}"),
])


class DataLyzeSQLDatabase:
    """
    LangChain-compatible SQLDatabase abstraction supporting SQLite, PostgreSQL,
    MySQL, and MongoDB through a uniform schema & query interface.
    """

    def __init__(
        self,
        connection_id: Optional[str] = None,
        inline_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.connection = get_connection(connection_id, inline_config)
        self.connection_id = self.connection.get("id") or "sample_ecommerce"
        self.dialect = str(self.connection.get("type") or "sqlite").lower()
        self._schema_cache: Optional[Dict[str, Any]] = None

    def get_schema_info(self, refresh: bool = False) -> Dict[str, Any]:
        if self._schema_cache is None or refresh:
            self._schema_cache = inspect_database_schema(self.connection_id, self.connection)
        return self._schema_cache

    def get_usable_table_names(self) -> List[str]:
        return [t["name"] for t in self.get_schema_info().get("tables", [])]

    def get_table_info(self, table_names: Optional[List[str]] = None) -> str:
        info = self.get_schema_info()
        wanted = {t.lower() for t in table_names} if table_names else None
        blocks: List[str] = []
        for t in info.get("tables", []):
            if wanted and t["name"].lower() not in wanted:
                continue
            cols = ", ".join(f"{c['name']} {c['type']}" for c in t["columns"])
            blocks.append(f"CREATE TABLE {t['name']} ({cols});")
            if t.get("sample_rows"):
                blocks.append(f"/* Sample rows: {json.dumps(t['sample_rows'][:2], default=str)} */")
        return "\n".join(blocks)

    def run(
        self,
        command: str,
        *,
        limit: int = 1000,
        allow_write: bool = False,
        user_role: str = "viewer",
    ) -> Dict[str, Any]:
        sqlite_path = self.connection.get("path") if self.dialect == "sqlite" else None
        validation = validate_sql_query(
            command,
            dialect=self.dialect,
            allow_write=allow_write,
            user_role=user_role,
            sqlite_db_path=sqlite_path,
        )
        if not validation["valid"]:
            raise ValueError("; ".join(validation["errors"]))
        effective_read_only = not (allow_write and validation["write_permitted"])
        return execute_sql_on_connection(
            self.connection,
            validation["normalized_sql"],
            limit=limit,
            read_only=effective_read_only,
        )


class SQLDatabaseToolkit:
    """
    LangChain SQLDatabaseToolkit wrapping schema inspection, query validation,
    execution, and EXPLAIN plan analysis as LangChain StructuredTools.
    """

    def __init__(self, db: DataLyzeSQLDatabase) -> None:
        self.db = db

    def get_tools(self) -> List[StructuredTool]:
        def list_tables_fn() -> str:
            return ", ".join(self.db.get_usable_table_names())

        def schema_fn(table_names: str = "") -> str:
            names = [n.strip() for n in table_names.split(",") if n.strip()] if table_names else None
            return self.db.get_table_info(names)

        def check_query_fn(query: str) -> str:
            sqlite_path = self.db.connection.get("path") if self.db.dialect == "sqlite" else None
            res = validate_sql_query(query, dialect=self.db.dialect, sqlite_db_path=sqlite_path)
            return json.dumps(res)

        def run_query_fn(query: str) -> str:
            res = self.db.run(query, limit=200)
            return json.dumps({"columns": res["columns"], "row_count": res["row_count"], "rows": res["rows"][:25]}, default=str)

        def explain_plan_fn(query: str) -> str:
            plan = analyze_query_performance(query, connection_id=self.db.connection_id, inline_config=self.db.connection)
            return json.dumps(plan, default=str)

        return [
            StructuredTool.from_function(
                func=list_tables_fn,
                name="sql_db_list_tables",
                description="Lists all usable table names in the connected database.",
            ),
            StructuredTool.from_function(
                func=schema_fn,
                name="sql_db_schema",
                description="Returns DDL and sample rows for comma-separated table names.",
            ),
            StructuredTool.from_function(
                func=check_query_fn,
                name="sql_db_query_checker",
                description="Validates SQL syntax and safety rules before executing against the database.",
            ),
            StructuredTool.from_function(
                func=run_query_fn,
                name="sql_db_query",
                description="Safely executes a validated read-only SQL query and returns preview rows.",
            ),
            StructuredTool.from_function(
                func=explain_plan_fn,
                name="sql_db_explain",
                description="Runs EXPLAIN plan analysis and surfaces SQL optimization hints.",
            ),
        ]


def _extract_sql_from_text(text: str) -> str:
    raw = str(text or "").strip()
    fence = re.search(r"```(?:sql)?\s*([\s\S]*?)```", raw, re.I)
    if fence:
        raw = fence.group(1).strip()
    # Keep first statement cleanly
    semi = raw.find(";")
    if semi != -1:
        raw = raw[: semi + 1]
    return raw.strip()


def _find_join_chain(
    primary_table: str,
    secondary_table: str,
    relationships: List[Dict[str, Any]],
) -> Optional[Dict[str, str]]:
    for rel in relationships:
        if rel["from_table"] == primary_table and rel["to_table"] == secondary_table:
            return {
                "left": primary_table,
                "left_col": rel["from_column"],
                "right": secondary_table,
                "right_col": rel["to_column"],
            }
        if rel["to_table"] == primary_table and rel["from_table"] == secondary_table:
            return {
                "left": primary_table,
                "left_col": rel["to_column"],
                "right": secondary_table,
                "right_col": rel["from_column"],
            }
    return None


def _synthesize_grounded_sql(
    question: str,
    schema_info: Dict[str, Any],
    memory_history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[str, List[str]]:
    """
    Deterministic schema-aware NL2SQL synthesizer supporting:
    - Multi-table joins via discovered/inferred FKs
    - Aggregations (SUM/AVG/COUNT/MIN/MAX) + GROUP BY + HAVING
    - Window functions (ROW_NUMBER / RANK / running SUM OVER)
    - Nested subqueries / CTEs ("above average")
    - Date filtering, dynamic value filters, sorting, and LIMIT/OFFSET pagination
    """
    tables = schema_info.get("tables") or []
    if not tables:
        return "SELECT 1 AS empty_schema;", ["No tables detected"]

    q = str(question or "").strip()
    q_low = q.lower()
    notes: List[str] = []

    ranked = retrieve_relevant_tables(q, schema_info, top_k=3)
    table_map = {t["name"]: t for t in tables}

    # Pick base fact/primary table
    primary_name = ranked[0]["table"] if ranked else tables[0]["name"]
    # Heuristic preference: if multiple tables tie or question mentions orders/sales/revenue, prefer largest table
    if any(k in q_low for k in ("revenue", "profit", "sales", "order", "quantity")):
        for cand in tables:
            if "order" in cand["name"].lower() or "sale" in cand["name"].lower():
                primary_name = cand["name"]
                break

    primary = table_map[primary_name]
    primary_cols = {c["name"].lower(): c["name"] for c in primary["columns"]}

    # Check if secondary table join is needed (e.g., customer segment/loyalty joined with orders, or product price joined with orders)
    join_clause = ""
    joined_cols: Dict[str, str] = {c["name"].lower(): f"{primary_name}.{c['name']}" for c in primary["columns"]}
    relationships = schema_info.get("relationships") or []
    for t in tables:
        if t["name"] == primary_name:
            continue
        t_cols = [c["name"] for c in t["columns"]]
        needs_t = (t["name"].lower() in q_low or t["name"].lower().rstrip("s") in q_low) or any(
            c.lower().replace("_", " ") in q_low and c.lower() not in primary_cols for c in t_cols
        )
        if needs_t:
            link = _find_join_chain(primary_name, t["name"], relationships)
            if link:
                join_clause = (
                    f"\nINNER JOIN {link['right']} ON {link['left']}.{link['left_col']} = {link['right']}.{link['right_col']}"
                )
                for c in t_cols:
                    joined_cols.setdefault(c.lower(), f"{link['right']}.{c}")
                notes.append(f"Joined `{primary_name}` with `{link['right']}` on `{link['left_col']} = {link['right_col']}`")
                break

    def _ref(col_name: str) -> str:
        return joined_cols.get(col_name.lower(), col_name) if join_clause else col_name

    # Detect metric column
    numeric_candidates = [
        c["name"]
        for t in ([primary] + [tb for tb in tables if tb["name"] != primary_name and join_clause and tb["name"] in join_clause])
        for c in t["columns"]
        if any(tp in str(c["type"]).upper() for tp in ("INT", "REAL", "FLOAT", "NUM", "DEC", "DOUBLE"))
        and not c["name"].lower().endswith("id")
        and c["name"].lower() != "id"
    ]
    metric_col = None
    for cand in numeric_candidates:
        if cand.lower() in q_low or cand.lower().replace("_", " ") in q_low:
            metric_col = cand
            break
    if not metric_col:
        for pref in ("revenue", "profit", "amount", "total", "sales", "score", "marks", "unit_price", "quantity", "loyalty_points"):
            if pref in {c.lower() for c in numeric_candidates}:
                metric_col = next(c for c in numeric_candidates if c.lower() == pref)
                break
    if not metric_col and numeric_candidates:
        metric_col = numeric_candidates[0]

    # Detect aggregation function
    agg_fn = None
    if any(k in q_low for k in ("average", "avg", "mean")):
        agg_fn = "AVG"
    elif any(k in q_low for k in ("how many", "count", "number of")):
        agg_fn = "COUNT"
    elif any(k in q_low for k in ("maximum", "highest", "max")) and not any(k in q_low for k in ("by ", "per ", "top ")):
        agg_fn = "MAX"
    elif any(k in q_low for k in ("minimum", "lowest", "min")) and not any(k in q_low for k in ("by ", "per ", "bottom ")):
        agg_fn = "MIN"
    elif any(k in q_low for k in ("total", "sum")):
        agg_fn = "SUM"

    # Detect group-by dimension
    all_text_cols = [
        c["name"]
        for c in primary["columns"]
        if not any(tp in str(c["type"]).upper() for tp in ("INT", "REAL", "FLOAT", "NUM", "DEC", "DOUBLE"))
    ]
    if join_clause:
        for t in tables:
            if t["name"] in join_clause:
                all_text_cols.extend(
                    c["name"] for c in t["columns"]
                    if not any(tp in str(c["type"]).upper() for tp in ("INT", "REAL", "FLOAT", "NUM", "DEC", "DOUBLE"))
                )
    all_text_cols = list(dict.fromkeys(all_text_cols))

    group_col = None
    for col in all_text_cols:
        col_spaced = col.lower().replace("_", " ")
        if f"by {col_spaced}" in q_low or f"per {col_spaced}" in q_low or f"each {col_spaced}" in q_low or col_spaced in q_low or col.lower() in q_low:
            if col.lower() not in {"id"}:
                group_col = col
                break
    if not group_col and any(k in q_low for k in ("monthly", "trend", "over time")):
        for col in all_text_cols:
            if any(h in col.lower() for h in ("month", "date", "year", "period")):
                group_col = col
                break

    # Detect WHERE filters (equality, numeric comparisons, date filters)
    where_clauses: List[str] = []

    # Date filter patterns (e.g. `after 2025-02`, `in 2025-06`, `between 2025-01 and 2025-04`)
    date_col = next((c for c in all_text_cols if any(h in c.lower() for h in ("month", "date", "year"))), None)
    m_date_between = re.search(r"between\s+['\"]?(\d{4}-\d{2}(?:-\d{2})?)['\"]?\s+and\s+['\"]?(\d{4}-\d{2}(?:-\d{2})?)['\"]?", q_low)
    if date_col and m_date_between:
        where_clauses.append(f"{_ref(date_col)} BETWEEN '{m_date_between.group(1)}' AND '{m_date_between.group(2)}'")
    elif date_col:
        m_date_cmp = re.search(r"(after|since|before|in)\s+['\"]?(\d{4}-\d{2}(?:-\d{2})?)['\"]?", q_low)
        if m_date_cmp:
            op = ">=" if m_date_cmp.group(1) in {"after", "since"} else ("<" if m_date_cmp.group(1) == "before" else "=")
            where_clauses.append(f"{_ref(date_col)} {op} '{m_date_cmp.group(2)}'")

    # Explicit numeric comparison: e.g. `revenue > 1000` (check whether it's HAVING vs WHERE)
    having_clause = ""
    cmp_matches = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*(>=|<=|!=|=|>|<)\s*([0-9]+(?:\.[0-9]+)?)\b", q)
    for col_tok, op, num_val in cmp_matches:
        matched_col = next((c for c in numeric_candidates if c.lower() == col_tok.lower()), None)
        if matched_col:
            if (group_col or "having" in q_low) and agg_fn:
                having_clause = f"HAVING {agg_fn}({_ref(matched_col)}) {op} {num_val}"
            else:
                where_clauses.append(f"{_ref(matched_col)} {op} {num_val}")

    if not having_clause:
        m_having = re.search(r"having\s+(?:total\s+|sum\s+|avg\s+)?([a-zA-Z_]+)\s*(>=|<=|>|<|=)\s*([0-9]+(?:\.[0-9]+)?)", q_low)
        if m_having and metric_col:
            fn = agg_fn or "SUM"
            having_clause = f"HAVING {fn}({_ref(metric_col)}) {m_having.group(2)} {m_having.group(3)}"

    # Dynamic string equality from sample values when natural language names a city/category/segment
    for t in tables:
        for sample in t.get("sample_rows", []):
            for k, v in sample.items():
                if isinstance(v, str) and len(v) >= 3 and re.search(rf"\b{re.escape(v.lower())}\b", q_low):
                    if k.lower() in joined_cols or not join_clause:
                        clause = f"{_ref(k)} = '{v}'"
                        if clause not in where_clauses:
                            where_clauses.append(clause)
                            if group_col and group_col.lower() == k.lower():
                                group_col = None

    # Sort / Top N / Pagination
    limit_val = 100
    offset_val = None
    m_top = re.search(r"\b(?:top|first|limit)\s+(\d+)\b", q_low)
    if m_top:
        limit_val = min(max(1, int(m_top.group(1))), 1000)
    m_page = re.search(r"\boffset\s+(\d+)\b|\bskip\s+(\d+)\b", q_low)
    if m_page:
        offset_val = int(m_page.group(1) or m_page.group(2))

    # Special pattern 1: Window functions (`rank`, `running total`, `row_number`, `top n per`)
    if any(k in q_low for k in ("rank", "window", "running total", "cumulative", "row number")):
        notes.append("Using analytical window function (`OVER (...)`)")
        order_metric = _ref(metric_col or primary["columns"][-1]["name"])
        dim = _ref(group_col or all_text_cols[0] if all_text_cols else primary["columns"][0]["name"])
        if any(k in q_low for k in ("running total", "cumulative")) and date_col and metric_col:
            sql = (
                f"SELECT {_ref(date_col)}, {order_metric},\n"
                f"       SUM({order_metric}) OVER (ORDER BY {_ref(date_col)}, {primary['primary_keys'][0] if primary['primary_keys'] else order_metric}) AS running_total\n"
                f"FROM {primary_name}{join_clause}\n"
            )
        else:
            sql = (
                f"SELECT {dim}, {order_metric},\n"
                f"       RANK() OVER (ORDER BY {order_metric} DESC) AS rank_position\n"
                f"FROM {primary_name}{join_clause}\n"
            )
        if where_clauses:
            sql += "WHERE " + " AND ".join(where_clauses) + "\n"
        sql += f"LIMIT {limit_val}" + (f" OFFSET {offset_val}" if offset_val else "") + ";"
        return sql, notes

    # Special pattern 2: Nested subquery / CTE (`above average`, `greater than average`)
    if any(k in q_low for k in ("above average", "above the average", "greater than average")) and metric_col:
        notes.append("Generated nested scalar subquery comparing against overall average")
        m_ref = _ref(metric_col)
        sql = (
            f"WITH avg_baseline AS (\n"
            f"  SELECT AVG({metric_col}) AS avg_{metric_col} FROM {primary_name}\n"
            f")\n"
            f"SELECT {', '.join(c['name'] for c in primary['columns'][:6])}\n"
            f"FROM {primary_name}\n"
            f"WHERE {metric_col} > (SELECT avg_{metric_col} FROM avg_baseline)\n"
            f"ORDER BY {metric_col} DESC\n"
            f"LIMIT {limit_val};"
        )
        return sql, notes

    # Special pattern 3: Grouped aggregation query
    if group_col and metric_col:
        fn = agg_fn or "SUM"
        alias = f"{fn.lower()}_{metric_col}"
        g_ref = _ref(group_col)
        m_ref = _ref(metric_col)
        order_dir = "ASC" if any(k in q_low for k in ("lowest", "ascending", "asc", "bottom")) or group_col == date_col else "DESC"
        order_target = g_ref if group_col == date_col else alias
        lines = [
            f"SELECT {g_ref}, COUNT(*) AS record_count, ROUND({fn}({m_ref}), 2) AS {alias}",
            f"FROM {primary_name}{join_clause}",
        ]
        if where_clauses:
            lines.append("WHERE " + " AND ".join(where_clauses))
        lines.append(f"GROUP BY {g_ref}")
        if having_clause:
            lines.append(having_clause)
        lines.append(f"ORDER BY {order_target} {order_dir}")
        lines.append(f"LIMIT {limit_val}" + (f" OFFSET {offset_val}" if offset_val else "") + ";")
        return "\n".join(lines), notes

    # Special pattern 4: Scalar aggregate query (e.g. "total revenue")
    if agg_fn and metric_col:
        lines = [
            f"SELECT COUNT(*) AS total_records, ROUND({agg_fn}({_ref(metric_col)}), 2) AS {agg_fn.lower()}_{metric_col}",
            f"FROM {primary_name}{join_clause}",
        ]
        if where_clauses:
            lines.append("WHERE " + " AND ".join(where_clauses))
        return "\n".join(lines) + ";", notes

    # Default clean projection query with sorting & pagination
    proj_cols = [_ref(c["name"]) for c in primary["columns"][:7]]
    if join_clause:
        for t in tables:
            if t["name"] in join_clause:
                extra = [f"{t['name']}.{c['name']}" for c in t["columns"][:2] if c["name"].lower() not in {p.lower().split(".")[-1] for p in proj_cols}]
                proj_cols.extend(extra)
                break

    sort_clause = ""
    if metric_col:
        sort_dir = "ASC" if any(k in q_low for k in ("lowest", "smallest", "asc")) else "DESC"
        if any(k in q_low for k in ("sort", "order", "top", "highest", "lowest", "best")):
            sort_clause = f"ORDER BY {_ref(metric_col)} {sort_dir}"

    lines = [f"SELECT {', '.join(proj_cols)}", f"FROM {primary_name}{join_clause}"]
    if where_clauses:
        lines.append("WHERE " + " AND ".join(where_clauses))
    if sort_clause:
        lines.append(sort_clause)
    lines.append(f"LIMIT {limit_val}" + (f" OFFSET {offset_val}" if offset_val else "") + ";")
    return "\n".join(lines), notes


def _attempt_sql_repair(
    bad_sql: str,
    error_message: str,
    schema_info: Dict[str, Any],
) -> Optional[str]:
    """
    Repairs common column-name mismatches (e.g. `no such column: X`) using
    closest schema column matching when LLM-generated SQL references a near-miss column.
    """
    m = re.search(r"no such column:\s*([A-Za-z0-9_.]+)", error_message, re.I)
    if not m:
        return None
    bad_col = m.group(1).split(".")[-1]
    all_cols = [c["name"] for t in schema_info.get("tables", []) for c in t["columns"]]
    matches = difflib.get_close_matches(bad_col, all_cols, n=1, cutoff=0.55)
    if not matches:
        return None
    return re.sub(rf"\b{re.escape(bad_col)}\b", matches[0], bad_sql)


class SQLAgent:
    """
    Multi-step LangChain-powered SQL Agent performing:
    1. Schema discovery & semantic table retrieval
    2. Context-aware SQL generation via LangChain ChatPromptTemplate + Phase 4 provider
    3. Safety/syntax validation & self-repair retry loop
    4. Execution, optimization analysis, AI explanation & auto-visualization
    """

    def __init__(
        self,
        connection_id: Optional[str] = None,
        inline_config: Optional[Dict[str, Any]] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.db = DataLyzeSQLDatabase(connection_id, inline_config)
        self.toolkit = SQLDatabaseToolkit(self.db)
        self.tools = self.toolkit.get_tools()
        self.provider = provider
        self.model = model

    def generate_sql(
        self,
        question: str,
        *,
        session_id: str = "default",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        schema_info = self.db.get_schema_info()
        relevant = retrieve_relevant_tables(question, schema_info, top_k=4)
        memory_items = load_sql_memory(session_id)
        mem_text = (
            "\n".join(f"- Q: {m['question']} -> SQL: {m['sql']}" for m in memory_items[-3:])
            if memory_items
            else "None"
        )

        grounded_sql, planning_notes = _synthesize_grounded_sql(question, schema_info, memory_items)
        prompt_val = NL2SQL_PROMPT_TEMPLATE.format_messages(
            dialect=self.db.dialect,
            schema_summary=schema_info["summary_text"][:2600],
            memory_context=mem_text,
            question=question,
        )
        lc_messages = [
            {"role": "system" if m.type == "system" else "user", "content": str(m.content)}
            for m in prompt_val
        ]

        llm_res = invoke_llm_with_observability(
            lc_messages,
            action="nl2sql_generate",
            provider=self.provider,
            model=self.model,
            fallback_fn=lambda: grounded_sql,
        )
        candidate_sql = _extract_sql_from_text(llm_res["text"]) or grounded_sql

        # Verify generated SQL against live schema; fall back cleanly to grounded SQL if LLM drifted
        sqlite_path = self.db.connection.get("path") if self.db.dialect == "sqlite" else None
        check = validate_sql_query(candidate_sql, dialect=self.db.dialect, sqlite_db_path=sqlite_path)
        if not check["valid"]:
            repaired = _attempt_sql_repair(candidate_sql, "; ".join(check["errors"]), schema_info)
            if repaired:
                repaired_check = validate_sql_query(repaired, dialect=self.db.dialect, sqlite_db_path=sqlite_path)
                if repaired_check["valid"]:
                    candidate_sql = repaired
                    planning_notes.append("Auto-repaired SQL identifier against live schema")
                else:
                    candidate_sql = grounded_sql
                    planning_notes.append("Reverted to schema-verified SQL template")
            else:
                candidate_sql = grounded_sql
                planning_notes.append("Reverted to schema-verified SQL template")

        return {
            "success": True,
            "sql": candidate_sql,
            "dialect": self.db.dialect,
            "connection_id": self.db.connection_id,
            "relevant_tables": relevant,
            "planning_notes": planning_notes,
            "langchain_tools": [t.name for t in self.tools],
            "provider": llm_res["provider"],
            "model": llm_res["model"],
            "tokens_used": int(llm_res["telemetry"].get("total_tokens", 0)),
            "ai_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def run_question(
        self,
        question: str,
        *,
        session_id: str = "default",
        limit: int = 500,
        allow_write: bool = False,
        user_role: str = "viewer",
        preferred_chart: Optional[str] = None,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()
        gen = self.generate_sql(question, session_id=session_id)
        sql = gen["sql"]
        schema_info = self.db.get_schema_info()

        retries_used = 0
        exec_res: Optional[Dict[str, Any]] = None
        last_error: Optional[str] = None

        for attempt in range(3):
            try:
                exec_res = self.db.run(sql, limit=limit, allow_write=allow_write, user_role=user_role)
                break
            except Exception as exc:
                last_error = str(exc)
                repaired = _attempt_sql_repair(sql, last_error, schema_info)
                if repaired and repaired != sql and attempt < 2:
                    sql = repaired
                    retries_used += 1
                    continue
                break

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        if exec_res is None:
            record_audit_event(
                action="ask_nl2sql",
                connection_id=self.db.connection_id,
                dialect=self.db.dialect,
                sql=sql,
                question=question,
                user_role=user_role,
                allowed=False,
                status="error",
                error=last_error,
            )
            record_nl2sql_metric(
                action="ask",
                dialect=self.db.dialect,
                connection_id=self.db.connection_id,
                status="error",
                ai_latency_ms=gen["ai_latency_ms"],
                total_latency_ms=total_ms,
                tokens_used=gen["tokens_used"],
                error=last_error or "Query failed",
            )
            raise ValueError(last_error or "Failed to execute generated SQL.")

        optimization = analyze_query_performance(
            sql,
            connection_id=self.db.connection_id,
            inline_config=self.db.connection,
        )
        explanation = explain_sql_query(
            sql,
            question=question,
            schema_summary=schema_info["summary_text"],
            result_columns=exec_res["columns"],
            provider=self.provider,
            model=self.model,
        )
        visualization = recommend_visualizations(
            exec_res["rows"],
            question=question,
            preferred_chart=preferred_chart,
        )

        add_query_history(
            question=question,
            sql=sql,
            connection_id=self.db.connection_id,
            dialect=self.db.dialect,
            row_count=exec_res["row_count"],
            status="success",
            chart_type=visualization["recommended_chart"],
            sql_latency_ms=exec_res["sql_latency_ms"],
        )
        append_sql_memory(session_id, question, sql, explanation["plain_english"])
        record_audit_event(
            action="ask_nl2sql",
            connection_id=self.db.connection_id,
            dialect=self.db.dialect,
            sql=sql,
            question=question,
            user_role=user_role,
            allowed=True,
            status="success",
            row_count=exec_res["row_count"],
        )
        record_nl2sql_metric(
            action="ask",
            dialect=self.db.dialect,
            connection_id=self.db.connection_id,
            status="success",
            ai_latency_ms=gen["ai_latency_ms"],
            sql_latency_ms=exec_res["sql_latency_ms"],
            total_latency_ms=total_ms,
            tokens_used=gen["tokens_used"] + int(explanation["telemetry"].get("total_tokens", 0)),
            row_count=exec_res["row_count"],
            chart_type=visualization["recommended_chart"],
        )

        return {
            "success": True,
            "question": question,
            "sql": sql,
            "dialect": self.db.dialect,
            "connection_id": self.db.connection_id,
            "retries_used": retries_used,
            "planning": {
                "relevant_tables": gen["relevant_tables"],
                "notes": gen["planning_notes"],
                "langchain_tools": gen["langchain_tools"],
            },
            "columns": exec_res["columns"],
            "rows": exec_res["rows"],
            "row_count": exec_res["row_count"],
            "translated_pipeline": exec_res.get("translated_pipeline"),
            "explanation": explanation,
            "optimization": optimization,
            "visualization": visualization,
            "telemetry": {
                "provider": gen["provider"],
                "model": gen["model"],
                "ai_latency_ms": gen["ai_latency_ms"],
                "sql_latency_ms": exec_res["sql_latency_ms"],
                "total_latency_ms": total_ms,
                "tokens_used": gen["tokens_used"] + int(explanation["telemetry"].get("total_tokens", 0)),
            },
        }


def ask_nl2sql(
    question: str,
    *,
    connection_id: Optional[str] = None,
    inline_config: Optional[Dict[str, Any]] = None,
    session_id: str = "default",
    limit: int = 500,
    allow_write: bool = False,
    user_role: str = "viewer",
    preferred_chart: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    agent = SQLAgent(
        connection_id=connection_id,
        inline_config=inline_config,
        provider=provider,
        model=model,
    )
    return agent.run_question(
        question,
        session_id=session_id,
        limit=limit,
        allow_write=allow_write,
        user_role=user_role,
        preferred_chart=preferred_chart,
    )
