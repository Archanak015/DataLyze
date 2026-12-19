"""
AI SQL Explanation Engine:
Analyzes SQL AST clauses and integrates Phase 4 LLM provider abstraction
to produce Plain-English explanations, Business interpretations, Column descriptions,
Join explanations, and Aggregation/Windowing breakdowns.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from llm.providers import invoke_llm_with_observability


def extract_sql_structure(sql: str) -> Dict[str, Any]:
    cleaned = " ".join(str(sql or "").strip().split())
    ctes = re.findall(r"\bWITH\s+([A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(", cleaned, re.I)
    tables = re.findall(r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_.]*)", cleaned, re.I)
    joins = re.findall(r"\b((?:LEFT|RIGHT|INNER|FULL|CROSS)?\s*JOIN\s+[A-Za-z_][A-Za-z0-9_.]*(?:\s+(?:AS\s+)?[A-Za-z_][A-Za-z0-9_]*)?\s+ON\s+[^;]+?)(?=(?:\bWHERE\b|\bGROUP\s+BY\b|\bHAVING\b|\bORDER\s+BY\b|\bLIMIT\b|\bJOIN\b|$))", cleaned, re.I)
    where_m = re.search(r"\bWHERE\b\s+(.+?)(?=(?:\bGROUP\s+BY\b|\bHAVING\b|\bORDER\s+BY\b|\bLIMIT\b|$))", cleaned, re.I)
    group_m = re.search(r"\bGROUP\s+BY\b\s+(.+?)(?=(?:\bHAVING\b|\bORDER\s+BY\b|\bLIMIT\b|$))", cleaned, re.I)
    having_m = re.search(r"\bHAVING\b\s+(.+?)(?=(?:\bORDER\s+BY\b|\bLIMIT\b|$))", cleaned, re.I)
    order_m = re.search(r"\bORDER\s+BY\b\s+(.+?)(?=(?:\bLIMIT\b|$))", cleaned, re.I)
    limit_m = re.search(r"\bLIMIT\s+(\d+)(?:\s+OFFSET\s+(\d+))?", cleaned, re.I)
    aggs = re.findall(r"\b(SUM|AVG|COUNT|MIN|MAX|ROUND)\s*\([^)]+\)", cleaned, re.I)
    windows = re.findall(r"\b([A-Za-z_]+\s*\([^)]*\)\s+OVER\s*\([^)]*\))", cleaned, re.I)
    has_subquery = bool(re.search(r"\(\s*SELECT\b", cleaned, re.I))

    return {
        "ctes": ctes,
        "tables": list(dict.fromkeys(tables)),
        "joins": [j.strip() for j in joins],
        "where": where_m.group(1).strip() if where_m else None,
        "group_by": group_m.group(1).strip() if group_m else None,
        "having": having_m.group(1).strip() if having_m else None,
        "order_by": order_m.group(1).strip() if order_m else None,
        "limit": int(limit_m.group(1)) if limit_m else None,
        "offset": int(limit_m.group(2)) if (limit_m and limit_m.group(2)) else None,
        "aggregations": aggs,
        "window_functions": windows,
        "has_nested_subquery": has_subquery,
    }


def explain_sql_query(
    sql: str,
    *,
    question: str = "",
    schema_summary: str = "",
    result_columns: Optional[List[str]] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    struct = extract_sql_structure(sql)
    tables = struct["tables"] or ["target table"]
    cols = result_columns or []

    # Deterministic structured breakdown
    join_exp = (
        "Joins tables via: " + "; ".join(struct["joins"])
        if struct["joins"]
        else f"Single-source scan over `{', '.join(tables)}` (no explicit table joins)."
    )
    agg_parts = []
    if struct["group_by"]:
        agg_parts.append(f"Groups rows by `{struct['group_by']}`")
    if struct["aggregations"]:
        agg_parts.append(f"computes aggregate function(s) `{', '.join(set(a.upper() for a in struct['aggregations']))}`")
    if struct["having"]:
        agg_parts.append(f"retains groups satisfying `HAVING {struct['having']}`")
    if struct["window_functions"]:
        agg_parts.append(f"evaluates analytical window function(s) `{struct['window_functions'][0]}`")
    agg_exp = "; ".join(agg_parts) if agg_parts else "Row-level projection without aggregation or windowing."

    clause_summary = [f"Reads from `{', '.join(tables)}`"]
    if struct["where"]:
        clause_summary.append(f"filters records where `{struct['where']}`")
    if struct["group_by"]:
        clause_summary.append(f"aggregates by `{struct['group_by']}`")
    if struct["order_by"]:
        clause_summary.append(f"sorts by `{struct['order_by']}`")
    if struct["limit"] is not None:
        pag = f"caps output to {struct['limit']} rows"
        if struct["offset"]:
            pag += f" (offset {struct['offset']})"
        clause_summary.append(pag)
    plain_fallback = ". ".join(clause_summary) + "."

    biz_fallback = (
        f"Directly answers `{question}` by transforming records from `{', '.join(tables)}` into decision-ready metrics."
        if question
        else f"Extracts structured operational metrics from `{', '.join(tables)}` for reporting and comparative analysis."
    )

    col_descriptions = [
        {"column": c, "description": f"Output field `{c}` returned by the SQL projection."}
        for c in cols
    ]

    def _fallback_md() -> str:
        return (
            f"### Plain-English SQL Explanation\n{plain_fallback}\n\n"
            f"### Business Interpretation\n{biz_fallback}\n\n"
            f"### Join Strategy\n{join_exp}\n\n"
            f"### Grouping & Windowing\n{agg_exp}"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a Principal SQL Analyst. Explain the SQL query clearly using sections: "
                "Plain-English Explanation, Business Interpretation, Join Strategy, and Grouping & Aggregations."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question or 'N/A'}\nSQL:\n```sql\n{sql}\n```\n"
                f"Structure:\n{json.dumps(struct, indent=2)}\n"
                f"Schema:\n{schema_summary[:1800]}"
            ),
        },
    ]

    llm_res = invoke_llm_with_observability(
        messages,
        action="nl2sql_explain",
        provider=provider,
        model=model,
        fallback_fn=_fallback_md,
    )

    return {
        "success": True,
        "plain_english": plain_fallback,
        "business_interpretation": biz_fallback,
        "column_descriptions": col_descriptions,
        "join_explanation": join_exp,
        "aggregation_explanation": agg_exp,
        "explanation_markdown": llm_res["text"],
        "clauses": struct,
        "provider": llm_res["provider"],
        "model": llm_res["model"],
        "telemetry": llm_res["telemetry"],
    }
