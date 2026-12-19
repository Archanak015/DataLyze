"""
Phase 4 AI Data Analyst Engine:
- AI Dataset Analysis & Summarization
- AI Business Insights (Trends, Risks, Opportunities, Recommendations, KPIs)
- Chart Explanation across all chart types
- PDF-ready AI Report Generation
- Grounded Conversational AI Copilot with Memory & Citations
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from agents.copilot_engine import query_copilot
from ml.preprocessing import _clean_numeric_series, analyze_ml_dataset

from .memory import (
    load_conversation,
    save_conversation_turn,
    trim_history_to_token_budget,
)
from .prompts import render_prompt
from .providers import invoke_llm_with_observability
from .security import inspect_and_sanitize_input


def _compute_grounded_context(df: pd.DataFrame, dataset_name: str) -> Tuple[Dict[str, Any], str, List[str]]:
    profile = analyze_ml_dataset(df)
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    total_cells = max(n_rows * n_cols, 1)
    missing_total = int(df.isna().sum().sum())
    completeness_pct = round((1.0 - (missing_total / total_cells)) * 100.0, 2)
    duplicates = int(df.duplicated().sum())

    col_descriptions: List[Dict[str, Any]] = []
    numeric_stats: Dict[str, Dict[str, Any]] = {}
    numeric_series_map: Dict[str, pd.Series] = {}

    for col in df.columns:
        s = df[col]
        nulls = int(s.isna().sum())
        uniq = int(s.nunique(dropna=True))
        coerced, num_ratio = _clean_numeric_series(s)
        if num_ratio >= 0.75 and col in profile["numeric_columns"]:
            clean_s = coerced.dropna()
            numeric_series_map[str(col)] = coerced
            if not clean_s.empty:
                q1, q3 = float(clean_s.quantile(0.25)), float(clean_s.quantile(0.75))
                iqr = q3 - q1
                outliers = int(((clean_s < q1 - 1.5 * iqr) | (clean_s > q3 + 1.5 * iqr)).sum())
                st = {
                    "mean": round(float(clean_s.mean()), 2),
                    "median": round(float(clean_s.median()), 2),
                    "std": round(float(clean_s.std(ddof=1)) if len(clean_s) > 1 else 0.0, 2),
                    "min": round(float(clean_s.min()), 2),
                    "max": round(float(clean_s.max()), 2),
                    "sum": round(float(clean_s.sum()), 2),
                    "outliers_iqr": outliers,
                }
                numeric_stats[str(col)] = st
                col_descriptions.append({
                    "column": str(col),
                    "role": "numeric",
                    "missing": nulls,
                    "unique": uniq,
                    "summary": f"mean={st['mean']}, range=[{st['min']}, {st['max']}], outliers={outliers}",
                })
        else:
            top_vals = s.dropna().astype(str).value_counts().head(3).to_dict()
            col_descriptions.append({
                "column": str(col),
                "role": "date" if str(col) in profile["date_columns"] else ("id" if str(col) in profile["id_columns"] else "categorical"),
                "missing": nulls,
                "unique": uniq,
                "summary": f"top values: {', '.join(f'{k} ({v})' for k, v in top_vals.items())}" if top_vals else "empty",
            })

    correlations: List[Dict[str, Any]] = []
    if len(numeric_series_map) >= 2:
        num_df = pd.DataFrame(numeric_series_map)
        corr_mat = num_df.corr()
        cols = list(corr_mat.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                r = corr_mat.iloc[i, j]
                if not math.isnan(r):
                    correlations.append({
                        "col_a": cols[i],
                        "col_b": cols[j],
                        "pearson_r": round(float(r), 4),
                    })
        correlations.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)

    # Identify segment breakdowns if categorical & numeric columns exist
    segment_highlights: List[Dict[str, Any]] = []
    cat_cols = profile.get("categorical_columns", [])
    num_cols = profile.get("numeric_columns", [])
    if cat_cols and num_cols:
        cat_c = cat_cols[0]
        num_c = num_cols[0]
        temp = pd.DataFrame({cat_c: df[cat_c].astype(str), num_c: numeric_series_map.get(num_c, pd.to_numeric(df[num_c], errors="coerce"))})
        grp = temp.dropna().groupby(cat_c)[num_c].agg(["count", "mean", "sum"]).sort_values("sum", ascending=False)
        for seg, row in grp.head(5).iterrows():
            segment_highlights.append({
                "dimension": cat_c,
                "segment": str(seg),
                "metric": num_c,
                "count": int(row["count"]),
                "mean": round(float(row["mean"]), 2),
                "total": round(float(row["sum"]), 2),
            })

    grounded = {
        "dataset_name": dataset_name,
        "rows": n_rows,
        "columns": n_cols,
        "completeness_pct": completeness_pct,
        "missing_cells": missing_total,
        "duplicate_rows": duplicates,
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "date_columns": profile.get("date_columns", []),
        "column_descriptions": col_descriptions,
        "numeric_stats": numeric_stats,
        "top_correlations": correlations[:6],
        "segment_highlights": segment_highlights,
    }

    citations = [
        f"Dataset '{dataset_name}' ({n_rows} rows, {n_cols} columns)",
        f"Completeness: {completeness_pct}% ({missing_total} missing cells, {duplicates} duplicates)",
    ]
    if correlations:
        top_c = correlations[0]
        citations.append(f"Top Correlation: {top_c['col_a']} vs {top_c['col_b']} (r = {top_c['pearson_r']})")
    if segment_highlights:
        top_s = segment_highlights[0]
        citations.append(f"Leading Segment: {top_s['dimension']}='{top_s['segment']}' ({top_s['metric']} total={top_s['total']})")

    context_str = json.dumps(grounded, indent=2)
    return grounded, context_str, citations


def summarize_dataset(
    df: pd.DataFrame,
    *,
    dataset_name: str = "Active Dataset",
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    grounded, context_str, citations = _compute_grounded_context(df, dataset_name)
    rendered = render_prompt("dataset_summarization", dataset_name=dataset_name, context=context_str)

    def _fallback() -> str:
        lines = [
            f"### Dataset Overview: {dataset_name}",
            f"- **Scale:** `{grounded['rows']:,}` records across `{grounded['columns']}` columns "
            f"({len(grounded['numeric_columns'])} numeric, {len(grounded['categorical_columns'])} categorical, {len(grounded['date_columns'])} date).",
            f"- **Data Quality:** `{grounded['completeness_pct']}%` cell completeness (`{grounded['missing_cells']}` missing cells, `{grounded['duplicate_rows']}` duplicate rows).",
            "",
            "### Column Descriptions",
        ]
        for cd in grounded["column_descriptions"]:
            lines.append(f"- **`{cd['column']}`** (*{cd['role']}*, {cd['unique']} unique, {cd['missing']} missing): {cd['summary']}")

        if grounded["top_correlations"]:
            lines.extend(["", "### Key Correlations"])
            for c in grounded["top_correlations"][:4]:
                lines.append(f"- **`{c['col_a']}` ↔ `{c['col_b']}`**: Pearson `r = {c['pearson_r']}`")

        return "\n".join(lines)

    llm_res = invoke_llm_with_observability(
        [{"role": "system", "content": rendered["system"]}, {"role": "user", "content": rendered["user"]}],
        action="summarize_dataset",
        provider=provider,
        model=model,
        fallback_fn=_fallback,
    )

    return {
        "success": True,
        "dataset_name": dataset_name,
        "summary_markdown": llm_res["text"],
        "grounded_profile": grounded,
        "citations": citations,
        "provider": llm_res["provider"],
        "model": llm_res["model"],
        "used_fallback": llm_res["used_fallback"],
        "telemetry": llm_res["telemetry"],
    }


def explain_chart(
    df: pd.DataFrame,
    *,
    chart_type: str = "bar",
    x_column: Optional[str] = None,
    y_column: Optional[str] = None,
    dataset_name: str = "Active Dataset",
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    grounded, _, base_citations = _compute_grounded_context(df, dataset_name)
    ctype = (chart_type or "bar").lower()
    x_col = x_column or (grounded["categorical_columns"][0] if grounded["categorical_columns"] else (df.columns[0] if len(df.columns) else None))
    y_col = y_column or (grounded["numeric_columns"][0] if grounded["numeric_columns"] else (df.columns[-1] if len(df.columns) else None))

    trend_summary = "Distribution and comparative values remain balanced across the active series."
    outlier_explanation = "No extreme statistical outliers detected on the plotted metric."
    corr_explanation = "Not applicable for single-variable or categorical encodings."
    suggested_actions = [
        f"Monitor segment variance across `{x_col}` to reallocate resources toward top-performing groups.",
        f"Set automated threshold alerts on `{y_col}` to detect sudden operational shifts.",
    ]
    chart_stats: Dict[str, Any] = {"chart_type": ctype, "x_column": x_col, "y_column": y_col}

    if y_col and y_col in df.columns:
        y_num, y_ratio = _clean_numeric_series(df[y_col])
        if y_ratio >= 0.6:
            y_clean = y_num.dropna()
            if not y_clean.empty:
                q1, q3 = float(y_clean.quantile(0.25)), float(y_clean.quantile(0.75))
                iqr = q3 - q1
                outliers = y_clean[(y_clean < q1 - 1.5 * iqr) | (y_clean > q3 + 1.5 * iqr)]
                chart_stats["y_mean"] = round(float(y_clean.mean()), 2)
                chart_stats["y_min"] = round(float(y_clean.min()), 2)
                chart_stats["y_max"] = round(float(y_clean.max()), 2)
                chart_stats["outlier_count"] = int(len(outliers))
                if len(outliers) > 0:
                    outlier_explanation = (
                        f"Detected **{len(outliers)} outlier(s)** in `{y_col}` outside IQR bounds "
                        f"`[{q1 - 1.5 * iqr:,.2f}, {q3 + 1.5 * iqr:,.2f}]` (peak value `{float(y_clean.max()):,.2f}`)."
                    )

                if x_col and x_col in df.columns:
                    x_num, x_ratio = _clean_numeric_series(df[x_col])
                    if x_ratio >= 0.7 and len(y_clean) >= 3:
                        paired = pd.DataFrame({"x": x_num, "y": y_num}).dropna()
                        if len(paired) >= 3 and paired["x"].std() > 0:
                            r = float(paired["x"].corr(paired["y"]))
                            slope = float(np.polyfit(paired["x"], paired["y"], 1)[0])
                            direction = "upward (positive)" if slope > 0 else "downward (negative)"
                            trend_summary = f"Plotting `{y_col}` against `{x_col}` exhibits a **{direction} trajectory** (slope `{slope:.4f}`)."
                            corr_explanation = f"Pearson correlation between `{x_col}` and `{y_col}` is `r = {r:.4f}`."
                            chart_stats["pearson_r"] = round(r, 4)
                    else:
                        grp = pd.DataFrame({"x": df[x_col].astype(str), "y": y_num}).dropna().groupby("x")["y"].agg(["mean", "sum", "count"]).sort_values("mean", ascending=False)
                        if not grp.empty:
                            top_cat = str(grp.index[0])
                            low_cat = str(grp.index[-1])
                            trend_summary = (
                                f"Across `{x_col}`, **`{top_cat}`** leads with mean `{y_col}` = `{grp.iloc[0]['mean']:,.2f}` "
                                f"versus **`{low_cat}`** at `{grp.iloc[-1]['mean']:,.2f}`."
                            )
                            chart_stats["top_category"] = top_cat
                            chart_stats["bottom_category"] = low_cat

    if ctype == "line" and y_col and y_col in df.columns:
        y_num, _ = _clean_numeric_series(df[y_col])
        vals = y_num.dropna().to_numpy()
        if len(vals) >= 4:
            first_half = float(np.mean(vals[: len(vals) // 2]))
            second_half = float(np.mean(vals[len(vals) // 2 :]))
            pct_chg = ((second_half - first_half) / max(abs(first_half), 1e-6)) * 100.0
            trend_summary = f"Series `{y_col}` shifted by **`{pct_chg:+.1f}%`** from the first half (`{first_half:,.2f}`) to the second half (`{second_half:,.2f}`)."

    rendered = render_prompt(
        "chart_explanation",
        chart_type=ctype,
        x_column=x_col or "N/A",
        y_column=y_col or "N/A",
        context=json.dumps({"chart_stats": chart_stats, "trend_summary": trend_summary, "outlier_explanation": outlier_explanation, "corr_explanation": corr_explanation}, indent=2),
    )

    def _fallback() -> str:
        return (
            f"### {ctype.title()} Chart Explanation (`{x_col}` vs `{y_col}`)\n"
            f"- **Trend Summary:** {trend_summary}\n"
            f"- **Outlier Analysis:** {outlier_explanation}\n"
            f"- **Relationship / Correlation:** {corr_explanation}\n"
            f"- **Recommended Actions:**\n  - " + "\n  - ".join(suggested_actions)
        )

    llm_res = invoke_llm_with_observability(
        [{"role": "system", "content": rendered["system"]}, {"role": "user", "content": rendered["user"]}],
        action="explain_chart",
        provider=provider,
        model=model,
        fallback_fn=_fallback,
    )

    return {
        "success": True,
        "chart_type": ctype,
        "x_column": x_col,
        "y_column": y_col,
        "explanation": llm_res["text"],
        "trend_summary": trend_summary,
        "outlier_explanation": outlier_explanation,
        "correlation_explanation": corr_explanation,
        "suggested_actions": suggested_actions,
        "citations": base_citations + [f"Chart Binding: {ctype}({x_col}, {y_col})"],
        "provider": llm_res["provider"],
        "model": llm_res["model"],
        "used_fallback": llm_res["used_fallback"],
        "telemetry": llm_res["telemetry"],
    }


def analyze_business_insights(
    df: pd.DataFrame,
    *,
    dataset_name: str = "Active Dataset",
    focus: str = "business",
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    grounded, context_str, citations = _compute_grounded_context(df, dataset_name)
    tpl_id = "trend_analysis" if focus == "trends" else ("recommendation_generation" if focus == "recommendations" else "business_analysis")
    rendered = render_prompt(tpl_id, dataset_name=dataset_name, context=context_str)

    risks = []
    opportunities = []
    if grounded["missing_cells"] > 0:
        risks.append(f"Data completeness risk: {grounded['missing_cells']} missing cells may bias downstream aggregates.")
    for col, st in list(grounded["numeric_stats"].items())[:2]:
        if st["outliers_iqr"] > 0:
            risks.append(f"Volatility in `{col}`: {st['outliers_iqr']} statistical outlier(s) detected up to `{st['max']:,.2f}`.")
    if not risks:
        risks.append("Low structural risk: 100% completeness with stable distribution ranges.")

    if grounded["segment_highlights"]:
        top_seg = grounded["segment_highlights"][0]
        opportunities.append(
            f"Scale high-performing segment `{top_seg['dimension']} = {top_seg['segment']}` "
            f"(contributing `{top_seg['total']:,.2f}` total `{top_seg['metric']}`)."
        )
    if grounded["top_correlations"]:
        c = grounded["top_correlations"][0]
        opportunities.append(
            f"Leverage predictive relationship between `{c['col_a']}` and `{c['col_b']}` (`r = {c['pearson_r']}`) for forecasting & targeting."
        )

    def _fallback() -> str:
        lines = [f"### AI Business & Trend Insights — {dataset_name}", ""]
        if grounded["numeric_stats"]:
            lines.append("#### KPI & Revenue/Metric Highlights")
            for col, st in list(grounded["numeric_stats"].items())[:4]:
                lines.append(f"- **`{col}`**: Total `{st['sum']:,.2f}` | Mean `{st['mean']:,.2f}` | Range `[{st['min']:,.2f}, {st['max']:,.2f}]`")
        if grounded["segment_highlights"]:
            lines.append("\n#### Segment & Behavior Breakdown")
            for seg in grounded["segment_highlights"][:4]:
                lines.append(f"- **`{seg['segment']}`** ({seg['dimension']}): {seg['count']} records, Mean `{seg['mean']:,.2f}`, Total `{seg['total']:,.2f}`")
        lines.append("\n#### Key Risks")
        lines.extend(f"- {r}" for r in risks)
        lines.append("\n#### Strategic Opportunities")
        lines.extend(f"- {o}" for o in opportunities)
        return "\n".join(lines)

    llm_res = invoke_llm_with_observability(
        [{"role": "system", "content": rendered["system"]}, {"role": "user", "content": rendered["user"]}],
        action=f"analyze_{focus}",
        provider=provider,
        model=model,
        fallback_fn=_fallback,
    )

    return {
        "success": True,
        "focus": focus,
        "analysis_markdown": llm_res["text"],
        "risks": risks,
        "opportunities": opportunities,
        "citations": citations,
        "provider": llm_res["provider"],
        "model": llm_res["model"],
        "used_fallback": llm_res["used_fallback"],
        "telemetry": llm_res["telemetry"],
    }


def generate_ai_report(
    df: pd.DataFrame,
    *,
    dataset_name: str = "Active Dataset",
    report_type: str = "executive_summary",
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    grounded, context_str, citations = _compute_grounded_context(df, dataset_name)
    rtype = (report_type or "executive_summary").lower()
    rendered = render_prompt("executive_reporting", dataset_name=dataset_name, report_type=rtype, context=context_str)

    def _fallback() -> str:
        title_map = {
            "executive_summary": "Executive Summary Report",
            "business_report": "Comprehensive Business Intelligence Report",
            "data_quality_report": "Data Quality & Integrity Audit Report",
            "kpi_report": "KPI Performance & Benchmark Report",
            "trend_report": "Trend & Correlation Dynamics Report",
        }
        title = title_map.get(rtype, "Executive Analytics Report")
        lines = [
            f"# {title} — {dataset_name}",
            "",
            "## 1. Executive Overview",
            f"Analyzed **{grounded['rows']:,} records** across **{grounded['columns']} attributes** "
            f"with **{grounded['completeness_pct']}% cell completeness** and **{grounded['duplicate_rows']} duplicate rows**.",
            "",
            "## 2. KPI & Statistical Table",
            "| Metric | Mean | Median | Min | Max | Total | IQR Outliers |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for col, st in grounded["numeric_stats"].items():
            lines.append(
                f"| `{col}` | {st['mean']:,.2f} | {st['median']:,.2f} | {st['min']:,.2f} | {st['max']:,.2f} | {st['sum']:,.2f} | {st['outliers_iqr']} |"
            )

        if grounded["segment_highlights"]:
            lines.extend(["", "## 3. Segment Performance"])
            for seg in grounded["segment_highlights"]:
                lines.append(f"- **{seg['dimension']} = {seg['segment']}**: `{seg['count']}` records, mean `{seg['mean']:,.2f}`, total `{seg['total']:,.2f}`")

        if grounded["top_correlations"]:
            lines.extend(["", "## 4. Correlation Drivers"])
            for c in grounded["top_correlations"][:5]:
                lines.append(f"- **`{c['col_a']}` & `{c['col_b']}`**: `r = {c['pearson_r']}`")

        lines.extend(["", "## 5. Citations"])
        lines.extend(f"- {cit}" for cit in citations)
        return "\n".join(lines)

    llm_res = invoke_llm_with_observability(
        [{"role": "system", "content": rendered["system"]}, {"role": "user", "content": rendered["user"]}],
        action=f"report_{rtype}",
        provider=provider,
        model=model,
        fallback_fn=_fallback,
    )

    return {
        "success": True,
        "report_type": rtype,
        "dataset_name": dataset_name,
        "report_markdown": llm_res["text"],
        "citations": citations,
        "provider": llm_res["provider"],
        "model": llm_res["model"],
        "used_fallback": llm_res["used_fallback"],
        "telemetry": llm_res["telemetry"],
    }


def _build_chat_messages_and_grounding(
    question: str,
    df: Optional[pd.DataFrame],
    dataset_name: str,
    session_id: str,
    chart_context: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, str]], str, List[str], Dict[str, Any]]:
    sanitized_q, sec_meta = inspect_and_sanitize_input(question)
    conv = load_conversation(session_id)
    history = trim_history_to_token_budget(conv.get("messages", []))

    citations: List[str] = []
    grounded_ans = ""
    context_str = "No dataset currently loaded."

    if df is not None and not df.empty:
        grounded, context_str, citations = _compute_grounded_context(df, dataset_name)
        q_low = sanitized_q.lower()
        if any(k in q_low for k in ["explain this chart", "explain chart", "current chart"]) and chart_context:
            chart_res = explain_chart(
                df,
                chart_type=chart_context.get("chartType", "bar"),
                x_column=chart_context.get("xColumn"),
                y_column=chart_context.get("yColumn"),
                dataset_name=dataset_name,
                provider="grounded_analyst",
            )
            grounded_ans = chart_res["explanation"]
            citations = chart_res["citations"]
        elif any(k in q_low for k in ["executive summary", "create executive"]):
            rep = generate_ai_report(df, dataset_name=dataset_name, report_type="executive_summary", provider="grounded_analyst")
            grounded_ans = rep["report_markdown"]
        elif any(k in q_low for k in ["summarize this dataset", "summarize dataset"]):
            summ = summarize_dataset(df, dataset_name=dataset_name, provider="grounded_analyst")
            grounded_ans = summ["summary_markdown"]
        elif any(k in q_low for k in ["unusual trends", "revenue decrease", "most valuable", "suggest improvements"]):
            biz = analyze_business_insights(df, dataset_name=dataset_name, focus="business", provider="grounded_analyst")
            grounded_ans = biz["analysis_markdown"]
        else:
            # Ground exact numbers & lookups using the Phase 1/RAG Copilot Engine
            summary_payload = {"previewRows": df.head(500).to_dict(orient="records")}
            grounded_ans = query_copilot(sanitized_q, dataset_summary=summary_payload, history=history)

    if sec_meta.get("injection_detected"):
        grounded_ans = (
            "> **Security Notice:** Potential prompt-injection instructions in your query were neutralized; "
            "answering strictly from verified dataset statistics.\n\n" + grounded_ans
        )

    rendered = render_prompt(
        "conversational_qa",
        dataset_name=dataset_name,
        context=f"{context_str}\n\nComputed Analytical Grounding:\n{grounded_ans}",
        question=sanitized_q,
    )
    messages: List[Dict[str, str]] = [{"role": "system", "content": rendered["system"]}]
    messages.extend(history)
    messages.append({"role": "user", "content": rendered["user"]})

    return messages, grounded_ans, citations, sec_meta


def conversational_chat(
    *,
    question: str,
    df: Optional[pd.DataFrame],
    dataset_name: str = "Active Dataset",
    session_id: str = "default",
    chart_context: Optional[Dict[str, Any]] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    sanitized_q, _ = inspect_and_sanitize_input(question)
    messages, grounded_ans, citations, sec_meta = _build_chat_messages_and_grounding(
        sanitized_q, df, dataset_name, session_id, chart_context
    )

    llm_res = invoke_llm_with_observability(
        messages,
        action="conversational_chat",
        provider=provider,
        model=model,
        fallback_fn=lambda: grounded_ans or "Please load a dataset to start grounded AI analysis.",
    )

    conv = save_conversation_turn(
        session_id,
        user_message=sanitized_q,
        assistant_message=llm_res["text"],
        dataset_name=dataset_name,
        provider=llm_res["provider"],
        model=llm_res["model"],
        citations=citations,
        tokens_used=llm_res["telemetry"]["total_tokens"],
    )

    return {
        "success": True,
        "session_id": conv["session_id"],
        "answer": llm_res["text"],
        "citations": citations,
        "security": sec_meta,
        "provider": llm_res["provider"],
        "model": llm_res["model"],
        "used_fallback": llm_res["used_fallback"],
        "telemetry": llm_res["telemetry"],
        "conversation": conv,
    }


def stream_conversational_chat(
    *,
    question: str,
    df: Optional[pd.DataFrame],
    dataset_name: str = "Active Dataset",
    session_id: str = "default",
    chart_context: Optional[Dict[str, Any]] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Iterator[Dict[str, Any]]:
    result = conversational_chat(
        question=question,
        df=df,
        dataset_name=dataset_name,
        session_id=session_id,
        chart_context=chart_context,
        provider=provider,
        model=model,
    )
    yield {
        "type": "meta",
        "session_id": result["session_id"],
        "provider": result["provider"],
        "model": result["model"],
        "citations": result["citations"],
        "security": result["security"],
    }

    text = result["answer"]
    # Stream word/clause chunks cleanly over SSE
    words = text.split(" ")
    chunk_size = 8
    for i in range(0, len(words), chunk_size):
        piece = " ".join(words[i : i + chunk_size])
        if i + chunk_size < len(words):
            piece += " "
        yield {"type": "delta", "text": piece}

    yield {
        "type": "done",
        "answer": text,
        "telemetry": result["telemetry"],
        "conversation": result["conversation"],
    }
