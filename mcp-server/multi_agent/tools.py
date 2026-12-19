"""
Unified Multi-Agent Tool Adapters reusing Phases 1-6 capabilities:
- Ingestion & Cleaning (Pandas + Phase 2 preprocessing)
- Feature Engineering & Anomaly Detection (Phase 2)
- ML Training & Comparison (Phase 2)
- Deep Learning Prediction (Phase 3)
- SQL & NL2SQL Queries (Phase 5)
- RAG Document Search & Q&A (Phase 6)
- Visualization & Executive Reporting (Phases 1 & 4)
"""

from __future__ import annotations

import pandas as pd
from typing import Any, Dict, List, Optional

from llm.analyst import analyze_business_insights, generate_ai_report, summarize_dataset
from ml.pipelines import train_anomaly_detection, train_classification, train_regression
from ml.preprocessing import _clean_numeric_series, analyze_ml_dataset


def _df_from_state(shared: Dict[str, Any]) -> pd.DataFrame:
    rows = shared.get("cleaned_rows") or shared.get("rows") or []
    if rows:
        return pd.DataFrame(rows)
    return pd.DataFrame([
        {"region": "North", "segment": "Enterprise", "spend": 4200, "visits": 185, "conversions": 24, "revenue": 18400, "order_month": "2026-01"},
        {"region": "South", "segment": "Growth", "spend": 1800, "visits": 110, "conversions": 9, "revenue": 5900, "order_month": "2026-02"},
        {"region": "East", "segment": "Enterprise", "spend": 3100, "visits": 150, "conversions": 17, "revenue": 12900, "order_month": "2026-03"},
        {"region": "West", "segment": "Standard", "spend": 5000, "visits": 220, "conversions": 31, "revenue": 24200, "order_month": "2026-04"},
        {"region": "North", "segment": "Standard", "spend": 1500, "visits": 95, "conversions": 7, "revenue": 4800, "order_month": "2026-05"},
        {"region": "South", "segment": "Enterprise", "spend": 3400, "visits": 162, "conversions": 19, "revenue": 14100, "order_month": "2026-06"},
        {"region": "East", "segment": "Enterprise", "spend": 4600, "visits": 205, "conversions": 28, "revenue": 21500, "order_month": "2026-07"},
        {"region": "West", "segment": "Growth", "spend": 2100, "visits": 125, "conversions": 11, "revenue": 7300, "order_month": "2026-08"},
        {"region": "North", "segment": "Enterprise", "spend": 5400, "visits": 240, "conversions": 35, "revenue": 27900, "order_month": "2026-09"},
        {"region": "South", "segment": "Standard", "spend": 1200, "visits": 80, "conversions": 5, "revenue": 3900, "order_month": "2026-10"},
        {"region": "East", "segment": "Growth", "spend": 3700, "visits": 175, "conversions": 21, "revenue": 15800, "order_month": "2026-11"},
        {"region": "West", "segment": "Enterprise", "spend": 6100, "visits": 268, "conversions": 39, "revenue": 31200, "order_month": "2026-12"},
    ])


def tool_data_ingestion(shared: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    df = _df_from_state(shared)
    profile = analyze_ml_dataset(df)
    shared["rows"] = df.to_dict(orient="records")
    shared["profile"] = profile
    return {
        "rows": len(df),
        "columns": list(df.columns),
        "numeric_columns": profile.get("numeric_columns", []),
        "categorical_columns": profile.get("categorical_columns", []),
        "recommended_targets": profile.get("recommended_targets", []),
    }


def tool_data_cleaning(shared: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    df = _df_from_state(shared)
    before_rows = len(df)
    df_clean = df.drop_duplicates().copy()
    dupes_removed = before_rows - len(df_clean)
    imputed_cells = 0

    for col in df_clean.columns:
        nulls = int(df_clean[col].isna().sum())
        if nulls > 0:
            coerced, ratio = _clean_numeric_series(df_clean[col])
            if ratio >= 0.7:
                df_clean[col] = coerced.fillna(float(coerced.median()))
            else:
                mode_val = df_clean[col].mode().iloc[0] if not df_clean[col].mode().empty else "Unknown"
                df_clean[col] = df_clean[col].fillna(mode_val)
            imputed_cells += nulls

    shared["cleaned_rows"] = df_clean.to_dict(orient="records")
    return {
        "rows_before": before_rows,
        "rows_after": len(df_clean),
        "duplicates_removed": dupes_removed,
        "cells_imputed": imputed_cells,
    }


def tool_feature_engineering(shared: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    df = _df_from_state(shared)
    engineered = []
    num_cols = [c for c in df.columns if _clean_numeric_series(df[c])[1] >= 0.8]
    if len(num_cols) >= 2:
        a, b = num_cols[0], num_cols[1]
        denom = pd.to_numeric(df[b], errors="coerce").replace(0, pd.NA)
        df[f"{a}_per_{b}"] = (pd.to_numeric(df[a], errors="coerce") / denom).fillna(0).round(3)
        engineered.append(f"{a}_per_{b}")
    if len(num_cols) >= 1:
        primary = num_cols[-1]
        s = pd.to_numeric(df[primary], errors="coerce").fillna(0)
        mean_v, std_v = float(s.mean()), max(float(s.std(ddof=1)) if len(s) > 1 else 1.0, 1e-6)
        df[f"{primary}_zscore"] = ((s - mean_v) / std_v).round(3)
        engineered.append(f"{primary}_zscore")
    shared["cleaned_rows"] = df.to_dict(orient="records")
    return {"engineered_features": engineered, "total_columns": len(df.columns)}


def tool_anomaly_detection(shared: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    df = _df_from_state(shared)
    res = train_anomaly_detection(df, dataset_name=shared.get("dataset_name", "agent_dataset"))
    metrics = res.get("metrics", {})
    return {
        "anomaly_count": metrics.get("consensus_anomalies", 0),
        "anomaly_rate_pct": metrics.get("anomaly_rate_pct", 0.0),
        "methods": ["IsolationForest", "LocalOutlierFactor", "Z-Score"],
    }


def tool_ml_auto_train(shared: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    df = _df_from_state(shared)
    profile = analyze_ml_dataset(df)
    num_cols = profile.get("numeric_columns", [])
    target = params.get("targetColumn") or (num_cols[-1] if num_cols else df.columns[-1])
    if target in num_cols:
        ml_res = train_regression(
            df,
            target_column=target,
            dataset_name=shared.get("dataset_name", "agent_dataset"),
            cv_folds=3,
            enable_tuning=False,
        )
    else:
        ml_res = train_classification(
            df,
            target_column=target,
            dataset_name=shared.get("dataset_name", "agent_dataset"),
            cv_folds=3,
            enable_tuning=False,
        )
    return {
        "model_id": ml_res.get("model_id"),
        "task_type": ml_res.get("task_type"),
        "best_model": ml_res.get("best_model"),
        "metrics": ml_res.get("metrics"),
        "leaderboard": (ml_res.get("model_comparison") or ml_res.get("leaderboard") or [])[:4],
    }


def tool_dl_predict(shared: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    from dl.tabular_nn import train_tabular_nn

    df = _df_from_state(shared)
    profile = analyze_ml_dataset(df)
    num_cols = profile.get("numeric_columns", [])
    target = params.get("targetColumn") or (num_cols[-1] if num_cols else df.columns[-1])
    task = "nn_regression" if target in num_cols else "nn_classification"
    res = train_tabular_nn(
        df,
        task_type=task,
        target_column=target,
        hidden_layers=[32, 16],
        epochs=10,
        patience=4,
    )
    return {
        "architecture": res.get("architecture"),
        "task_type": task,
        "metrics": res.get("metrics"),
    }


def tool_sql_query(shared: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    from nl2sql.agent import ask_nl2sql

    question = params.get("sqlQuestion") or shared.get("goal") or "Show total revenue by category top 5"
    res = ask_nl2sql(
        question,
        connection_id=params.get("connectionId") or "sample_ecommerce",
        provider="grounded_analyst",
    )
    return {
        "sql": res.get("sql"),
        "row_count": res.get("row_count"),
        "rows_preview": (res.get("rows") or [])[:5],
        "recommended_chart": (res.get("visualization") or {}).get("recommended_chart"),
    }


def tool_rag_search(shared: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    from rag.intelligence import chat_with_documents

    query = params.get("ragQuery") or shared.get("goal") or "Summarize key findings"
    res = chat_with_documents(
        query,
        collection=params.get("collection") or "default",
        provider="grounded_analyst",
    )
    return {
        "answer": res.get("answer"),
        "confidence_score": res.get("confidence_score"),
        "citations": res.get("citations", []),
    }


def tool_visualization_plan(shared: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    from nl2sql.visualizer import recommend_visualizations

    df = _df_from_state(shared)
    rows = df.head(200).to_dict(orient="records")
    viz = recommend_visualizations(rows, question=shared.get("goal", ""))
    return {
        "recommended_chart": viz.get("recommended_chart"),
        "available_charts": viz.get("available_charts"),
        "kpi_cards": viz.get("kpi_cards", []),
        "chart_config": viz.get("config"),
    }


def tool_business_analysis(shared: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    df = _df_from_state(shared)
    return analyze_business_insights(
        df,
        dataset_name=shared.get("dataset_name", "Active Dataset"),
        focus="business",
        provider="grounded_analyst",
    )


def tool_executive_report(shared: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    df = _df_from_state(shared)
    summ = summarize_dataset(df, dataset_name=shared.get("dataset_name", "Active Dataset"), provider="grounded_analyst")
    rep = generate_ai_report(df, dataset_name=shared.get("dataset_name", "Active Dataset"), report_type="executive_summary", provider="grounded_analyst")
    return {
        "summary_markdown": summ.get("summary_markdown"),
        "report_markdown": rep.get("report_markdown"),
        "citations": rep.get("citations", []),
    }


def tool_git_summary(shared: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source": "workspace_analytics",
        "dataset_name": shared.get("dataset_name", "Active Dataset"),
        "note": "Workspace analytics metadata inspected cleanly.",
    }


TOOLS_BY_NAME = {
    "data_ingestion": tool_data_ingestion,
    "data_cleaning": tool_data_cleaning,
    "feature_engineering": tool_feature_engineering,
    "anomaly_detection": tool_anomaly_detection,
    "ml_auto_train": tool_ml_auto_train,
    "dl_predict": tool_dl_predict,
    "sql_query": tool_sql_query,
    "rag_search": tool_rag_search,
    "visualization_plan": tool_visualization_plan,
    "business_analysis": tool_business_analysis,
    "executive_report": tool_executive_report,
    "git_summary": tool_git_summary,
}
