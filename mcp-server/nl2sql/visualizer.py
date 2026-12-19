"""
Automatic Visualization Engine for NL2SQL Results:
Supports Bar, Line, Pie, Scatter, Histogram, Heatmap, Box Plot, KPI Cards, and Data Table.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

SUPPORTED_CHART_TYPES = [
    "bar",
    "line",
    "pie",
    "scatter",
    "histogram",
    "box",
    "heatmap",
    "kpi",
    "table",
]

TEMPORAL_COL_HINTS = ("date", "month", "year", "time", "day", "week", "quarter", "period")


def _compute_histogram(series: pd.Series, bins: int = 8) -> List[Dict[str, Any]]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return []
    counts, edges = np.histogram(clean.to_numpy(dtype=float), bins=min(max(3, bins), max(3, int(clean.nunique()))))
    out = []
    for idx, c in enumerate(counts):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        out.append({"bin": f"{lo:,.1f}-{hi:,.1f}", "count": int(c), "min": round(lo, 2), "max": round(hi, 2)})
    return out


def _compute_box_stats(df: pd.DataFrame, numeric_col: str, category_col: Optional[str] = None) -> List[Dict[str, Any]]:
    groups = [(category_col or "All", df)]
    if category_col and category_col in df.columns:
        groups = [(str(k), grp) for k, grp in df.groupby(category_col, sort=False)]
        groups = groups[:10]

    stats: List[Dict[str, Any]] = []
    for label, grp in groups:
        vals = pd.to_numeric(grp[numeric_col], errors="coerce").dropna()
        if vals.empty:
            continue
        q1 = float(vals.quantile(0.25))
        med = float(vals.median())
        q3 = float(vals.quantile(0.75))
        iqr = q3 - q1
        stats.append({
            "group": str(label),
            "min": round(float(vals.min()), 2),
            "q1": round(q1, 2),
            "median": round(med, 2),
            "q3": round(q3, 2),
            "max": round(float(vals.max()), 2),
            "iqr": round(iqr, 2),
            "mean": round(float(vals.mean()), 2),
        })
    return stats


def _compute_heatmap(df: pd.DataFrame, x_col: str, y_col: str, val_col: str) -> Dict[str, Any]:
    sub = df[[x_col, y_col, val_col]].copy()
    sub[val_col] = pd.to_numeric(sub[val_col], errors="coerce")
    sub = sub.dropna()
    if sub.empty:
        return {"x_labels": [], "y_labels": [], "cells": [], "min": 0, "max": 0}
    piv = sub.pivot_table(index=y_col, columns=x_col, values=val_col, aggfunc="sum", fill_value=0.0)
    x_labels = [str(c) for c in piv.columns[:10]]
    y_labels = [str(r) for r in piv.index[:10]]
    cells = []
    vals = []
    for yi, y_lbl in enumerate(y_labels):
        for xi, x_lbl in enumerate(x_labels):
            v = round(float(piv.iloc[yi, xi]), 2)
            vals.append(v)
            cells.append({"x": x_lbl, "y": y_lbl, "value": v})
    return {
        "x_labels": x_labels,
        "y_labels": y_labels,
        "cells": cells,
        "min": min(vals) if vals else 0,
        "max": max(vals) if vals else 0,
    }


def recommend_visualizations(
    rows: List[Dict[str, Any]],
    *,
    question: str = "",
    preferred_chart: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Inspects query results & NL question intent and recommends ranked chart configs
    plus precomputed series for KPI cards, histogram bins, box quartiles, and heatmap grids.
    """
    if not rows:
        return {
            "recommended_chart": "table",
            "available_charts": ["table"],
            "reason": "Query executed cleanly but returned 0 rows.",
            "config": {"x_column": None, "y_column": None},
            "kpi_cards": [],
            "histogram_bins": [],
            "box_stats": [],
            "heatmap": {"x_labels": [], "y_labels": [], "cells": []},
            "alternatives": [],
        }

    df = pd.DataFrame(rows)
    n_rows = len(df)
    columns = list(df.columns)

    numeric_cols: List[str] = []
    temporal_cols: List[str] = []
    categorical_cols: List[str] = []

    for col in columns:
        col_low = str(col).lower()
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.notna().sum() >= max(1, int(0.8 * n_rows)) and not col_low.endswith("_id"):
            numeric_cols.append(col)
        elif any(h in col_low for h in TEMPORAL_COL_HINTS) or re.match(r"^\d{4}[-/]\d{2}", str(df[col].dropna().iloc[0]) if not df[col].dropna().empty else ""):
            temporal_cols.append(col)
        else:
            categorical_cols.append(col)

    # Fallback if IDs were the only numeric columns
    if not numeric_cols:
        for col in columns:
            if pd.to_numeric(df[col], errors="coerce").notna().all():
                numeric_cols.append(col)

    q_low = str(question or "").lower()
    kpi_cards = []
    for nc in numeric_cols[:4]:
        nums = pd.to_numeric(df[nc], errors="coerce").dropna()
        if not nums.empty:
            kpi_cards.append({
                "label": str(nc),
                "total": round(float(nums.sum()), 2),
                "average": round(float(nums.mean()), 2),
                "max": round(float(nums.max()), 2),
                "min": round(float(nums.min()), 2),
                "value": round(float(nums.iloc[0] if n_rows == 1 else nums.sum()), 2),
            })

    x_col = (temporal_cols[0] if temporal_cols else (categorical_cols[0] if categorical_cols else (numeric_cols[0] if numeric_cols else columns[0])))
    y_col = numeric_cols[0] if numeric_cols else (columns[1] if len(columns) > 1 else columns[0])

    # Intent + shape classification
    recommended = "table"
    reason = "Tabular view preserves exact multi-column query values."
    alternatives: List[Dict[str, Any]] = []

    if n_rows == 1 and len(numeric_cols) >= 1:
        recommended = "kpi"
        reason = "Single-row aggregate summary maps directly to KPI metric cards."
        alternatives.append({"chart_type": "table", "label": "Data Table", "x_column": x_col, "y_column": y_col})
    elif "heatmap" in q_low or "matrix" in q_low or (len(categorical_cols) >= 2 and len(numeric_cols) >= 1 and n_rows >= 4):
        if "heatmap" in q_low or "matrix" in q_low:
            recommended = "heatmap"
            reason = f"Two categorical dimensions (`{categorical_cols[0]}` x `{categorical_cols[1]}`) plus metric `{y_col}` form a heatmap matrix."
        elif temporal_cols and numeric_cols:
            recommended = "line"
            reason = f"Temporal axis `{temporal_cols[0]}` plotted against `{y_col}` highlights trend progression."
        else:
            recommended = "bar"
            reason = f"Comparing `{y_col}` across `{x_col}` categories."
    elif any(k in q_low for k in ("trend", "over time", "monthly", "daily", "yearly", "growth", "timeline")) or (temporal_cols and numeric_cols and n_rows >= 3):
        recommended = "line"
        x_col = temporal_cols[0] if temporal_cols else x_col
        reason = f"Time-ordered progression on `{x_col}` makes a Line Chart ideal."
    elif "histogram" in q_low or "distribution" in q_low:
        recommended = "histogram"
        reason = f"Distribution analysis requested for numeric metric `{y_col}`."
    elif "box" in q_low or "quartile" in q_low or "spread" in q_low or "outlier" in q_low:
        recommended = "box"
        reason = f"Quartile and outlier spread summary for `{y_col}`."
    elif ("scatter" in q_low or "correlation" in q_low or "versus" in q_low or "vs" in q_low) and len(numeric_cols) >= 2:
        recommended = "scatter"
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        reason = f"Two continuous metrics (`{x_col}` vs `{y_col}`) highlight correlation in a Scatter Plot."
    elif any(k in q_low for k in ("share", "proportion", "percentage", "breakdown", "pie")) and categorical_cols and numeric_cols and df[categorical_cols[0]].nunique() <= 8:
        recommended = "pie"
        reason = f"Low-cardinality composition across `{categorical_cols[0]}` fits a Pie Chart."
    elif categorical_cols and numeric_cols:
        recommended = "bar"
        reason = f"Grouped comparison of `{y_col}` by `{categorical_cols[0]}` fits a Bar Chart."
    elif len(numeric_cols) >= 2:
        recommended = "scatter"
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        reason = f"Multi-metric numeric output suits Scatter Plot (`{x_col}` vs `{y_col}`)."
    elif len(numeric_cols) == 1:
        recommended = "histogram"
        reason = f"Single numeric series `{numeric_cols[0]}` binned into a Histogram."

    if preferred_chart and preferred_chart in SUPPORTED_CHART_TYPES:
        recommended = preferred_chart
        reason = f"Selected visualization `{preferred_chart}`."

    histogram_bins = _compute_histogram(df[y_col]) if y_col in numeric_cols else []
    box_stats = _compute_box_stats(df, y_col, categorical_cols[0] if categorical_cols else None) if y_col in numeric_cols else []
    heatmap_data = (
        _compute_heatmap(df, categorical_cols[0], categorical_cols[1], y_col)
        if len(categorical_cols) >= 2 and y_col in numeric_cols
        else (
            _compute_heatmap(df, temporal_cols[0], categorical_cols[0], y_col)
            if temporal_cols and categorical_cols and y_col in numeric_cols
            else {"x_labels": [], "y_labels": [], "cells": [], "min": 0, "max": 0}
        )
    )

    available = ["table"]
    if kpi_cards:
        available.insert(0, "kpi")
    if numeric_cols:
        for ct in ("bar", "line", "histogram", "box"):
            if ct not in available:
                available.append(ct)
    if categorical_cols and numeric_cols and df[categorical_cols[0]].nunique() <= 12:
        available.append("pie")
    if len(numeric_cols) >= 2:
        available.append("scatter")
    if heatmap_data.get("cells"):
        available.append("heatmap")

    for ct in available:
        if ct != recommended:
            alternatives.append({
                "chart_type": ct,
                "label": ct.upper() if ct == "kpi" else f"{ct.title()} Chart",
                "x_column": x_col,
                "y_column": y_col,
            })

    return {
        "recommended_chart": recommended,
        "available_charts": list(dict.fromkeys(available)),
        "reason": reason,
        "config": {
            "x_column": x_col,
            "y_column": y_col,
            "secondary_dimension": categorical_cols[1] if len(categorical_cols) >= 2 else None,
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "temporal_columns": temporal_cols,
        },
        "kpi_cards": kpi_cards,
        "histogram_bins": histogram_bins,
        "box_stats": box_stats,
        "heatmap": heatmap_data,
        "alternatives": alternatives[:8],
    }
