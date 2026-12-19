"""
Automated ML report builder and Markdown serializer.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List


def build_ml_report(
    *,
    model_id: str,
    task_type: str,
    dataset_name: str,
    target_column: str | None,
    best_model_name: str,
    preprocessing_summary: Dict[str, Any],
    feature_selection_summary: Dict[str, Any],
    leaderboard: List[Dict[str, Any]],
    best_metrics: Dict[str, Any],
    cv_summary: Dict[str, Any],
    tuning_summary: Dict[str, Any],
    feature_importance: List[Dict[str, Any]],
    diagnostics: Dict[str, Any],
) -> Dict[str, Any]:
    """Constructs a structured Automated ML Report with executive takeaways and recommendations."""
    rows_used = preprocessing_summary.get("rows_after_cleaning", 0)
    rows_dropped = preprocessing_summary.get("rows_dropped_missing_target", 0)
    missing_cells = preprocessing_summary.get("total_missing_before_imputation", 0)
    eng_features = preprocessing_summary.get("engineered_features", [])

    recommendations: List[str] = []
    if rows_dropped > 0:
        recommendations.append(
            f"Removed {rows_dropped} row(s) missing target '{target_column}' prior to splitting; verify upstream ingestion completeness."
        )
    if missing_cells > 0:
        recommendations.append(
            f"Imputed {missing_cells} missing feature cell(s) inside the pipeline (median for numeric, most frequent for categorical) with zero train/test leakage."
        )

    overfit_gap = diagnostics.get("overfitting_gap")
    if isinstance(overfit_gap, (int, float)) and overfit_gap > 0.15:
        recommendations.append(
            f"Train-vs-test score gap is {overfit_gap:.3f}; consider stronger regularization, fewer features, or collecting additional training samples."
        )

    if feature_importance:
        top_feat = feature_importance[0]
        recommendations.append(
            f"Primary predictive driver is '{top_feat['feature']}' (importance {top_feat['importance']:.4f}); prioritize monitoring data drift on this feature."
        )

    if tuning_summary.get("tuned"):
        recommendations.append(
            f"Hyperparameter tuning completed across {tuning_summary.get('n_candidates', 0)} candidate configuration(s), selecting {best_model_name}."
        )

    if not recommendations:
        recommendations.append(
            "Model pipeline achieved stable validation performance and is ready for inference via the Prediction API."
        )

    if task_type == "regression":
        headline = (
            f"Trained {len(leaderboard)} regression models on {rows_used} records to predict '{target_column}'. "
            f"Best model: {best_model_name} (Test R2={best_metrics.get('r2')}, RMSE={best_metrics.get('rmse')})."
        )
    elif task_type == "classification":
        headline = (
            f"Trained {len(leaderboard)} classification models on {rows_used} records to classify '{target_column}'. "
            f"Best model: {best_model_name} (Test Accuracy={best_metrics.get('accuracy')}, F1={best_metrics.get('f1_weighted')})."
        )
    elif task_type == "clustering":
        headline = (
            f"Segmented {rows_used} records into {best_metrics.get('n_clusters')} clusters using {best_model_name} "
            f"(Silhouette Score={best_metrics.get('silhouette_score')})."
        )
    elif task_type == "forecasting":
        headline = (
            f"Evaluated {len(leaderboard)} chronological forecasting models on {rows_used} observations for '{target_column}'. "
            f"Best forecaster: {best_model_name} (Holdout RMSE={best_metrics.get('rmse')}, MAE={best_metrics.get('mae')})."
        )
    elif task_type == "anomaly_detection":
        headline = (
            f"Evaluated {rows_used} records with {best_model_name}; flagged {best_metrics.get('anomaly_count')} "
            f"anomalies ({best_metrics.get('anomaly_rate_pct')}%)."
        )
    else:
        headline = (
            f"Built {best_model_name} recommendation index across {rows_used} records."
        )

    report = {
        "model_id": model_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "task_type": task_type,
        "target_column": target_column,
        "best_model": best_model_name,
        "executive_summary": headline,
        "preprocessing_audit": {
            "rows_used": rows_used,
            "rows_dropped_missing_target": rows_dropped,
            "missing_cells_imputed": missing_cells,
            "engineered_features_count": len(eng_features),
            "engineered_features": eng_features[:20],
            "selected_features_count": len(feature_selection_summary.get("selected_features", [])),
        },
        "best_metrics": best_metrics,
        "cross_validation": cv_summary,
        "hyperparameter_tuning": tuning_summary,
        "leaderboard": leaderboard,
        "top_features": feature_importance[:15],
        "diagnostics": diagnostics,
        "recommendations": recommendations,
    }
    report["markdown"] = render_ml_report_markdown(report)
    return report


def render_ml_report_markdown(report: Dict[str, Any]) -> str:
    """Renders an Automated ML Report dictionary into clean Markdown."""
    lines = [
        f"# DataLyze Automated ML Report — {report.get('task_type', '').replace('_', ' ').title()}",
        "",
        f"- **Model ID:** `{report.get('model_id')}`",
        f"- **Dataset:** {report.get('dataset_name')}",
        f"- **Best Model:** {report.get('best_model')}",
        f"- **Generated At:** {report.get('generated_at')}",
        "",
        "## Executive Summary",
        report.get("executive_summary", ""),
        "",
        "## Dataset Preprocessing & Feature Engineering",
    ]
    prep = report.get("preprocessing_audit", {})
    lines.extend([
        f"- Rows Used: **{prep.get('rows_used', 0)}**",
        f"- Rows Dropped (Missing Target): **{prep.get('rows_dropped_missing_target', 0)}**",
        f"- Missing Feature Cells Imputed: **{prep.get('missing_cells_imputed', 0)}**",
        f"- Engineered Features Created: **{prep.get('engineered_features_count', 0)}**",
        "",
        "## Evaluation Metrics",
    ])
    for k, v in (report.get("best_metrics") or {}).items():
        lines.append(f"- **{k}:** `{v}`")

    cv = report.get("cross_validation") or {}
    if cv.get("enabled"):
        lines.extend([
            "",
            "## Cross-Validation",
            f"- Strategy: `{cv.get('strategy')}` ({cv.get('folds')} folds)",
            f"- Metric ({cv.get('metric')}): `{cv.get('mean_score')}` ± `{cv.get('std_score')}`",
        ])

    leaderboard = report.get("leaderboard") or []
    if leaderboard:
        lines.extend(["", "## Model Comparison Leaderboard"])
        for idx, item in enumerate(leaderboard, 1):
            lines.append(f"{idx}. **{item.get('model')}** — `{item}`")

    top_feats = report.get("top_features") or []
    if top_feats:
        lines.extend(["", "## Top Feature Drivers"])
        for f in top_feats[:10]:
            lines.append(f"- `{f.get('feature')}`: `{f.get('importance')}`")

    lines.extend(["", "## Recommendations"])
    for rec in report.get("recommendations") or []:
        lines.append(f"- {rec}")

    return "\n".join(lines)
