"""
Evaluation metrics and visualization curve builders (ROC, Precision-Recall,
Confusion Matrix, Regression Residuals) for Phase 3 Deep Learning models.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def _safe_float(val: Any, digits: int = 4) -> Optional[float]:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except Exception:
        return None


def _downsample_curve(x_vals: np.ndarray, y_vals: np.ndarray, max_points: int = 40) -> List[Dict[str, float]]:
    if len(x_vals) == 0:
        return []
    if len(x_vals) > max_points:
        indices = np.linspace(0, len(x_vals) - 1, max_points, dtype=int)
        x_vals = x_vals[indices]
        y_vals = y_vals[indices]
    return [
        {"x": round(float(x), 4), "y": round(float(y), 4)}
        for x, y in zip(x_vals, y_vals)
    ]


def compute_regression_evaluation(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    mse = mean_squared_error(y_true, y_pred)
    rmse = math.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else 0.0

    nonzero = np.abs(y_true) > 1e-6
    mape = (
        float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100.0)
        if np.any(nonzero)
        else None
    )

    actual_vs_predicted = [
        {
            "index": int(idx),
            "actual": round(float(a), 4),
            "predicted": round(float(p), 4),
            "residual": round(float(a - p), 4),
        }
        for idx, (a, p) in enumerate(zip(y_true[:150], y_pred[:150]))
    ]

    return {
        "metrics": {
            "mse": _safe_float(mse),
            "rmse": _safe_float(rmse),
            "mae": _safe_float(mae),
            "r2": _safe_float(r2),
            "mape_pct": _safe_float(mape, 2) if mape is not None else None,
        },
        "actual_vs_predicted": actual_vs_predicted,
    }


def compute_classification_evaluation(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray],
    class_labels: List[str],
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=int).reshape(-1)
    n_classes = len(class_labels)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist()

    roc_auc = None
    roc_curves: List[Dict[str, Any]] = []
    pr_curves: List[Dict[str, Any]] = []

    if y_probs is not None and len(y_probs) == len(y_true):
        y_probs = np.asarray(y_probs, dtype=float)
        if n_classes == 2 and y_probs.shape[1] >= 2:
            pos_probs = y_probs[:, 1]
            if len(np.unique(y_true)) == 2:
                roc_auc = roc_auc_score(y_true, pos_probs)
                fpr, tpr, _ = roc_curve(y_true, pos_probs)
                roc_curves.append({
                    "label": class_labels[1],
                    "auc": _safe_float(roc_auc),
                    "points": [{"fpr": p["x"], "tpr": p["y"]} for p in _downsample_curve(fpr, tpr)],
                })
                p_vals, r_vals, _ = precision_recall_curve(y_true, pos_probs)
                ap = average_precision_score(y_true, pos_probs)
                pr_curves.append({
                    "label": class_labels[1],
                    "ap": _safe_float(ap),
                    "points": [{"recall": p["x"], "precision": p["y"]} for p in _downsample_curve(r_vals, p_vals)],
                })
        elif n_classes > 2 and y_probs.shape[1] == n_classes:
            y_bin = label_binarize(y_true, classes=list(range(n_classes)))
            aucs = []
            for idx, cls_name in enumerate(class_labels):
                if len(np.unique(y_bin[:, idx])) < 2:
                    continue
                fpr, tpr, _ = roc_curve(y_bin[:, idx], y_probs[:, idx])
                cls_auc = roc_auc_score(y_bin[:, idx], y_probs[:, idx])
                aucs.append(cls_auc)
                roc_curves.append({
                    "label": cls_name,
                    "auc": _safe_float(cls_auc),
                    "points": [{"fpr": p["x"], "tpr": p["y"]} for p in _downsample_curve(fpr, tpr)],
                })
                p_vals, r_vals, _ = precision_recall_curve(y_bin[:, idx], y_probs[:, idx])
                ap = average_precision_score(y_bin[:, idx], y_probs[:, idx])
                pr_curves.append({
                    "label": cls_name,
                    "ap": _safe_float(ap),
                    "points": [{"recall": p["x"], "precision": p["y"]} for p in _downsample_curve(r_vals, p_vals)],
                })
            if aucs:
                roc_auc = float(np.mean(aucs))

    return {
        "metrics": {
            "accuracy": _safe_float(acc),
            "precision_weighted": _safe_float(prec),
            "recall_weighted": _safe_float(rec),
            "f1_weighted": _safe_float(f1),
            "roc_auc": _safe_float(roc_auc) if roc_auc is not None else None,
        },
        "confusion_matrix": {
            "labels": class_labels,
            "matrix": cm,
        },
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
    }
