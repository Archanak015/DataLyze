"""
Phase 2 Machine Learning Training Pipelines:
- Regression
- Classification
- Customer Segmentation (Clustering)
- Recommendation Engine
- Time-Series Forecasting
- Anomaly Detection

All supervised pipelines enforce split-before-fit preprocessing to prevent leakage,
perform cross-validation, optionally run hyperparameter tuning, evaluate against
baselines, persist trained joblib artifacts, and emit Automated ML Reports + visualization payloads.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from .preprocessing import (
    AutoTabularPreprocessor,
    _clean_numeric_series,
    _detect_datetime_series,
    analyze_ml_dataset,
    select_features_summary,
)
from .registry import forecast_future_from_bundle, recommend_from_bundle, save_model_artifact
from .reporting import build_ml_report


def _round(val: Any, digits: int = 4) -> Optional[float]:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except Exception:
        return None


def _extract_feature_importance(pipeline: Pipeline, feature_names: List[str]) -> List[Dict[str, Any]]:
    model = pipeline.named_steps.get("model")
    if model is None or not feature_names:
        return []

    raw_imp = None
    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        raw_imp = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if raw_imp is None or len(raw_imp) != len(feature_names):
        return []

    total = float(np.sum(raw_imp)) or 1.0
    items = [
        {
            "feature": name,
            "importance": round(float(val / total), 4),
            "raw_weight": round(float(val), 4),
        }
        for name, val in zip(feature_names, raw_imp)
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items[:15]


def _build_feature_schema(df: pd.DataFrame, feature_cols: List[str]) -> List[Dict[str, Any]]:
    schema = []
    for col in feature_cols:
        s = df[col]
        _, num_ratio = _clean_numeric_series(s)
        if num_ratio >= 0.75:
            coerced, _ = _clean_numeric_series(s)
            non_null = coerced.dropna()
            default_val = round(float(non_null.median()), 4) if not non_null.empty else 0.0
            schema.append({
                "name": col,
                "type": "numeric",
                "default": default_val,
                "min": _round(non_null.min()) if not non_null.empty else None,
                "max": _round(non_null.max()) if not non_null.empty else None,
            })
        else:
            non_null = s.dropna().astype(str)
            mode_val = str(non_null.mode().iloc[0]) if not non_null.empty else ""
            options = list(non_null.value_counts().head(15).index)
            schema.append({
                "name": col,
                "type": "categorical",
                "default": mode_val,
                "options": options,
            })
    return schema


def _select_feature_columns(
    df: pd.DataFrame,
    target_column: Optional[str],
    feature_columns: Optional[List[str]],
    profile: Dict[str, Any],
) -> List[str]:
    id_cols = set(profile.get("id_columns", []))
    if feature_columns:
        cols = [c for c in feature_columns if c in df.columns and c != target_column]
    else:
        cols = [c for c in df.columns if c != target_column and c not in id_cols]
    if not cols:
        cols = [c for c in df.columns if c != target_column]
    return cols


def _build_model_id(task_type: str, dataset_name: str) -> str:
    slug = "".join(ch if ch.isalnum() else "_" for ch in (dataset_name or "dataset").lower()).strip("_")[:24] or "dataset"
    return f"ml_{task_type}_{slug}_{int(time.time() * 1000)}"


# ============================================================
# 1. REGRESSION PIPELINE
# ============================================================

def train_regression(
    df: pd.DataFrame,
    *,
    target_column: str,
    dataset_name: str = "dataset",
    feature_columns: Optional[List[str]] = None,
    test_size: float = 0.2,
    cv_folds: int = 5,
    enable_tuning: bool = True,
    enable_feature_engineering: bool = True,
    enable_feature_selection: bool = False,
    scaling: str = "standard",
    random_state: int = 42,
) -> Dict[str, Any]:
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    profile = analyze_ml_dataset(df)
    y_raw, num_ratio = _clean_numeric_series(df[target_column])
    if num_ratio < 0.7:
        raise ValueError(f"Target '{target_column}' is not numeric enough for regression.")

    valid_mask = y_raw.notna()
    rows_dropped = int((~valid_mask).sum())
    work_df = df.loc[valid_mask].copy()
    y = y_raw.loc[valid_mask].astype(float)

    if len(work_df) < 8:
        raise ValueError("Regression requires at least 8 valid rows with non-null targets.")

    feat_cols = _select_feature_columns(work_df, target_column, feature_columns, profile)
    if not feat_cols:
        raise ValueError("No usable feature columns remain for regression.")

    X = work_df[feat_cols].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=min(max(float(test_size), 0.1), 0.4), random_state=random_state
    )

    prep_template = AutoTabularPreprocessor(
        enable_feature_engineering=enable_feature_engineering,
        enable_feature_selection=enable_feature_selection,
        task_type="regression",
        scaling=scaling,
    )

    # Feature selection diagnostics strictly on X_train
    prep_diag = AutoTabularPreprocessor(
        enable_feature_engineering=enable_feature_engineering,
        enable_feature_selection=False,
        task_type="regression",
        scaling=scaling,
    )
    X_train_diag = prep_diag.fit_transform(X_train, y_train)
    fs_summary = select_features_summary(
        X_train_diag,
        y_train.to_numpy(),
        prep_diag.get_feature_names_out(),
        task_type="regression",
    )

    candidates = [
        ("Baseline (Mean Dummy)", DummyRegressor(strategy="mean")),
        ("Linear Regression", LinearRegression()),
        ("Ridge Regression", Ridge(alpha=1.0)),
        ("Random Forest Regressor", RandomForestRegressor(n_estimators=120, max_depth=10, random_state=random_state)),
        ("Gradient Boosting Regressor", GradientBoostingRegressor(n_estimators=100, learning_rate=0.08, random_state=random_state)),
    ]

    actual_folds = max(2, min(int(cv_folds), len(X_train) // 2, 5))
    cv = KFold(n_splits=actual_folds, shuffle=True, random_state=random_state)

    leaderboard: List[Dict[str, Any]] = []
    fitted_pipes: Dict[str, Pipeline] = {}

    for name, est in candidates:
        pipe = Pipeline([("prep", AutoTabularPreprocessor(
            enable_feature_engineering=enable_feature_engineering,
            enable_feature_selection=enable_feature_selection,
            task_type="regression",
            scaling=scaling,
        )), ("model", est)])

        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
        pipe.fit(X_train, y_train)
        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)

        rmse = math.sqrt(mean_squared_error(y_test, test_pred))
        mae = mean_absolute_error(y_test, test_pred)
        r2 = r2_score(y_test, test_pred)
        train_r2 = r2_score(y_train, train_pred)
        nonzero = np.abs(y_test.to_numpy()) > 1e-6
        mape = (
            float(np.mean(np.abs((y_test.to_numpy()[nonzero] - test_pred[nonzero]) / y_test.to_numpy()[nonzero])) * 100.0)
            if np.any(nonzero)
            else None
        )

        leaderboard.append({
            "model": name,
            "rmse": _round(rmse),
            "mae": _round(mae),
            "r2": _round(r2),
            "train_r2": _round(train_r2),
            "mape_pct": _round(mape, 2) if mape is not None else None,
            "cv_r2_mean": _round(np.mean(cv_scores)),
            "cv_r2_std": _round(np.std(cv_scores)),
        })
        fitted_pipes[name] = pipe

    # Rank non-dummy models by RMSE (lowest) then R2 (highest)
    non_dummy = [m for m in leaderboard if not m["model"].startswith("Baseline")]
    best_row = min(non_dummy, key=lambda r: (r["rmse"] if r["rmse"] is not None else 1e18))
    best_name = best_row["model"]
    best_pipe = fitted_pipes[best_name]

    tuning_summary: Dict[str, Any] = {"tuned": False, "n_candidates": 0, "best_params": {}}
    if enable_tuning and len(X_train) >= 12:
        if "Random Forest" in best_name:
            param_dist = {
                "model__n_estimators": [80, 140, 200],
                "model__max_depth": [None, 6, 12],
                "model__min_samples_split": [2, 4, 6],
            }
        elif "Gradient Boosting" in best_name:
            param_dist = {
                "model__n_estimators": [80, 120, 160],
                "model__learning_rate": [0.03, 0.08, 0.12],
                "model__max_depth": [2, 3, 4],
            }
        elif "Ridge" in best_name:
            param_dist = {"model__alpha": [0.01, 0.1, 1.0, 10.0, 50.0]}
        else:
            param_dist = None

        if param_dist:
            search = RandomizedSearchCV(
                best_pipe,
                param_distributions=param_dist,
                n_iter=min(6, sum(len(v) for v in param_dist.values())),
                cv=cv,
                scoring="neg_root_mean_squared_error",
                random_state=random_state,
                n_jobs=1,
            )
            search.fit(X_train, y_train)
            tuned_pipe = search.best_estimator_
            tuned_pred = tuned_pipe.predict(X_test)
            tuned_rmse = math.sqrt(mean_squared_error(y_test, tuned_pred))
            if tuned_rmse <= (best_row["rmse"] or 1e18) * 1.02:
                best_pipe = tuned_pipe
                best_name = f"{best_name} (Tuned)"
                tuned_mae = mean_absolute_error(y_test, tuned_pred)
                tuned_r2 = r2_score(y_test, tuned_pred)
                tuned_train_r2 = r2_score(y_train, tuned_pipe.predict(X_train))
                best_row = {
                    "model": best_name,
                    "rmse": _round(tuned_rmse),
                    "mae": _round(tuned_mae),
                    "r2": _round(tuned_r2),
                    "train_r2": _round(tuned_train_r2),
                    "mape_pct": best_row["mape_pct"],
                    "cv_r2_mean": best_row["cv_r2_mean"],
                    "cv_r2_std": best_row["cv_r2_std"],
                }
                leaderboard.append(best_row)
            tuning_summary = {
                "tuned": True,
                "n_candidates": len(search.cv_results_["params"]),
                "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            }

    leaderboard.sort(key=lambda r: (r["rmse"] if r["rmse"] is not None else 1e18))
    y_pred_final = best_pipe.predict(X_test)
    feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
    feature_importance = _extract_feature_importance(best_pipe, feat_names)

    actual_vs_predicted = [
        {
            "index": int(idx),
            "actual": round(float(act), 4),
            "predicted": round(float(pred), 4),
            "residual": round(float(act - pred), 4),
        }
        for idx, (act, pred) in enumerate(zip(y_test.to_numpy()[:120], y_pred_final[:120]))
    ]

    model_id = _build_model_id("regression", dataset_name)
    prep_audit = {
        "rows_after_cleaning": len(work_df),
        "rows_dropped_missing_target": rows_dropped,
        "total_missing_before_imputation": int(X.isna().sum().sum()),
        "engineered_features": best_pipe.named_steps["prep"].fe_.engineered_features_,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    best_metrics = {
        "rmse": best_row["rmse"],
        "mae": best_row["mae"],
        "r2": best_row["r2"],
        "mape_pct": best_row["mape_pct"],
    }
    cv_summary = {
        "enabled": True,
        "strategy": "KFold",
        "folds": actual_folds,
        "metric": "R2",
        "mean_score": best_row["cv_r2_mean"],
        "std_score": best_row["cv_r2_std"],
    }
    overfit_gap = (best_row["train_r2"] - best_row["r2"]) if (best_row["train_r2"] is not None and best_row["r2"] is not None) else 0.0
    diagnostics = {"overfitting_gap": round(float(overfit_gap), 4), "scaling": scaling}

    report = build_ml_report(
        model_id=model_id,
        task_type="regression",
        dataset_name=dataset_name,
        target_column=target_column,
        best_model_name=best_name,
        preprocessing_summary=prep_audit,
        feature_selection_summary=fs_summary,
        leaderboard=leaderboard,
        best_metrics=best_metrics,
        cv_summary=cv_summary,
        tuning_summary=tuning_summary,
        feature_importance=feature_importance,
        diagnostics=diagnostics,
    )

    feature_schema = _build_feature_schema(work_df, feat_cols)
    saved_entry = save_model_artifact(
        model_id=model_id,
        artifact={
            "model_id": model_id,
            "task_type": "regression",
            "target_column": target_column,
            "feature_columns": feat_cols,
            "feature_schema": feature_schema,
            "pipeline": best_pipe,
            "report": report,
        },
        metadata={
            "task_type": "regression",
            "dataset_name": dataset_name,
            "target_column": target_column,
            "best_model": best_name,
            "feature_columns": feat_cols,
            "feature_schema": feature_schema,
            "metrics": best_metrics,
            "report": report,
        },
    )

    return {
        "success": True,
        "model_id": model_id,
        "task_type": "regression",
        "best_model": best_name,
        "target_column": target_column,
        "feature_columns": feat_cols,
        "feature_schema": feature_schema,
        "metrics": best_metrics,
        "cross_validation": cv_summary,
        "hyperparameter_tuning": tuning_summary,
        "preprocessing": prep_audit,
        "feature_selection": fs_summary,
        "leaderboard": leaderboard,
        "feature_importance": feature_importance,
        "visualizations": {
            "actual_vs_predicted": actual_vs_predicted,
            "feature_importance": feature_importance,
        },
        "report": report,
        "saved_model": saved_entry,
    }


# ============================================================
# 2. CLASSIFICATION PIPELINE
# ============================================================

def train_classification(
    df: pd.DataFrame,
    *,
    target_column: str,
    dataset_name: str = "dataset",
    feature_columns: Optional[List[str]] = None,
    test_size: float = 0.2,
    cv_folds: int = 5,
    enable_tuning: bool = True,
    enable_feature_engineering: bool = True,
    enable_feature_selection: bool = False,
    scaling: str = "standard",
    random_state: int = 42,
) -> Dict[str, Any]:
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    profile = analyze_ml_dataset(df)
    raw_target = df[target_column]
    valid_mask = raw_target.notna() & (raw_target.astype(str).str.strip() != "")
    rows_dropped = int((~valid_mask).sum())
    work_df = df.loc[valid_mask].copy()
    y_str = work_df[target_column].astype(str).str.strip()

    if len(work_df) < 10:
        raise ValueError("Classification requires at least 10 valid rows.")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y_str)
    classes = [str(c) for c in le.classes_]
    if len(classes) < 2:
        raise ValueError("Classification target must have at least 2 distinct classes.")

    feat_cols = _select_feature_columns(work_df, target_column, feature_columns, profile)
    if not feat_cols:
        raise ValueError("No usable feature columns remain for classification.")

    X = work_df[feat_cols].copy()
    class_counts = pd.Series(y_encoded).value_counts()
    can_stratify = int(class_counts.min()) >= 2

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=min(max(float(test_size), 0.1), 0.4),
        stratify=y_encoded if can_stratify else None,
        random_state=random_state,
    )

    prep_diag = AutoTabularPreprocessor(
        enable_feature_engineering=enable_feature_engineering,
        enable_feature_selection=False,
        task_type="classification",
        scaling=scaling,
    )
    X_train_diag = prep_diag.fit_transform(X_train, y_train)
    fs_summary = select_features_summary(
        X_train_diag,
        y_train,
        prep_diag.get_feature_names_out(),
        task_type="classification",
    )

    candidates = [
        ("Baseline (Most Frequent)", DummyClassifier(strategy="most_frequent")),
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=random_state)),
        ("Random Forest Classifier", RandomForestClassifier(n_estimators=120, max_depth=10, random_state=random_state)),
        ("Gradient Boosting Classifier", GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, random_state=random_state)),
    ]

    min_train_class = int(pd.Series(y_train).value_counts().min())
    actual_folds = max(2, min(int(cv_folds), min_train_class, 5)) if min_train_class >= 2 else 2
    cv = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=random_state) if min_train_class >= 2 else KFold(n_splits=2, shuffle=True, random_state=random_state)

    leaderboard: List[Dict[str, Any]] = []
    fitted_pipes: Dict[str, Pipeline] = {}

    for name, est in candidates:
        pipe = Pipeline([("prep", AutoTabularPreprocessor(
            enable_feature_engineering=enable_feature_engineering,
            enable_feature_selection=enable_feature_selection,
            task_type="classification",
            scaling=scaling,
        )), ("model", est)])

        try:
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_weighted")
        except Exception:
            cv_scores = np.array([0.0])

        pipe.fit(X_train, y_train)
        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, test_pred)
        train_acc = accuracy_score(y_train, train_pred)
        prec = precision_score(y_test, test_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, test_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, test_pred, average="weighted", zero_division=0)

        roc_auc = None
        if hasattr(pipe, "predict_proba") and len(np.unique(y_test)) >= 2:
            try:
                probs = pipe.predict_proba(X_test)
                if len(classes) == 2 and probs.shape[1] == 2:
                    roc_auc = roc_auc_score(y_test, probs[:, 1])
                elif probs.shape[1] == len(classes) and len(np.unique(y_test)) == len(classes):
                    roc_auc = roc_auc_score(y_test, probs, multi_class="ovr", average="weighted")
            except Exception:
                roc_auc = None

        leaderboard.append({
            "model": name,
            "accuracy": _round(acc),
            "precision_weighted": _round(prec),
            "recall_weighted": _round(rec),
            "f1_weighted": _round(f1),
            "roc_auc": _round(roc_auc) if roc_auc is not None else None,
            "train_accuracy": _round(train_acc),
            "cv_f1_mean": _round(np.mean(cv_scores)),
            "cv_f1_std": _round(np.std(cv_scores)),
        })
        fitted_pipes[name] = pipe

    non_dummy = [m for m in leaderboard if not m["model"].startswith("Baseline")]
    best_row = max(non_dummy, key=lambda r: (r["f1_weighted"] or 0.0, r["accuracy"] or 0.0))
    best_name = best_row["model"]
    best_pipe = fitted_pipes[best_name]

    tuning_summary: Dict[str, Any] = {"tuned": False, "n_candidates": 0, "best_params": {}}
    if enable_tuning and len(X_train) >= 12 and min_train_class >= 2:
        if "Random Forest" in best_name:
            param_dist = {
                "model__n_estimators": [80, 140, 200],
                "model__max_depth": [None, 6, 12],
                "model__min_samples_split": [2, 4],
            }
        elif "Gradient Boosting" in best_name:
            param_dist = {
                "model__n_estimators": [80, 120],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            }
        elif "Logistic Regression" in best_name:
            param_dist = {"model__C": [0.1, 1.0, 5.0, 10.0]}
        else:
            param_dist = None

        if param_dist:
            search = RandomizedSearchCV(
                best_pipe,
                param_distributions=param_dist,
                n_iter=min(5, sum(len(v) for v in param_dist.values())),
                cv=cv,
                scoring="f1_weighted",
                random_state=random_state,
                n_jobs=1,
            )
            search.fit(X_train, y_train)
            tuned_pipe = search.best_estimator_
            tuned_pred = tuned_pipe.predict(X_test)
            tuned_f1 = f1_score(y_test, tuned_pred, average="weighted", zero_division=0)
            if tuned_f1 >= (best_row["f1_weighted"] or 0.0):
                best_pipe = tuned_pipe
                best_name = f"{best_name} (Tuned)"
                best_row = {
                    **best_row,
                    "model": best_name,
                    "accuracy": _round(accuracy_score(y_test, tuned_pred)),
                    "precision_weighted": _round(precision_score(y_test, tuned_pred, average="weighted", zero_division=0)),
                    "recall_weighted": _round(recall_score(y_test, tuned_pred, average="weighted", zero_division=0)),
                    "f1_weighted": _round(tuned_f1),
                    "train_accuracy": _round(accuracy_score(y_train, tuned_pipe.predict(X_train))),
                }
                leaderboard.append(best_row)
            tuning_summary = {
                "tuned": True,
                "n_candidates": len(search.cv_results_["params"]),
                "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            }

    leaderboard.sort(key=lambda r: (r["f1_weighted"] or 0.0, r["accuracy"] or 0.0), reverse=True)
    y_pred_final = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_final, labels=list(range(len(classes)))).tolist()
    feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
    feature_importance = _extract_feature_importance(best_pipe, feat_names)

    model_id = _build_model_id("classification", dataset_name)
    prep_audit = {
        "rows_after_cleaning": len(work_df),
        "rows_dropped_missing_target": rows_dropped,
        "total_missing_before_imputation": int(X.isna().sum().sum()),
        "engineered_features": best_pipe.named_steps["prep"].fe_.engineered_features_,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "classes": classes,
    }
    best_metrics = {
        "accuracy": best_row["accuracy"],
        "precision_weighted": best_row["precision_weighted"],
        "recall_weighted": best_row["recall_weighted"],
        "f1_weighted": best_row["f1_weighted"],
        "roc_auc": best_row["roc_auc"],
    }
    cv_summary = {
        "enabled": True,
        "strategy": "StratifiedKFold" if min_train_class >= 2 else "KFold",
        "folds": actual_folds,
        "metric": "F1 (Weighted)",
        "mean_score": best_row["cv_f1_mean"],
        "std_score": best_row["cv_f1_std"],
    }
    overfit_gap = (best_row["train_accuracy"] - best_row["accuracy"]) if (best_row["train_accuracy"] is not None and best_row["accuracy"] is not None) else 0.0
    diagnostics = {"overfitting_gap": round(float(overfit_gap), 4), "scaling": scaling}

    report = build_ml_report(
        model_id=model_id,
        task_type="classification",
        dataset_name=dataset_name,
        target_column=target_column,
        best_model_name=best_name,
        preprocessing_summary=prep_audit,
        feature_selection_summary=fs_summary,
        leaderboard=leaderboard,
        best_metrics=best_metrics,
        cv_summary=cv_summary,
        tuning_summary=tuning_summary,
        feature_importance=feature_importance,
        diagnostics=diagnostics,
    )

    feature_schema = _build_feature_schema(work_df, feat_cols)
    saved_entry = save_model_artifact(
        model_id=model_id,
        artifact={
            "model_id": model_id,
            "task_type": "classification",
            "target_column": target_column,
            "feature_columns": feat_cols,
            "feature_schema": feature_schema,
            "label_encoder": le,
            "pipeline": best_pipe,
            "report": report,
        },
        metadata={
            "task_type": "classification",
            "dataset_name": dataset_name,
            "target_column": target_column,
            "best_model": best_name,
            "feature_columns": feat_cols,
            "feature_schema": feature_schema,
            "classes": classes,
            "metrics": best_metrics,
            "report": report,
        },
    )

    return {
        "success": True,
        "model_id": model_id,
        "task_type": "classification",
        "best_model": best_name,
        "target_column": target_column,
        "classes": classes,
        "feature_columns": feat_cols,
        "feature_schema": feature_schema,
        "metrics": best_metrics,
        "cross_validation": cv_summary,
        "hyperparameter_tuning": tuning_summary,
        "preprocessing": prep_audit,
        "feature_selection": fs_summary,
        "leaderboard": leaderboard,
        "feature_importance": feature_importance,
        "visualizations": {
            "confusion_matrix": {"labels": classes, "matrix": cm},
            "feature_importance": feature_importance,
        },
        "report": report,
        "saved_model": saved_entry,
    }


# ============================================================
# 3. CUSTOMER SEGMENTATION (CLUSTERING)
# ============================================================

def train_clustering(
    df: pd.DataFrame,
    *,
    dataset_name: str = "dataset",
    feature_columns: Optional[List[str]] = None,
    n_clusters: Optional[int] = None,
    enable_feature_engineering: bool = True,
    scaling: str = "standard",
    random_state: int = 42,
) -> Dict[str, Any]:
    if df is None or len(df) < 6:
        raise ValueError("Customer segmentation requires at least 6 records.")

    profile = analyze_ml_dataset(df)
    feat_cols = _select_feature_columns(df, None, feature_columns, profile)
    if not feat_cols:
        raise ValueError("No feature columns available for clustering.")

    X = df[feat_cols].copy()
    prep = AutoTabularPreprocessor(
        enable_feature_engineering=enable_feature_engineering,
        enable_feature_selection=False,
        task_type="clustering",
        scaling=scaling,
    )
    X_mat = prep.fit_transform(X)
    if X_mat.shape[1] == 0:
        raise ValueError("Unable to extract numeric features for clustering.")

    max_k = min(8, len(X) - 1)
    k_candidates = [int(n_clusters)] if n_clusters and 2 <= int(n_clusters) < len(X) else list(range(2, max_k + 1))

    k_evaluations: List[Dict[str, Any]] = []
    best_model = None
    best_k = k_candidates[0]
    best_sil = -2.0

    for k in k_candidates:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_mat)
        if len(set(labels)) < 2:
            continue
        sil = float(silhouette_score(X_mat, labels))
        ch = float(calinski_harabasz_score(X_mat, labels))
        db = float(davies_bouldin_score(X_mat, labels))
        k_evaluations.append({
            "model": f"KMeans (k={k})",
            "k": k,
            "silhouette_score": _round(sil),
            "calinski_harabasz": _round(ch, 2),
            "davies_bouldin": _round(db),
            "inertia": _round(km.inertia_, 2),
        })
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_model = km

    if best_model is None:
        best_k = 2
        best_model = KMeans(n_clusters=2, n_init=10, random_state=random_state).fit(X_mat)

    labels = best_model.predict(X_mat)
    pipe = Pipeline([("prep", prep), ("model", best_model)])

    # 2D PCA projection for cluster scatter visualization
    if X_mat.shape[1] >= 2:
        pca = PCA(n_components=2, random_state=random_state)
        coords = pca.fit_transform(X_mat)
        explained_var = [round(float(v) * 100.0, 2) for v in pca.explained_variance_ratio_]
    else:
        coords = np.column_stack([X_mat[:, 0], np.zeros(len(X_mat))])
        explained_var = [100.0, 0.0]

    scatter_points = [
        {
            "index": idx,
            "pc1": round(float(coords[idx, 0]), 4),
            "pc2": round(float(coords[idx, 1]), 4),
            "cluster": int(labels[idx]),
            "segment": f"Segment {int(labels[idx]) + 1}",
        }
        for idx in range(min(len(coords), 400))
    ]

    # Build human-readable segment summaries
    num_cols = [c for c in profile.get("numeric_columns", []) if c in feat_cols]
    scored_df = df.copy()
    scored_df["_cluster"] = labels
    cluster_profiles: List[Dict[str, Any]] = []
    cluster_labels_map: Dict[int, str] = {}

    for c_id in sorted(set(int(x) for x in labels)):
        sub = scored_df[scored_df["_cluster"] == c_id]
        means: Dict[str, float] = {}
        for nc in num_cols[:6]:
            coerced, _ = _clean_numeric_series(sub[nc])
            if not coerced.dropna().empty:
                means[nc] = round(float(coerced.mean()), 2)
        seg_name = f"Segment {c_id + 1}"
        cluster_labels_map[c_id] = seg_name
        cluster_profiles.append({
            "cluster": c_id,
            "segment": seg_name,
            "size": int(len(sub)),
            "share_pct": round((len(sub) / len(scored_df)) * 100.0, 2),
            "feature_means": means,
        })

    best_eval = next((e for e in k_evaluations if e["k"] == best_k), None) or {
        "silhouette_score": _round(best_sil),
        "calinski_harabasz": None,
        "davies_bouldin": None,
    }
    best_metrics = {
        "n_clusters": best_k,
        "silhouette_score": best_eval.get("silhouette_score"),
        "calinski_harabasz": best_eval.get("calinski_harabasz"),
        "davies_bouldin": best_eval.get("davies_bouldin"),
    }

    model_id = _build_model_id("clustering", dataset_name)
    prep_audit = {
        "rows_after_cleaning": len(df),
        "rows_dropped_missing_target": 0,
        "total_missing_before_imputation": int(X.isna().sum().sum()),
        "engineered_features": prep.fe_.engineered_features_,
    }
    report = build_ml_report(
        model_id=model_id,
        task_type="clustering",
        dataset_name=dataset_name,
        target_column=None,
        best_model_name=f"KMeans (k={best_k})",
        preprocessing_summary=prep_audit,
        feature_selection_summary={"selected_features": prep.get_feature_names_out()},
        leaderboard=k_evaluations,
        best_metrics=best_metrics,
        cv_summary={"enabled": False},
        tuning_summary={"tuned": len(k_candidates) > 1, "n_candidates": len(k_candidates), "best_params": {"n_clusters": best_k}},
        feature_importance=[],
        diagnostics={"pca_variance_explained_pct": explained_var},
    )

    feature_schema = _build_feature_schema(df, feat_cols)
    saved_entry = save_model_artifact(
        model_id=model_id,
        artifact={
            "model_id": model_id,
            "task_type": "clustering",
            "feature_columns": feat_cols,
            "feature_schema": feature_schema,
            "cluster_labels": cluster_labels_map,
            "pipeline": pipe,
            "report": report,
        },
        metadata={
            "task_type": "clustering",
            "dataset_name": dataset_name,
            "best_model": f"KMeans (k={best_k})",
            "feature_columns": feat_cols,
            "feature_schema": feature_schema,
            "metrics": best_metrics,
            "report": report,
        },
    )

    return {
        "success": True,
        "model_id": model_id,
        "task_type": "clustering",
        "best_model": f"KMeans (k={best_k})",
        "feature_columns": feat_cols,
        "feature_schema": feature_schema,
        "metrics": best_metrics,
        "cluster_profiles": cluster_profiles,
        "leaderboard": k_evaluations,
        "visualizations": {
            "pca_scatter": scatter_points,
            "explained_variance_pct": explained_var,
            "k_silhouette_curve": k_evaluations,
        },
        "report": report,
        "saved_model": saved_entry,
    }


# ============================================================
# 4. RECOMMENDATION ENGINE
# ============================================================

def train_recommendation(
    df: pd.DataFrame,
    *,
    dataset_name: str = "dataset",
    feature_columns: Optional[List[str]] = None,
    id_column: Optional[str] = None,
    top_n: int = 5,
    scaling: str = "standard",
) -> Dict[str, Any]:
    if df is None or len(df) < 3:
        raise ValueError("Recommendation engine requires at least 3 records.")

    profile = analyze_ml_dataset(df)
    resolved_id = id_column if (id_column and id_column in df.columns) else (
        profile["id_columns"][0] if profile["id_columns"] else None
    )
    feat_cols = _select_feature_columns(df, resolved_id, feature_columns, profile)
    if not feat_cols:
        feat_cols = [c for c in df.columns if c != resolved_id] or list(df.columns)

    prep = AutoTabularPreprocessor(
        enable_feature_engineering=False,
        enable_feature_selection=False,
        task_type="recommendation",
        scaling=scaling,
    )
    feature_matrix = prep.fit_transform(df[feat_cols].copy())
    if feature_matrix.shape[1] == 0:
        raise ValueError("No numeric or categorical features could be vectorized for recommendations.")

    catalog_records = df.head(2000).fillna("").to_dict(orient="records")
    feature_matrix = feature_matrix[: len(catalog_records)]

    model_id = _build_model_id("recommendation", dataset_name)
    bundle = {
        "model_id": model_id,
        "task_type": "recommendation",
        "id_column": resolved_id,
        "feature_columns": feat_cols,
        "preprocessor": prep,
        "feature_matrix": feature_matrix,
        "catalog_records": catalog_records,
    }

    sample_rec = recommend_from_bundle(bundle, item_index=0, top_n=min(top_n, len(catalog_records) - 1))
    avg_sim = (
        float(np.mean([r["similarity_score"] for r in sample_rec["recommendations"]]))
        if sample_rec["recommendations"]
        else 0.0
    )

    best_metrics = {
        "catalog_size": len(catalog_records),
        "vector_dimensions": int(feature_matrix.shape[1]),
        "sample_mean_cosine_similarity": _round(avg_sim),
    }

    prep_audit = {
        "rows_after_cleaning": len(catalog_records),
        "rows_dropped_missing_target": 0,
        "total_missing_before_imputation": int(df[feat_cols].isna().sum().sum()),
        "engineered_features": [],
    }
    report = build_ml_report(
        model_id=model_id,
        task_type="recommendation",
        dataset_name=dataset_name,
        target_column=resolved_id,
        best_model_name="Cosine Feature Similarity Engine",
        preprocessing_summary=prep_audit,
        feature_selection_summary={"selected_features": prep.get_feature_names_out()},
        leaderboard=[{"model": "Cosine Feature Similarity Engine", **best_metrics}],
        best_metrics=best_metrics,
        cv_summary={"enabled": False},
        tuning_summary={"tuned": False, "n_candidates": 0, "best_params": {}},
        feature_importance=[],
        diagnostics={"id_column": resolved_id},
    )

    feature_schema = _build_feature_schema(df, feat_cols)
    bundle["report"] = report
    bundle["feature_schema"] = feature_schema

    saved_entry = save_model_artifact(
        model_id=model_id,
        artifact=bundle,
        metadata={
            "task_type": "recommendation",
            "dataset_name": dataset_name,
            "id_column": resolved_id,
            "best_model": "Cosine Feature Similarity Engine",
            "feature_columns": feat_cols,
            "feature_schema": feature_schema,
            "metrics": best_metrics,
            "report": report,
        },
    )

    return {
        "success": True,
        "model_id": model_id,
        "task_type": "recommendation",
        "best_model": "Cosine Feature Similarity Engine",
        "id_column": resolved_id,
        "feature_columns": feat_cols,
        "feature_schema": feature_schema,
        "metrics": best_metrics,
        "sample_recommendations": sample_rec["recommendations"],
        "catalog_preview": [
            {
                "item_index": idx,
                "label": str(row.get(resolved_id) if resolved_id else f"Item {idx + 1}"),
                "preview": {k: row[k] for k in list(row.keys())[:4]},
            }
            for idx, row in enumerate(catalog_records[:100])
        ],
        "report": report,
        "saved_model": saved_entry,
    }


# ============================================================
# 5. TIME-SERIES FORECASTING
# ============================================================

def train_forecasting(
    df: pd.DataFrame,
    *,
    date_column: str,
    target_column: str,
    dataset_name: str = "dataset",
    horizon: int = 7,
    random_state: int = 42,
) -> Dict[str, Any]:
    if date_column not in df.columns or target_column not in df.columns:
        raise ValueError("Both date_column and target_column must exist in dataset.")

    dt_series, dt_ratio = _detect_datetime_series(df[date_column])
    y_series, num_ratio = _clean_numeric_series(df[target_column])
    if dt_ratio < 0.6 or num_ratio < 0.7:
        raise ValueError("Selected date_column must contain valid dates and target_column must be numeric.")

    ts_df = pd.DataFrame({"_dt": dt_series, "_y": y_series}).dropna()
    ts_df = ts_df.groupby("_dt", as_index=False)["_y"].mean().sort_values("_dt").reset_index(drop=True)

    if len(ts_df) < 10:
        raise ValueError("Time-series forecasting requires at least 10 unique timestamp observations.")

    values = ts_df["_y"].to_numpy(dtype=float)
    dates = ts_df["_dt"]
    n_lags = min(3, max(1, len(ts_df) // 5))

    # Stationarity heuristic: compare first-half vs second-half mean/std drift
    half = len(values) // 2
    mean_shift_ratio = abs(float(np.mean(values[half:]) - np.mean(values[:half]))) / (float(np.std(values)) + 1e-6)
    is_stationary = bool(mean_shift_ratio < 0.75)

    # Build lagged supervised table chronologically
    lag_rows = []
    for i in range(n_lags, len(ts_df)):
        row = {
            "t_idx": i,
            "month": int(dates.iloc[i].month),
            "dayofweek": int(dates.iloc[i].dayofweek),
            "_dt": dates.iloc[i],
            "_y": float(values[i]),
        }
        for k in range(1, n_lags + 1):
            row[f"lag_{k}"] = float(values[i - k])
        lag_rows.append(row)

    feat_df = pd.DataFrame(lag_rows)
    feature_names = ["t_idx", "month", "dayofweek"] + [f"lag_{k}" for k in range(1, n_lags + 1)]
    split_idx = max(n_lags + 2, int(len(feat_df) * 0.8))
    if split_idx >= len(feat_df):
        split_idx = len(feat_df) - 2

    train_df = feat_df.iloc[:split_idx]
    test_df = feat_df.iloc[split_idx:]
    X_train, y_train = train_df[feature_names], train_df["_y"]
    X_test, y_test = test_df[feature_names], test_df["_y"]

    # Baseline: naive last-value persistence (lag_1)
    naive_pred = test_df["lag_1"].to_numpy(dtype=float)
    naive_rmse = math.sqrt(mean_squared_error(y_test, naive_pred))
    naive_mae = mean_absolute_error(y_test, naive_pred)

    candidates = [
        ("Ridge Trend + Lag Forecaster", Ridge(alpha=1.0)),
        ("Random Forest Lag Forecaster", RandomForestRegressor(n_estimators=100, max_depth=6, random_state=random_state)),
        ("Gradient Boosting Lag Forecaster", GradientBoostingRegressor(n_estimators=80, learning_rate=0.08, random_state=random_state)),
    ]

    leaderboard = [{
        "model": "Baseline (Naive Persistence)",
        "rmse": _round(naive_rmse),
        "mae": _round(naive_mae),
        "mape_pct": _round(float(np.mean(np.abs((y_test.to_numpy() - naive_pred) / np.maximum(np.abs(y_test.to_numpy()), 1e-6))) * 100.0), 2),
        "cv_rmse_mean": None,
    }]

    tscv = TimeSeriesSplit(n_splits=min(3, max(2, len(X_train) // 3)))
    fitted_models: Dict[str, Any] = {}
    best_name = "Ridge Trend + Lag Forecaster"
    best_rmse = 1e18

    for name, est in candidates:
        try:
            cv_scores = cross_val_score(est, X_train, y_train, cv=tscv, scoring="neg_root_mean_squared_error")
            cv_rmse = float(-np.mean(cv_scores))
        except Exception:
            cv_rmse = None

        est.fit(X_train, y_train)
        pred = est.predict(X_test)
        rmse = math.sqrt(mean_squared_error(y_test, pred))
        mae = mean_absolute_error(y_test, pred)
        mape = float(np.mean(np.abs((y_test.to_numpy() - pred) / np.maximum(np.abs(y_test.to_numpy()), 1e-6))) * 100.0)

        leaderboard.append({
            "model": name,
            "rmse": _round(rmse),
            "mae": _round(mae),
            "mape_pct": _round(mape, 2),
            "cv_rmse_mean": _round(cv_rmse) if cv_rmse is not None else None,
        })
        fitted_models[name] = est
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name

    # Retrain selected model on full series for future forecasting
    final_model = fitted_models[best_name]
    test_preds = final_model.predict(X_test)
    residual_std = float(np.std(y_test.to_numpy() - test_preds)) or float(np.std(values) * 0.1)

    final_model.fit(feat_df[feature_names], feat_df["_y"])
    diffs = dates.diff().dropna().dt.days
    median_step_days = max(1, int(diffs.median())) if not diffs.empty else 1

    model_id = _build_model_id("forecasting", dataset_name)
    bundle = {
        "model_id": model_id,
        "task_type": "forecasting",
        "date_column": date_column,
        "target_column": target_column,
        "feature_columns": ["horizon"],
        "n_lags": n_lags,
        "median_step_days": median_step_days,
        "last_date": dates.iloc[-1].strftime("%Y-%m-%d"),
        "history_values": [float(v) for v in values[-max(n_lags + 2, 10):]],
        "residual_std": residual_std,
        "model": final_model,
    }
    future_res = forecast_future_from_bundle(bundle, horizon=horizon)

    historical_series = []
    test_start_dt = test_df["_dt"].iloc[0]
    test_pred_map = {
        row["_dt"].strftime("%Y-%m-%d"): float(p)
        for (_, row), p in zip(test_df.iterrows(), test_preds)
    }
    for _, r in ts_df.iterrows():
        d_str = r["_dt"].strftime("%Y-%m-%d")
        historical_series.append({
            "date": d_str,
            "actual": round(float(r["_y"]), 4),
            "predicted": round(test_pred_map[d_str], 4) if d_str in test_pred_map else None,
            "split": "test" if r["_dt"] >= test_start_dt else "train",
        })

    best_row = next(r for r in leaderboard if r["model"] == best_name)
    best_metrics = {
        "rmse": best_row["rmse"],
        "mae": best_row["mae"],
        "mape_pct": best_row["mape_pct"],
        "is_stationary": is_stationary,
        "horizon_steps": int(horizon),
    }

    report = build_ml_report(
        model_id=model_id,
        task_type="forecasting",
        dataset_name=dataset_name,
        target_column=target_column,
        best_model_name=best_name,
        preprocessing_summary={
            "rows_after_cleaning": len(ts_df),
            "rows_dropped_missing_target": int(len(df) - len(ts_df)),
            "total_missing_before_imputation": 0,
            "engineered_features": feature_names,
        },
        feature_selection_summary={"selected_features": feature_names},
        leaderboard=leaderboard,
        best_metrics=best_metrics,
        cv_summary={"enabled": True, "strategy": "TimeSeriesSplit", "folds": tscv.n_splits, "metric": "RMSE", "mean_score": best_row["cv_rmse_mean"], "std_score": None},
        tuning_summary={"tuned": False, "n_candidates": len(candidates), "best_params": {"n_lags": n_lags}},
        feature_importance=[],
        diagnostics={"is_stationary": is_stationary, "mean_shift_ratio": round(mean_shift_ratio, 4), "median_step_days": median_step_days},
    )

    bundle["report"] = report
    feature_schema = [{"name": "horizon", "type": "numeric", "default": int(horizon), "min": 1, "max": 60}]

    saved_entry = save_model_artifact(
        model_id=model_id,
        artifact=bundle,
        metadata={
            "task_type": "forecasting",
            "dataset_name": dataset_name,
            "target_column": target_column,
            "date_column": date_column,
            "best_model": best_name,
            "feature_columns": ["horizon"],
            "feature_schema": feature_schema,
            "metrics": best_metrics,
            "report": report,
        },
    )

    return {
        "success": True,
        "model_id": model_id,
        "task_type": "forecasting",
        "best_model": best_name,
        "date_column": date_column,
        "target_column": target_column,
        "feature_schema": feature_schema,
        "metrics": best_metrics,
        "stationarity": {"is_stationary": is_stationary, "mean_shift_ratio": round(mean_shift_ratio, 4)},
        "leaderboard": leaderboard,
        "visualizations": {
            "historical": historical_series,
            "forecast": future_res["forecasts"],
        },
        "report": report,
        "saved_model": saved_entry,
    }


# ============================================================
# 6. ANOMALY DETECTION
# ============================================================

def train_anomaly_detection(
    df: pd.DataFrame,
    *,
    dataset_name: str = "dataset",
    feature_columns: Optional[List[str]] = None,
    contamination: float = 0.08,
    enable_feature_engineering: bool = True,
    scaling: str = "robust",
    random_state: int = 42,
) -> Dict[str, Any]:
    if df is None or len(df) < 6:
        raise ValueError("Anomaly detection requires at least 6 records.")

    profile = analyze_ml_dataset(df)
    feat_cols = _select_feature_columns(df, None, feature_columns, profile)
    if not feat_cols:
        raise ValueError("No feature columns available for anomaly detection.")

    contam = min(max(float(contamination), 0.01), 0.35)
    X = df[feat_cols].copy()
    prep = AutoTabularPreprocessor(
        enable_feature_engineering=enable_feature_engineering,
        enable_feature_selection=False,
        task_type="anomaly_detection",
        scaling=scaling,
    )
    X_mat = prep.fit_transform(X)
    if X_mat.shape[1] == 0:
        raise ValueError("Unable to extract numeric features for anomaly detection.")

    iso = IsolationForest(contamination=contam, random_state=random_state)
    iso_labels = iso.fit_predict(X_mat)
    iso_scores = -iso.decision_function(X_mat)

    n_neighbors = min(20, max(2, len(X_mat) - 1))
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contam, novelty=True)
    lof.fit(X_mat)
    lof_labels = lof.predict(X_mat)

    # Statistical Z-score baseline
    z_max = np.max(np.abs(X_mat), axis=1)
    z_flags = np.where(z_max > 3.0, -1, 1)

    pipe = Pipeline([("prep", prep), ("model", iso)])

    # PCA 2D scatter
    if X_mat.shape[1] >= 2:
        pca = PCA(n_components=2, random_state=random_state)
        coords = pca.fit_transform(X_mat)
    else:
        coords = np.column_stack([X_mat[:, 0], np.zeros(len(X_mat))])

    flagged_records = []
    scatter_points = []
    for idx in range(len(df)):
        is_anom = bool(iso_labels[idx] == -1)
        score = round(float(iso_scores[idx]), 4)
        if idx < 400:
            scatter_points.append({
                "index": idx,
                "pc1": round(float(coords[idx, 0]), 4),
                "pc2": round(float(coords[idx, 1]), 4),
                "is_anomaly": is_anom,
                "status": "Anomaly" if is_anom else "Normal",
                "anomaly_score": score,
            })
        if is_anom and len(flagged_records) < 50:
            row_dict = df.iloc[idx].fillna("").to_dict()
            flagged_records.append({
                "row_index": idx,
                "anomaly_score": score,
                "lof_flagged": bool(lof_labels[idx] == -1),
                "zscore_flagged": bool(z_flags[idx] == -1),
                "record": {str(k): (v.item() if hasattr(v, "item") else v) for k, v in row_dict.items()},
            })

    flagged_records.sort(key=lambda r: r["anomaly_score"], reverse=True)
    iso_count = int(np.sum(iso_labels == -1))
    lof_count = int(np.sum(lof_labels == -1))
    z_count = int(np.sum(z_flags == -1))
    agreement = int(np.sum((iso_labels == -1) & (lof_labels == -1)))

    leaderboard = [
        {"model": "Isolation Forest", "anomalies_detected": iso_count, "rate_pct": _round((iso_count / len(df)) * 100.0, 2)},
        {"model": "Local Outlier Factor (LOF)", "anomalies_detected": lof_count, "rate_pct": _round((lof_count / len(df)) * 100.0, 2)},
        {"model": "Baseline (Z-Score > 3.0)", "anomalies_detected": z_count, "rate_pct": _round((z_count / len(df)) * 100.0, 2)},
    ]

    best_metrics = {
        "anomaly_count": iso_count,
        "anomaly_rate_pct": _round((iso_count / len(df)) * 100.0, 2),
        "lof_agreement_count": agreement,
        "contamination": contam,
    }

    model_id = _build_model_id("anomaly_detection", dataset_name)
    report = build_ml_report(
        model_id=model_id,
        task_type="anomaly_detection",
        dataset_name=dataset_name,
        target_column=None,
        best_model_name="Isolation Forest",
        preprocessing_summary={
            "rows_after_cleaning": len(df),
            "rows_dropped_missing_target": 0,
            "total_missing_before_imputation": int(X.isna().sum().sum()),
            "engineered_features": prep.fe_.engineered_features_,
        },
        feature_selection_summary={"selected_features": prep.get_feature_names_out()},
        leaderboard=leaderboard,
        best_metrics=best_metrics,
        cv_summary={"enabled": False},
        tuning_summary={"tuned": False, "n_candidates": 3, "best_params": {"contamination": contam}},
        feature_importance=[],
        diagnostics={"iso_lof_consensus": agreement},
    )

    feature_schema = _build_feature_schema(df, feat_cols)
    saved_entry = save_model_artifact(
        model_id=model_id,
        artifact={
            "model_id": model_id,
            "task_type": "anomaly_detection",
            "feature_columns": feat_cols,
            "feature_schema": feature_schema,
            "pipeline": pipe,
            "report": report,
        },
        metadata={
            "task_type": "anomaly_detection",
            "dataset_name": dataset_name,
            "best_model": "Isolation Forest",
            "feature_columns": feat_cols,
            "feature_schema": feature_schema,
            "metrics": best_metrics,
            "report": report,
        },
    )

    return {
        "success": True,
        "model_id": model_id,
        "task_type": "anomaly_detection",
        "best_model": "Isolation Forest",
        "feature_columns": feat_cols,
        "feature_schema": feature_schema,
        "metrics": best_metrics,
        "leaderboard": leaderboard,
        "flagged_records": flagged_records,
        "visualizations": {
            "pca_scatter": scatter_points,
        },
        "report": report,
        "saved_model": saved_entry,
    }
