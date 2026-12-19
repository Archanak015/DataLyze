"""
Explainable AI (XAI) Engine:
- Monte-Carlo Coalition Shapley (SHAP) Local & Global Feature Attributions
- Kernel-Weighted Ridge Surrogate (LIME) Explanations with local R^2 fidelity
- Counterfactual / Sensitivity Suggestions
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge

from .experiments import log_experiment_run


def _default_xai_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"spend": 4200, "visits": 185, "conversions": 24, "discount_pct": 5, "revenue": 18400},
        {"spend": 1800, "visits": 110, "conversions": 9, "discount_pct": 12, "revenue": 5900},
        {"spend": 3100, "visits": 150, "conversions": 17, "discount_pct": 8, "revenue": 12900},
        {"spend": 5000, "visits": 220, "conversions": 31, "discount_pct": 4, "revenue": 24200},
        {"spend": 1500, "visits": 95, "conversions": 7, "discount_pct": 15, "revenue": 4800},
        {"spend": 3400, "visits": 162, "conversions": 19, "discount_pct": 7, "revenue": 14100},
        {"spend": 4600, "visits": 205, "conversions": 28, "discount_pct": 5, "revenue": 21500},
        {"spend": 2100, "visits": 125, "conversions": 11, "discount_pct": 10, "revenue": 7300},
        {"spend": 5400, "visits": 240, "conversions": 35, "discount_pct": 3, "revenue": 27900},
        {"spend": 1200, "visits": 80, "conversions": 5, "discount_pct": 18, "revenue": 3900},
        {"spend": 3700, "visits": 175, "conversions": 21, "discount_pct": 6, "revenue": 15800},
        {"spend": 6100, "visits": 268, "conversions": 39, "discount_pct": 2, "revenue": 31200},
    ])


def _compute_shapley_local(
    predict_fn,
    X: np.ndarray,
    instance: np.ndarray,
    n_samples: int = 48,
) -> np.ndarray:
    """Computes Monte-Carlo coalition Shapley attributions for every feature in `instance`."""
    n_features = X.shape[1]
    rng = np.random.default_rng(42)
    phi = np.zeros(n_features, dtype=float)
    n_rows = X.shape[0]

    for _ in range(n_samples):
        perm = rng.permutation(n_features)
        bg = X[rng.integers(0, n_rows)].copy()
        prev_pred = float(predict_fn(bg.reshape(1, -1))[0])
        current = bg.copy()
        for feat_idx in perm:
            current[feat_idx] = instance[feat_idx]
            next_pred = float(predict_fn(current.reshape(1, -1))[0])
            phi[feat_idx] += next_pred - prev_pred
            prev_pred = next_pred

    return phi / float(n_samples)


def _compute_lime_local(
    predict_fn,
    X: np.ndarray,
    instance: np.ndarray,
    n_perturb: int = 200,
) -> Dict[str, Any]:
    """Computes LIME exponential-kernel local linear surrogate weights & R^2 fidelity."""
    rng = np.random.default_rng(7)
    stds = np.maximum(np.std(X, axis=0), 1e-6)
    noise = rng.normal(0.0, 0.35, size=(n_perturb, X.shape[1])) * stds
    perturbed = instance.reshape(1, -1) + noise
    perturbed[0] = instance.copy()

    preds = np.asarray(predict_fn(perturbed), dtype=float)
    scaled_dist = np.linalg.norm((perturbed - instance.reshape(1, -1)) / stds, axis=1)
    kernel_width = max(0.75 * np.sqrt(X.shape[1]), 1.0)
    weights = np.exp(-(scaled_dist ** 2) / (2.0 * (kernel_width ** 2)))

    # Fit surrogate on standardized deltas around instance
    X_delta = (perturbed - instance.reshape(1, -1)) / stds
    surrogate = Ridge(alpha=1.0)
    surrogate.fit(X_delta, preds, sample_weight=weights)
    fidelity = float(surrogate.score(X_delta, preds, sample_weight=weights))

    return {
        "weights": surrogate.coef_.tolist(),
        "intercept": round(float(surrogate.intercept_), 4),
        "local_fidelity_r2": round(max(0.0, min(1.0, fidelity)), 4),
    }


def explain_model_predictions(
    *,
    rows: Optional[List[Dict[str, Any]]] = None,
    target_column: Optional[str] = None,
    row_index: int = 0,
    dataset_name: str = "xai_dataset",
    log_experiment: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    df = pd.DataFrame(rows) if (rows and len(rows) >= 6) else _default_xai_df()
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        # Coerce numeric strings cleanly
        for c in df.columns:
            coerced = pd.to_numeric(df[c], errors="coerce")
            if coerced.notna().mean() >= 0.8:
                df[c] = coerced
                numeric_cols.append(c)

    if len(numeric_cols) < 2:
        raise ValueError("Explainable AI requires at least 2 numeric feature/target columns.")

    target = target_column if (target_column in df.columns) else numeric_cols[-1]
    feature_cols = [c for c in numeric_cols if c != target][:8]
    work_df = df[feature_cols + [target]].dropna()
    if len(work_df) < 5:
        raise ValueError("Not enough complete rows for SHAP/LIME analysis.")

    X = work_df[feature_cols].to_numpy(dtype=float)
    y = work_df[target].to_numpy(dtype=float)
    is_clf = len(np.unique(y)) <= 4 and np.all(np.equal(np.mod(y, 1), 0))

    if is_clf:
        model = RandomForestClassifier(n_estimators=40, max_depth=5, random_state=42)
        model.fit(X, y)
        predict_fn = lambda arr: model.predict_proba(arr)[:, -1]
    else:
        model = RandomForestRegressor(n_estimators=40, max_depth=5, random_state=42)
        model.fit(X, y)
        predict_fn = model.predict

    safe_idx = max(0, min(int(row_index), len(X) - 1))
    instance = X[safe_idx]
    base_value = round(float(np.mean(predict_fn(X))), 4)
    prediction = round(float(predict_fn(instance.reshape(1, -1))[0]), 4)

    local_shap = _compute_shapley_local(predict_fn, X, instance, n_samples=48)
    # Global SHAP across up to 8 representative rows
    global_abs = np.zeros(len(feature_cols), dtype=float)
    sample_indices = np.linspace(0, len(X) - 1, num=min(8, len(X)), dtype=int)
    for si in sample_indices:
        global_abs += np.abs(_compute_shapley_local(predict_fn, X, X[si], n_samples=20))
    global_abs /= max(len(sample_indices), 1)

    lime_res = _compute_lime_local(predict_fn, X, instance, n_perturb=180)

    shap_local_list = []
    lime_local_list = []
    global_list = []
    for idx, fname in enumerate(feature_cols):
        val = round(float(instance[idx]), 4)
        s_val = round(float(local_shap[idx]), 4)
        l_w = round(float(lime_res["weights"][idx]), 4)
        g_val = round(float(global_abs[idx]), 4)
        shap_local_list.append({
            "feature": fname,
            "feature_value": val,
            "shap_value": s_val,
            "direction": "positive" if s_val >= 0 else "negative",
        })
        lime_local_list.append({
            "feature": fname,
            "feature_value": val,
            "lime_weight": l_w,
            "rule": f"{fname} = {val} ({'+' if l_w >= 0 else ''}{l_w} impact)",
        })
        global_list.append({"feature": fname, "mean_abs_shap": g_val})

    shap_local_list.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
    lime_local_list.sort(key=lambda x: abs(x["lime_weight"]), reverse=True)
    global_list.sort(key=lambda x: x["mean_abs_shap"], reverse=True)

    # Counterfactual: perturb top positive driver +15%
    top_feat = shap_local_list[0]["feature"]
    top_idx = feature_cols.index(top_feat)
    cf_instance = instance.copy()
    cf_instance[top_idx] = cf_instance[top_idx] * 1.15 if cf_instance[top_idx] != 0 else 1.0
    cf_pred = round(float(predict_fn(cf_instance.reshape(1, -1))[0]), 4)
    counterfactual = (
        f"Increasing `{top_feat}` by 15% (from {round(float(instance[top_idx]), 2)} to {round(float(cf_instance[top_idx]), 2)}) "
        f"shifts predicted `{target}` from `{prediction}` to `{cf_pred}`."
    )

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if log_experiment:
        log_experiment_run(
            experiment_name=f"XAI SHAP/LIME: {dataset_name} ({target})",
            run_type="xai",
            params={"target": target, "row_index": safe_idx, "features": len(feature_cols)},
            metrics={"local_fidelity_r2": lime_res["local_fidelity_r2"], "prediction": prediction},
            duration_ms=duration_ms,
        )

    return {
        "success": True,
        "dataset_name": dataset_name,
        "target_column": target,
        "row_index": safe_idx,
        "base_value": base_value,
        "prediction": prediction,
        "shap_local": shap_local_list,
        "shap_global": global_list,
        "lime_explanation": {
            "weights": lime_local_list,
            "local_fidelity_r2": lime_res["local_fidelity_r2"],
            "intercept": lime_res["intercept"],
        },
        "counterfactual_suggestion": counterfactual,
        "duration_ms": duration_ms,
    }
