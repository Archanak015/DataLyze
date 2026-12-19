"""
Model persistence registry & inference engine using joblib artifacts.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "saved_models"


def get_models_dir() -> Path:
    env_dir = os.getenv("DATALYZE_MODELS_DIR")
    target = Path(env_dir) if env_dir else DEFAULT_MODELS_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def _registry_path() -> Path:
    return get_models_dir() / "registry.json"


def _load_registry() -> List[Dict[str, Any]]:
    path = _registry_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_registry(entries: List[Dict[str, Any]]) -> None:
    _registry_path().write_text(json.dumps(entries, indent=2), encoding="utf-8")


def sanitize_model_id(raw_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(raw_id or "")).strip("_")
    if not cleaned:
        raise ValueError("Invalid modelId")
    return cleaned


def save_model_artifact(
    *,
    model_id: str,
    artifact: Dict[str, Any],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Persists a trained model artifact (.joblib) and updates registry.json."""
    safe_id = sanitize_model_id(model_id)
    artifact_path = get_models_dir() / f"{safe_id}.joblib"
    joblib.dump(artifact, artifact_path, compress=3)

    entry = {
        **metadata,
        "model_id": safe_id,
        "artifact_file": artifact_path.name,
        "artifact_size_bytes": artifact_path.stat().st_size,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }

    entries = [e for e in _load_registry() if e.get("model_id") != safe_id]
    entries.insert(0, entry)
    _save_registry(entries)
    return entry


def list_saved_models() -> List[Dict[str, Any]]:
    entries = _load_registry()
    models_dir = get_models_dir()
    return [
        e for e in entries
        if (models_dir / e.get("artifact_file", "")).exists()
    ]


def get_saved_model_entry(model_id: str) -> Optional[Dict[str, Any]]:
    safe_id = sanitize_model_id(model_id)
    for e in list_saved_models():
        if e.get("model_id") == safe_id:
            return e
    return None


def load_saved_model_artifact(model_id: str) -> Dict[str, Any]:
    safe_id = sanitize_model_id(model_id)
    artifact_path = get_models_dir() / f"{safe_id}.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Saved model '{safe_id}' not found.")
    return joblib.load(artifact_path)


def delete_saved_model(model_id: str) -> bool:
    safe_id = sanitize_model_id(model_id)
    entries = _load_registry()
    remaining = [e for e in entries if e.get("model_id") != safe_id]
    artifact_path = get_models_dir() / f"{safe_id}.joblib"
    existed = artifact_path.exists() or len(remaining) != len(entries)
    if artifact_path.exists():
        artifact_path.unlink()
    _save_registry(remaining)
    return existed


def _align_records_dataframe(records: List[Dict[str, Any]], feature_columns: List[str]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    for col in feature_columns:
        if col not in df.columns:
            df[col] = np.nan
    return df[feature_columns]


def predict_with_model(
    model_id: str,
    records: List[Dict[str, Any]],
    top_n: int = 5,
) -> Dict[str, Any]:
    """Runs live inference for any persisted Phase 2 model task."""
    if not records or not isinstance(records, list):
        raise ValueError("At least one input record is required for prediction.")

    bundle = load_saved_model_artifact(model_id)
    task_type = bundle["task_type"]
    feature_columns = bundle.get("feature_columns", [])

    if task_type == "recommendation":
        return recommend_from_bundle(bundle, query_record=records[0], top_n=top_n)

    if task_type == "forecasting":
        steps = int(records[0].get("horizon", top_n or 5))
        return forecast_future_from_bundle(bundle, horizon=steps)

    X_input = _align_records_dataframe(records, feature_columns)
    pipeline = bundle["pipeline"]

    if task_type == "regression":
        preds = pipeline.predict(X_input)
        results = [
            {"row_index": idx, "prediction": round(float(val), 4)}
            for idx, val in enumerate(preds)
        ]
        return {
            "success": True,
            "model_id": model_id,
            "task_type": task_type,
            "target_column": bundle.get("target_column"),
            "predictions": results,
        }

    if task_type == "classification":
        raw_preds = pipeline.predict(X_input)
        label_encoder = bundle.get("label_encoder")
        if label_encoder is not None:
            decoded_preds = label_encoder.inverse_transform(raw_preds.astype(int))
            class_labels = [str(c) for c in label_encoder.classes_]
        else:
            decoded_preds = raw_preds
            class_labels = [str(c) for c in getattr(pipeline, "classes_", [])]

        probas = None
        if hasattr(pipeline, "predict_proba"):
            try:
                probas = pipeline.predict_proba(X_input)
            except Exception:
                probas = None

        results = []
        for idx, pred in enumerate(decoded_preds):
            item: Dict[str, Any] = {
                "row_index": idx,
                "prediction": pred.item() if hasattr(pred, "item") else str(pred),
            }
            if probas is not None and len(class_labels) == probas.shape[1]:
                prob_map = {
                    cls: round(float(p), 4)
                    for cls, p in zip(class_labels, probas[idx])
                }
                item["probabilities"] = prob_map
                item["confidence"] = round(float(np.max(probas[idx])), 4)
            results.append(item)

        return {
            "success": True,
            "model_id": model_id,
            "task_type": task_type,
            "target_column": bundle.get("target_column"),
            "predictions": results,
        }

    if task_type == "clustering":
        clusters = pipeline.predict(X_input)
        cluster_names = bundle.get("cluster_labels", {})
        results = [
            {
                "row_index": idx,
                "cluster": int(c),
                "segment_label": cluster_names.get(int(c), f"Cluster {int(c)}"),
            }
            for idx, c in enumerate(clusters)
        ]
        return {
            "success": True,
            "model_id": model_id,
            "task_type": task_type,
            "predictions": results,
        }

    if task_type == "anomaly_detection":
        raw_flags = pipeline.predict(X_input)
        scores = (
            pipeline.decision_function(X_input)
            if hasattr(pipeline, "decision_function")
            else np.zeros(len(X_input))
        )
        results = [
            {
                "row_index": idx,
                "is_anomaly": bool(flag == -1),
                "label": "Anomaly" if flag == -1 else "Normal",
                "anomaly_score": round(float(-score), 4),
            }
            for idx, (flag, score) in enumerate(zip(raw_flags, scores))
        ]
        return {
            "success": True,
            "model_id": model_id,
            "task_type": task_type,
            "predictions": results,
        }

    raise ValueError(f"Unsupported persisted task type: {task_type}")


def recommend_from_bundle(
    bundle: Dict[str, Any],
    *,
    query_record: Optional[Dict[str, Any]] = None,
    item_index: Optional[int] = None,
    top_n: int = 5,
) -> Dict[str, Any]:
    """Computes cosine-similarity recommendations using a fitted recommender bundle."""
    matrix = bundle["feature_matrix"]
    catalog = bundle["catalog_records"]
    feature_columns = bundle["feature_columns"]
    preprocessor = bundle["preprocessor"]
    id_column = bundle.get("id_column")

    if query_record and "item_index" in query_record and query_record["item_index"] is not None:
        item_index = int(query_record["item_index"])

    if query_record and id_column and query_record.get(id_column) is not None and item_index is None:
        target_val = str(query_record[id_column]).strip().lower()
        for idx, row in enumerate(catalog):
            if str(row.get(id_column, "")).strip().lower() == target_val:
                item_index = idx
                break

    exclude_idx = None
    if item_index is not None and 0 <= item_index < len(catalog):
        query_vec = matrix[item_index : item_index + 1]
        exclude_idx = item_index
    else:
        aligned = _align_records_dataframe([query_record or {}], feature_columns)
        query_vec = preprocessor.transform(aligned)

    from sklearn.metrics.pairwise import cosine_similarity

    sims = cosine_similarity(query_vec, matrix)[0]
    order = np.argsort(sims)[::-1]

    recommendations = []
    for idx in order:
        if exclude_idx is not None and idx == exclude_idx:
            continue
        recommendations.append({
            "rank": len(recommendations) + 1,
            "item_index": int(idx),
            "similarity_score": round(float(sims[idx]), 4),
            "record": catalog[int(idx)],
        })
        if len(recommendations) >= max(1, int(top_n)):
            break

    return {
        "success": True,
        "model_id": bundle.get("model_id"),
        "task_type": "recommendation",
        "query_item_index": exclude_idx,
        "recommendations": recommendations,
    }


def forecast_future_from_bundle(bundle: Dict[str, Any], horizon: int = 7) -> Dict[str, Any]:
    """Generates autoregressive future steps from a persisted forecasting bundle."""
    horizon = max(1, min(int(horizon), 60))
    history_values = list(bundle["history_values"])
    last_date = pd.Timestamp(bundle["last_date"])
    freq_days = max(1, int(bundle.get("median_step_days", 1)))
    n_lags = int(bundle.get("n_lags", 3))
    forecaster = bundle["model"]
    residual_std = float(bundle.get("residual_std", 0.0))

    forecasts = []
    rolling = list(history_values)
    for step in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=freq_days * step)
        lags = [rolling[-k] for k in range(1, n_lags + 1)]
        t_idx = len(history_values) + step - 1
        row_df = pd.DataFrame(
            [{
                "t_idx": t_idx,
                "month": next_date.month,
                "dayofweek": next_date.dayofweek,
                **{f"lag_{k}": lags[k - 1] for k in range(1, n_lags + 1)},
            }]
        )
        pred = float(forecaster.predict(row_df)[0])
        rolling.append(pred)
        band = 1.96 * residual_std * np.sqrt(step)
        forecasts.append({
            "step": step,
            "date": next_date.strftime("%Y-%m-%d"),
            "predicted": round(pred, 4),
            "lower_95": round(pred - band, 4),
            "upper_95": round(pred + band, 4),
        })

    return {
        "success": True,
        "model_id": bundle.get("model_id"),
        "task_type": "forecasting",
        "target_column": bundle.get("target_column"),
        "date_column": bundle.get("date_column"),
        "horizon": horizon,
        "forecasts": forecasts,
    }
