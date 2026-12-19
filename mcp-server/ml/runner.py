"""
CLI runner for Phase 2 Machine Learning Engine, invoked by Node.js backend services
and MCP tools. Reads JSON requests from a file path so large payloads are handled safely.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

# Ensure mcp-server root is importable
MCP_ROOT = Path(__file__).resolve().parent.parent
if str(MCP_ROOT) not in sys.path:
    sys.path.insert(0, str(MCP_ROOT))

import server  # noqa: E402
from ml.pipelines import (  # noqa: E402
    train_anomaly_detection,
    train_classification,
    train_clustering,
    train_forecasting,
    train_recommendation,
    train_regression,
)
from ml.preprocessing import analyze_ml_dataset  # noqa: E402
from ml.registry import (  # noqa: E402
    delete_saved_model,
    get_saved_model_entry,
    list_saved_models,
    load_saved_model_artifact,
    predict_with_model,
    recommend_from_bundle,
)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "item"):
        return _sanitize_json(obj.item())
    return obj


def _load_df_from_payload(payload: Dict[str, Any]) -> pd.DataFrame:
    rows = payload.get("rows")
    if isinstance(rows, list) and len(rows) > 0:
        return pd.DataFrame(rows)

    dataset_id = payload.get("datasetId")
    collection_name = payload.get("collectionName")
    if dataset_id or collection_name:
        try:
            from agents.copilot_engine import _load_dataframe_from_mongodb
            mongo_df, _ = _load_dataframe_from_mongodb(dataset_id, collection_name)
            if mongo_df is not None and not mongo_df.empty:
                return mongo_df
        except Exception:
            pass

    file_path = payload.get("filePath")
    if file_path and os.path.exists(file_path):
        return server.load_dataset(file_path)

    raise ValueError("No dataset rows, MongoDB datasetId, or valid filePath supplied.")


def execute_action(action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = payload or {}

    if action == "preview":
        df = _load_df_from_payload(payload)
        return {"success": True, "profile": analyze_ml_dataset(df)}

    if action == "train":
        task = str(payload.get("taskType", "regression")).strip().lower()
        df = _load_df_from_payload(payload)
        dataset_name = payload.get("datasetName") or "dataset"
        feature_columns = payload.get("featureColumns") or None
        scaling = payload.get("scaling", "standard")
        enable_fe = bool(payload.get("enableFeatureEngineering", True))
        enable_fs = bool(payload.get("enableFeatureSelection", False))
        enable_tuning = bool(payload.get("enableTuning", True))

        if task == "regression":
            return train_regression(
                df,
                target_column=payload.get("targetColumn"),
                dataset_name=dataset_name,
                feature_columns=feature_columns,
                test_size=float(payload.get("testSize", 0.2)),
                cv_folds=int(payload.get("cvFolds", 5)),
                enable_tuning=enable_tuning,
                enable_feature_engineering=enable_fe,
                enable_feature_selection=enable_fs,
                scaling=scaling,
            )

        if task == "classification":
            return train_classification(
                df,
                target_column=payload.get("targetColumn"),
                dataset_name=dataset_name,
                feature_columns=feature_columns,
                test_size=float(payload.get("testSize", 0.2)),
                cv_folds=int(payload.get("cvFolds", 5)),
                enable_tuning=enable_tuning,
                enable_feature_engineering=enable_fe,
                enable_feature_selection=enable_fs,
                scaling=scaling,
            )

        if task in {"clustering", "segmentation", "customer_segmentation"}:
            return train_clustering(
                df,
                dataset_name=dataset_name,
                feature_columns=feature_columns,
                n_clusters=payload.get("nClusters"),
                enable_feature_engineering=enable_fe,
                scaling=scaling,
            )

        if task in {"recommendation", "recommender"}:
            return train_recommendation(
                df,
                dataset_name=dataset_name,
                feature_columns=feature_columns,
                id_column=payload.get("idColumn"),
                top_n=int(payload.get("topN", 5)),
                scaling=scaling,
            )

        if task in {"forecasting", "time_series", "timeseries"}:
            return train_forecasting(
                df,
                date_column=payload.get("dateColumn"),
                target_column=payload.get("targetColumn"),
                dataset_name=dataset_name,
                horizon=int(payload.get("horizon", 7)),
            )

        if task in {"anomaly", "anomaly_detection"}:
            return train_anomaly_detection(
                df,
                dataset_name=dataset_name,
                feature_columns=feature_columns,
                contamination=float(payload.get("contamination", 0.08)),
                enable_feature_engineering=enable_fe,
                scaling=payload.get("scaling", "robust"),
            )

        raise ValueError(f"Unsupported ML task type: {task}")

    if action == "predict":
        model_id = payload.get("modelId")
        records = payload.get("records")
        if not records and isinstance(payload.get("record"), dict):
            records = [payload["record"]]
        return predict_with_model(
            model_id=model_id,
            records=records or [],
            top_n=int(payload.get("topN", 5)),
        )

    if action == "recommend":
        bundle = load_saved_model_artifact(payload.get("modelId"))
        return recommend_from_bundle(
            bundle,
            query_record=payload.get("record"),
            item_index=payload.get("itemIndex"),
            top_n=int(payload.get("topN", 5)),
        )

    if action == "list_models":
        return {"success": True, "models": list_saved_models()}

    if action == "get_model":
        entry = get_saved_model_entry(payload.get("modelId"))
        if not entry:
            raise FileNotFoundError(f"Model '{payload.get('modelId')}' not found.")
        return {"success": True, "model": entry}

    if action == "delete_model":
        deleted = delete_saved_model(payload.get("modelId"))
        return {"success": deleted, "deleted": deleted}

    raise ValueError(f"Unknown ML runner action: {action}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if len(sys.argv) < 2:
        print(json.dumps({"success": False, "error": "ML runner action required"}))
        return 1

    action = sys.argv[1]
    payload: Dict[str, Any] = {}
    if len(sys.argv) >= 3 and sys.argv[2] and os.path.exists(sys.argv[2]):
        with open(sys.argv[2], "r", encoding="utf-8") as f:
            payload = json.load(f)

    try:
        result = execute_action(action, payload)
        print(json.dumps(_sanitize_json(result), ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
