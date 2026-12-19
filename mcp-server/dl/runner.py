"""
CLI runner for Phase 3 Deep Learning Engine.
Invoked by Node.js dlService and MCP tools via temp JSON payload files.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

MCP_ROOT = Path(__file__).resolve().parent.parent
if str(MCP_ROOT) not in sys.path:
    sys.path.insert(0, str(MCP_ROOT))

import server  # noqa: E402
from dl.registry import (  # noqa: E402
    delete_dl_model,
    get_dl_model_entry,
    list_dl_models,
    load_dl_model_bundle,
)
from dl.tabular_nn import predict_tabular_nn, train_tabular_nn  # noqa: E402
from dl.text_nlp import predict_text_model, score_sentiment_batch, train_text_classifier  # noqa: E402
from dl.transformers_hub import (  # noqa: E402
    extract_transformer_features,
    predict_transformer_model,
    train_transformer_classifier,
)
from dl.vision_cnn import predict_image_model, train_image_classifier  # noqa: E402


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


def execute_dl_action(action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = payload or {}

    if action == "train":
        mode = str(payload.get("taskType", "nn_regression")).strip().lower()
        dataset_name = payload.get("datasetName") or "dataset"

        if mode in {"nn_regression", "nn_classification"}:
            df = _load_df_from_payload(payload)
            return train_tabular_nn(
                df,
                task_type="regression" if mode == "nn_regression" else "classification",
                target_column=payload.get("targetColumn"),
                dataset_name=dataset_name,
                feature_columns=payload.get("featureColumns") or None,
                hidden_layers=payload.get("hiddenLayers") or [64, 32],
                activation=payload.get("activation", "relu"),
                dropout=float(payload.get("dropout", 0.2)),
                use_batch_norm=bool(payload.get("useBatchNorm", True)),
                learning_rate=float(payload.get("learningRate", 0.005)),
                epochs=int(payload.get("epochs", 40)),
                batch_size=int(payload.get("batchSize", 16)),
                patience=int(payload.get("patience", 8)),
                lr_scheduler=payload.get("lrScheduler", "reduce_on_plateau"),
            )

        if mode in {"text_classification", "sentiment_analysis"}:
            df = _load_df_from_payload(payload)
            return train_text_classifier(
                df,
                text_column=payload.get("textColumn"),
                target_column=payload.get("targetColumn"),
                dataset_name=dataset_name,
                mode="sentiment" if mode == "sentiment_analysis" else "text_classification",
                embed_dim=int(payload.get("embedDim", 64)),
                hidden_dim=int(payload.get("hiddenDim", 48)),
                max_seq_len=int(payload.get("maxSeqLen", 64)),
                dropout=float(payload.get("dropout", 0.25)),
                learning_rate=float(payload.get("learningRate", 0.004)),
                epochs=int(payload.get("epochs", 25)),
                batch_size=int(payload.get("batchSize", 16)),
                patience=int(payload.get("patience", 6)),
            )

        if mode == "image_classification":
            return train_image_classifier(
                image_dir=payload.get("imageDir"),
                dataset_name=dataset_name,
                architecture=payload.get("architecture", "simple_cnn"),
                pretrained=bool(payload.get("pretrained", False)),
                freeze_backbone=bool(payload.get("freezeBackbone", False)),
                augment=bool(payload.get("augment", True)),
                image_size=int(payload.get("imageSize", 64)),
                epochs=int(payload.get("epochs", 8)),
                batch_size=int(payload.get("batchSize", 12)),
                learning_rate=float(payload.get("learningRate", 0.002)),
                patience=int(payload.get("patience", 4)),
            )

        if mode == "transformer_classification":
            df = _load_df_from_payload(payload)
            return train_transformer_classifier(
                df,
                text_column=payload.get("textColumn"),
                target_column=payload.get("targetColumn"),
                dataset_name=dataset_name,
                model_name=payload.get("modelName", "local-distilbert"),
                max_seq_len=int(payload.get("maxSeqLen", 64)),
                epochs=int(payload.get("epochs", 10)),
                batch_size=int(payload.get("batchSize", 8)),
                learning_rate=float(payload.get("learningRate", 0.001)),
                patience=int(payload.get("patience", 4)),
            )

        raise ValueError(f"Unsupported Deep Learning taskType: {mode}")

    if action == "predict":
        model_id = payload.get("modelId")
        bundle = load_dl_model_bundle(model_id)
        module = bundle["entry"].get("module")

        if module == "tabular_nn":
            records = payload.get("records") or ([payload["record"]] if payload.get("record") else [])
            if not records:
                raise ValueError("Provide record or records array for prediction.")
            return predict_tabular_nn(bundle, records)

        if module == "text_nlp":
            texts = payload.get("texts") or ([payload["text"]] if payload.get("text") else [])
            if not texts and isinstance(payload.get("records"), list):
                text_col = bundle["config"]["text_column"]
                texts = [str(r.get(text_col, "")) for r in payload["records"]]
            if not texts:
                raise ValueError("Provide text or texts array for NLP inference.")
            return predict_text_model(bundle, texts)

        if module == "transformers_hub":
            texts = payload.get("texts") or ([payload["text"]] if payload.get("text") else [])
            if not texts and isinstance(payload.get("records"), list):
                text_col = bundle["config"]["text_column"]
                texts = [str(r.get(text_col, "")) for r in payload["records"]]
            if not texts:
                raise ValueError("Provide text or texts array for Transformer inference.")
            return predict_transformer_model(bundle, texts)

        if module == "vision_cnn":
            return predict_image_model(
                bundle,
                image_base64=payload.get("imageBase64"),
                image_path=payload.get("imagePath"),
            )

        raise ValueError(f"Unsupported DL module: {module}")

    if action == "sentiment_batch":
        texts: List[str] = payload.get("texts") or ([payload["text"]] if payload.get("text") else [])
        mode = str(payload.get("mode", "multiclass")).lower()
        return score_sentiment_batch(texts, mode=mode)

    if action == "extract_features":
        texts: List[str] = payload.get("texts") or ([payload["text"]] if payload.get("text") else [])
        return extract_transformer_features(
            texts,
            model_name=payload.get("modelName", "local-distilbert"),
            max_len=int(payload.get("maxSeqLen", 64)),
        )

    if action == "evaluate":
        entry = get_dl_model_entry(payload.get("modelId"))
        if not entry:
            raise FileNotFoundError(f"Deep Learning model '{payload.get('modelId')}' not found.")
        return {
            "success": True,
            "model_id": entry["model_id"],
            "version": entry.get("version_label"),
            "architecture": entry.get("architecture"),
            "task_type": entry.get("task_type"),
            "metrics": entry.get("metrics"),
            "training_summary": entry.get("training_summary"),
            "history": entry.get("history", []),
        }

    if action == "list_models":
        return {"success": True, "models": list_dl_models()}

    if action == "get_model":
        entry = get_dl_model_entry(payload.get("modelId"))
        if not entry:
            raise FileNotFoundError(f"Deep Learning model '{payload.get('modelId')}' not found.")
        return {"success": True, "model": entry}

    if action == "delete_model":
        deleted = delete_dl_model(payload.get("modelId"))
        return {"success": deleted, "deleted": deleted}

    raise ValueError(f"Unknown DL runner action: {action}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if len(sys.argv) < 2:
        print(json.dumps({"success": False, "error": "DL runner action required"}))
        return 1

    action = sys.argv[1]
    payload: Dict[str, Any] = {}
    if len(sys.argv) >= 3 and sys.argv[2] and os.path.exists(sys.argv[2]):
        with open(sys.argv[2], "r", encoding="utf-8") as f:
            payload = json.load(f)

    try:
        result = execute_dl_action(action, payload)
        print(json.dumps(_sanitize_json(result), ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
