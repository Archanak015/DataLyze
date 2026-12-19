"""
Configurable PyTorch Feed-Forward Neural Network for Tabular Regression & Classification.
Includes Early Stopping, Learning-Rate Scheduling, leak-free train/val/test preprocessing,
epoch curves, and evaluation metrics (MSE/RMSE/MAE/R2, Confusion Matrix, ROC & PR curves).
"""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

from ml.preprocessing import (
    AutoTabularPreprocessor,
    _clean_numeric_series,
    analyze_ml_dataset,
)
from .metrics import compute_classification_evaluation, compute_regression_evaluation
from .registry import save_dl_model

ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
}


class ConfigurableMLP(nn.Module):
    """Configurable Multi-Layer Perceptron with optional BatchNorm and Dropout."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layers: List[int],
        activation: str = "relu",
        dropout: float = 0.2,
        use_batch_norm: bool = True,
    ):
        super().__init__()
        act_cls = ACTIVATIONS.get(activation.lower(), nn.ReLU)
        layers: List[nn.Module] = []
        in_features = input_dim

        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(in_features, int(hidden_dim)))
            if use_batch_norm and int(hidden_dim) > 1:
                layers.append(nn.BatchNorm1d(int(hidden_dim)))
            layers.append(act_cls())
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            in_features = int(hidden_dim)

        layers.append(nn.Linear(in_features, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def _select_features(
    df: pd.DataFrame,
    target_column: str,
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


def _build_feature_schema(df: pd.DataFrame, feature_cols: List[str]) -> List[Dict[str, Any]]:
    schema = []
    for col in feature_cols:
        s = df[col]
        coerced, num_ratio = _clean_numeric_series(s)
        if num_ratio >= 0.75:
            non_null = coerced.dropna()
            default_val = round(float(non_null.median()), 4) if not non_null.empty else 0.0
            schema.append({"name": col, "type": "numeric", "default": default_val})
        else:
            non_null = s.dropna().astype(str)
            mode_val = str(non_null.mode().iloc[0]) if not non_null.empty else ""
            options = list(non_null.value_counts().head(15).index)
            schema.append({"name": col, "type": "categorical", "default": mode_val, "options": options})
    return schema


def train_tabular_nn(
    df: pd.DataFrame,
    *,
    task_type: str = "regression",
    target_column: str,
    dataset_name: str = "dataset",
    feature_columns: Optional[List[str]] = None,
    hidden_layers: Optional[List[int]] = None,
    activation: str = "relu",
    dropout: float = 0.2,
    use_batch_norm: bool = True,
    learning_rate: float = 0.005,
    epochs: int = 40,
    batch_size: int = 16,
    patience: int = 8,
    lr_scheduler: str = "reduce_on_plateau",
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Dict[str, Any]:
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    task = task_type.lower().strip()
    if task not in {"regression", "classification"}:
        raise ValueError("task_type must be 'regression' or 'classification'.")

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    profile = analyze_ml_dataset(df)
    hidden = [int(h) for h in (hidden_layers or [64, 32]) if int(h) >= 4]
    if not hidden:
        hidden = [64, 32]

    label_encoder = None
    class_labels: List[str] = []

    if task == "regression":
        y_raw, num_ratio = _clean_numeric_series(df[target_column])
        if num_ratio < 0.7:
            raise ValueError(f"Target '{target_column}' must be numeric for regression.")
        valid_mask = y_raw.notna()
        work_df = df.loc[valid_mask].copy()
        y_vals = y_raw.loc[valid_mask].to_numpy(dtype=np.float32)
        output_dim = 1
    else:
        raw_t = df[target_column]
        valid_mask = raw_t.notna() & (raw_t.astype(str).str.strip() != "")
        work_df = df.loc[valid_mask].copy()
        label_encoder = LabelEncoder()
        y_vals = label_encoder.fit_transform(work_df[target_column].astype(str).str.strip()).astype(np.int64)
        class_labels = [str(c) for c in label_encoder.classes_]
        if len(class_labels) < 2:
            raise ValueError("Classification requires at least 2 distinct target classes.")
        output_dim = len(class_labels)

    if len(work_df) < 12:
        raise ValueError("Neural network training requires at least 12 valid rows.")

    feat_cols = _select_features(work_df, target_column, feature_columns, profile)
    if not feat_cols:
        raise ValueError("No usable feature columns remain.")

    X = work_df[feat_cols].copy()
    strat_arg = y_vals if (task == "classification" and int(pd.Series(y_vals).value_counts().min()) >= 3) else None

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y_vals, test_size=min(max(float(test_size), 0.1), 0.35), stratify=strat_arg, random_state=random_state
    )

    strat_val = y_train_full if (task == "classification" and int(pd.Series(y_train_full).value_counts().min()) >= 2) else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=min(max(float(val_size), 0.1), 0.3), stratify=strat_val, random_state=random_state
    )

    # Fit preprocessor strictly on X_train
    preprocessor = AutoTabularPreprocessor(
        enable_feature_engineering=True,
        enable_feature_selection=False,
        task_type=task,
        scaling="standard",
    )
    X_train_mat = preprocessor.fit_transform(X_train, y_train).astype(np.float32)
    X_val_mat = preprocessor.transform(X_val).astype(np.float32)
    X_test_mat = preprocessor.transform(X_test).astype(np.float32)

    input_dim = X_train_mat.shape[1]
    if input_dim == 0:
        raise ValueError("Preprocessor produced 0 usable input features.")

    # Normalize target scale for stable regression training
    y_mean, y_std = 0.0, 1.0
    if task == "regression":
        y_mean = float(np.mean(y_train))
        y_std = float(np.std(y_train)) or 1.0
        y_train_t = torch.tensor(((y_train - y_mean) / y_std).reshape(-1, 1), dtype=torch.float32)
        y_val_t = torch.tensor(((y_val - y_mean) / y_std).reshape(-1, 1), dtype=torch.float32)
    else:
        y_train_t = torch.tensor(y_train, dtype=torch.long)
        y_val_t = torch.tensor(y_val, dtype=torch.long)

    X_train_t = torch.tensor(X_train_mat, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_mat, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_mat, dtype=torch.float32)

    effective_bs = max(2, min(int(batch_size), len(X_train_t)))
    drop_last_bn = use_batch_norm and len(X_train_t) > effective_bs and (len(X_train_t) % effective_bs == 1)
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=effective_bs,
        shuffle=True,
        drop_last=drop_last_bn,
    )

    model = ConfigurableMLP(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_layers=hidden,
        activation=activation,
        dropout=dropout,
        use_batch_norm=use_batch_norm and len(X_train_t) >= 8,
    )

    criterion = nn.MSELoss() if task == "regression" else nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=1e-4)

    if lr_scheduler == "cosine":
        scheduler: Any = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=max(2, int(patience) // 2))

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 1
    epochs_without_improve = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, max(3, int(epochs)) + 1):
        model.train()
        total_train_loss = 0.0
        train_correct = 0
        train_total = 0

        for xb, yb in train_loader:
            if xb.shape[0] < 2 and use_batch_norm:
                continue
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            total_train_loss += float(loss.item()) * xb.shape[0]
            train_total += xb.shape[0]
            if task == "classification":
                train_correct += int((out.argmax(dim=1) == yb).sum().item())

        avg_train_loss = total_train_loss / max(train_total, 1)

        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            val_loss = float(criterion(val_out, y_val_t).item())
            train_acc = (train_correct / max(train_total, 1)) if task == "classification" else None
            val_acc = (float((val_out.argmax(dim=1) == y_val_t).float().mean().item())) if task == "classification" else None

        if lr_scheduler == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_loss)

        current_lr = float(optimizer.param_groups[0]["lr"])
        history.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 5),
            "val_loss": round(val_loss, 5),
            "train_accuracy": round(train_acc, 4) if train_acc is not None else None,
            "val_accuracy": round(val_acc, 4) if val_acc is not None else None,
            "lr": round(current_lr, 6),
        })

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= max(2, int(patience)):
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        test_out = model(X_test_t)
        if task == "regression":
            y_pred_test = (test_out.numpy().reshape(-1) * y_std) + y_mean
            eval_bundle = compute_regression_evaluation(y_test, y_pred_test)
        else:
            probs = torch.softmax(test_out, dim=1).numpy()
            y_pred_test = np.argmax(probs, axis=1)
            eval_bundle = compute_classification_evaluation(y_test, y_pred_test, probs, class_labels)

    slug = "".join(ch if ch.isalnum() else "_" for ch in dataset_name.lower()).strip("_")[:20] or "dataset"
    model_family = f"nn_{task}_{slug}"
    model_id = f"dl_{model_family}_{int(time.time() * 1000)}"
    feature_schema = _build_feature_schema(work_df, feat_cols)

    checkpoint_config = {
        "architecture": "ConfigurableMLP",
        "task_type": task,
        "input_dim": int(input_dim),
        "output_dim": int(output_dim),
        "hidden_layers": hidden,
        "activation": activation,
        "dropout": float(dropout),
        "use_batch_norm": bool(use_batch_norm and len(X_train_t) >= 8),
        "y_mean": y_mean,
        "y_std": y_std,
        "class_labels": class_labels,
        "feature_columns": feat_cols,
        "target_column": target_column,
    }

    training_summary = {
        "epochs_configured": int(epochs),
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "early_stopped": len(history) < int(epochs),
        "best_val_loss": round(best_val_loss, 5),
        "lr_scheduler": lr_scheduler,
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
    }

    saved_entry = save_dl_model(
        model_id=model_id,
        model_family=model_family,
        state_dict=best_state,
        checkpoint_config=checkpoint_config,
        preprocessor=preprocessor,
        metadata={
            "module": "tabular_nn",
            "task_type": f"nn_{task}",
            "dataset_name": dataset_name,
            "target_column": target_column,
            "architecture": f"MLP {hidden} ({activation})",
            "feature_columns": feat_cols,
            "feature_schema": feature_schema,
            "class_labels": class_labels,
            "metrics": eval_bundle["metrics"],
            "training_summary": training_summary,
            "history": history,
        },
    )

    return {
        "success": True,
        "model_id": model_id,
        "version": saved_entry["version_label"],
        "module": "tabular_nn",
        "task_type": f"nn_{task}",
        "architecture": f"ConfigurableMLP {hidden} ({activation})",
        "target_column": target_column,
        "feature_columns": feat_cols,
        "feature_schema": feature_schema,
        "class_labels": class_labels,
        "metrics": eval_bundle["metrics"],
        "training_summary": training_summary,
        "history": history,
        "visualizations": {
            "training_curves": history,
            **{k: v for k, v in eval_bundle.items() if k != "metrics"},
        },
        "saved_model": saved_entry,
    }


def predict_tabular_nn(bundle: Dict[str, Any], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    cfg = bundle["config"]
    preprocessor = bundle["preprocessor"]
    if preprocessor is None:
        raise RuntimeError("Missing preprocessor sidecar for tabular neural network.")

    feat_cols = cfg["feature_columns"]
    df_in = pd.DataFrame(records)
    for col in feat_cols:
        if col not in df_in.columns:
            df_in[col] = np.nan
    df_in = df_in[feat_cols]

    X_mat = preprocessor.transform(df_in).astype(np.float32)
    model = ConfigurableMLP(
        input_dim=cfg["input_dim"],
        output_dim=cfg["output_dim"],
        hidden_layers=cfg["hidden_layers"],
        activation=cfg["activation"],
        dropout=cfg["dropout"],
        use_batch_norm=cfg["use_batch_norm"],
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    with torch.no_grad():
        out = model(torch.tensor(X_mat, dtype=torch.float32))
        if cfg["task_type"] == "regression":
            preds = (out.numpy().reshape(-1) * cfg["y_std"]) + cfg["y_mean"]
            return {
                "success": True,
                "model_id": bundle["entry"]["model_id"],
                "task_type": "nn_regression",
                "predictions": [
                    {"row_index": i, "prediction": round(float(v), 4)}
                    for i, v in enumerate(preds)
                ],
            }

        probs = torch.softmax(out, dim=1).numpy()
        labels = cfg["class_labels"]
        results = []
        for i in range(len(probs)):
            top_idx = int(np.argmax(probs[i]))
            results.append({
                "row_index": i,
                "prediction": labels[top_idx],
                "confidence": round(float(probs[i, top_idx]), 4),
                "probabilities": {lbl: round(float(p), 4) for lbl, p in zip(labels, probs[i])},
            })
        return {
            "success": True,
            "model_id": bundle["entry"]["model_id"],
            "task_type": "nn_classification",
            "predictions": results,
        }
