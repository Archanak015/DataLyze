"""
Hugging Face Transformers Engine:
- Sequence Classification Fine-Tuning (AutoModelForSequenceClassification / DistilBertForSequenceClassification)
- Feature Extraction (pooled hidden-state embeddings)
- Inference Pipeline (single & batch classification with confidence probabilities)
Supports both Hugging Face Hub models (when cached/online) and a compact local
DistilBertConfig architecture for fast CPU/offline fine-tuning.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DistilBertConfig,
    DistilBertForSequenceClassification,
    DistilBertModel,
)

from .metrics import compute_classification_evaluation
from .registry import save_dl_model
from .text_nlp import build_vocab, encode_texts


def _resolve_transformer_backend(
    model_name: str,
    num_labels: int,
    vocab: Dict[str, int],
    *,
    for_classification: bool = True,
) -> Tuple[Any, Optional[Any], str]:
    """
    Loads a Hugging Face Hub model + tokenizer when available locally/online,
    or initializes a compact Hugging Face DistilBertConfig model for offline/CPU runs.
    """
    requested = (model_name or "local-distilbert").strip()
    if requested != "local-distilbert":
        try:
            tokenizer = AutoTokenizer.from_pretrained(requested, local_files_only=False)
            if for_classification:
                model = AutoModelForSequenceClassification.from_pretrained(
                    requested, num_labels=num_labels, ignore_mismatched_sizes=True
                )
            else:
                model = AutoModel.from_pretrained(requested)
            return model, tokenizer, requested
        except Exception:
            pass

    cfg = DistilBertConfig(
        vocab_size=max(len(vocab), 32),
        dim=64,
        n_layers=2,
        n_heads=4,
        hidden_dim=128,
        max_position_embeddings=128,
        num_labels=num_labels,
        pad_token_id=0,
    )
    model = DistilBertForSequenceClassification(cfg) if for_classification else DistilBertModel(cfg)
    return model, None, f"DistilBertConfig ({requested})"


def _encode_batch_inputs(
    texts: List[str],
    tokenizer: Optional[Any],
    vocab: Optional[Dict[str, int]],
    max_len: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if tokenizer is not None:
        enc = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        return enc["input_ids"], enc["attention_mask"]

    ids = encode_texts(texts, vocab or {"<PAD>": 0, "<UNK>": 1}, max_len=max_len)
    input_ids = torch.tensor(ids, dtype=torch.long)
    attention_mask = (input_ids != 0).long()
    return input_ids, attention_mask


def extract_transformer_features(
    texts: List[str],
    *,
    model_name: str = "local-distilbert",
    max_len: int = 64,
) -> Dict[str, Any]:
    if not texts:
        raise ValueError("Provide at least one text for transformer feature extraction.")

    vocab = build_vocab(texts, max_vocab_size=4000)
    model, tokenizer, resolved_name = _resolve_transformer_backend(
        model_name, num_labels=2, vocab=vocab, for_classification=False
    )
    model.eval()

    input_ids, attention_mask = _encode_batch_inputs(texts, tokenizer, vocab, max_len=int(max_len))
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1.0)
        vecs = pooled.numpy()

    sim_matrix = cosine_similarity(vecs).round(4).tolist()
    return {
        "success": True,
        "model_name": resolved_name,
        "count": len(texts),
        "embedding_dim": int(vecs.shape[1]),
        "embeddings_preview": [
            {
                "index": i,
                "text": texts[i][:80],
                "norm": round(float(np.linalg.norm(vecs[i])), 4),
                "vector_head": [round(float(x), 4) for x in vecs[i][:8]],
            }
            for i in range(len(texts))
        ],
        "cosine_similarity_matrix": sim_matrix,
    }


def train_transformer_classifier(
    df: pd.DataFrame,
    *,
    text_column: str,
    target_column: str,
    dataset_name: str = "transformer_dataset",
    model_name: str = "local-distilbert",
    max_seq_len: int = 64,
    epochs: int = 10,
    batch_size: int = 8,
    learning_rate: float = 0.001,
    patience: int = 4,
    random_state: int = 42,
) -> Dict[str, Any]:
    if text_column not in df.columns or target_column not in df.columns:
        raise ValueError("Both text_column and target_column must exist in dataset.")

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    work = df[[text_column, target_column]].dropna().copy()
    work[text_column] = work[text_column].astype(str).str.strip()
    work[target_column] = work[target_column].astype(str).str.strip()
    work = work[(work[text_column] != "") & (work[target_column] != "")]

    if len(work) < 12:
        raise ValueError("Transformer fine-tuning requires at least 12 labeled text records.")

    le = LabelEncoder()
    y_all = le.fit_transform(work[target_column]).astype(np.int64)
    class_labels = [str(c) for c in le.classes_]
    if len(class_labels) < 2:
        raise ValueError("Target column must contain at least 2 classes.")

    texts = work[text_column].tolist()
    strat_arg = y_all if int(pd.Series(y_all).value_counts().min()) >= 3 else None
    X_tr_full, X_test, y_tr_full, y_test = train_test_split(
        texts, y_all, test_size=0.2, stratify=strat_arg, random_state=random_state
    )
    strat_val = y_tr_full if int(pd.Series(y_tr_full).value_counts().min()) >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr_full, y_tr_full, test_size=0.18, stratify=strat_val, random_state=random_state
    )

    vocab = build_vocab(X_train, max_vocab_size=5000)
    model, tokenizer, resolved_name = _resolve_transformer_backend(
        model_name, num_labels=len(class_labels), vocab=vocab, for_classification=True
    )

    tr_ids, tr_mask = _encode_batch_inputs(X_train, tokenizer, vocab, max_len=int(max_seq_len))
    val_ids, val_mask = _encode_batch_inputs(X_val, tokenizer, vocab, max_len=int(max_seq_len))
    te_ids, te_mask = _encode_batch_inputs(X_test, tokenizer, vocab, max_len=int(max_seq_len))

    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(tr_ids, tr_mask, y_train_t),
        batch_size=max(2, min(int(batch_size), len(tr_ids))),
        shuffle=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 1
    no_improve = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, max(2, int(epochs)) + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for b_ids, b_mask, b_y in train_loader:
            optimizer.zero_grad()
            out = model(input_ids=b_ids, attention_mask=b_mask)
            loss = criterion(out.logits, b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_loss += float(loss.item()) * b_ids.shape[0]
            tr_correct += int((out.logits.argmax(dim=1) == b_y).sum().item())
            tr_total += b_ids.shape[0]

        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_out = model(input_ids=val_ids, attention_mask=val_mask)
            val_loss = float(criterion(val_out.logits, y_val_t).item())
            val_acc = float((val_out.logits.argmax(dim=1) == y_val_t).float().mean().item())

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss / max(tr_total, 1), 5),
            "val_loss": round(val_loss, 5),
            "train_accuracy": round(tr_correct / max(tr_total, 1), 4),
            "val_accuracy": round(val_acc, 4),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
        })

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= max(2, int(patience)):
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(input_ids=te_ids, attention_mask=te_mask).logits
        probs = torch.softmax(logits, dim=1).numpy()
        y_pred = np.argmax(probs, axis=1)

    eval_bundle = compute_classification_evaluation(y_test, y_pred, probs, class_labels)

    slug = "".join(ch if ch.isalnum() else "_" for ch in dataset_name.lower()).strip("_")[:20] or "hf"
    model_family = f"transformer_{slug}"
    model_id = f"dl_{model_family}_{int(time.time() * 1000)}"

    checkpoint_config = {
        "architecture": "HuggingFaceTransformer",
        "task_type": "transformer_classification",
        "model_name": model_name,
        "resolved_name": resolved_name,
        "uses_hf_tokenizer": tokenizer is not None,
        "vocab": vocab if tokenizer is None else None,
        "max_seq_len": int(max_seq_len),
        "class_labels": class_labels,
        "text_column": text_column,
        "target_column": target_column,
    }

    training_summary = {
        "epochs_configured": int(epochs),
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "early_stopped": len(history) < int(epochs),
        "best_val_loss": round(best_val_loss, 5),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
    }

    feature_schema = [
        {"name": text_column, "type": "text", "default": X_test[0] if X_test else "Sample input text"}
    ]

    saved_entry = save_dl_model(
        model_id=model_id,
        model_family=model_family,
        state_dict=best_state,
        checkpoint_config=checkpoint_config,
        metadata={
            "module": "transformers_hub",
            "task_type": "transformer_classification",
            "dataset_name": dataset_name,
            "text_column": text_column,
            "target_column": target_column,
            "architecture": resolved_name,
            "feature_columns": [text_column],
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
        "module": "transformers_hub",
        "task_type": "transformer_classification",
        "architecture": resolved_name,
        "text_column": text_column,
        "target_column": target_column,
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


def predict_transformer_model(bundle: Dict[str, Any], texts: List[str]) -> Dict[str, Any]:
    cfg = bundle["config"]
    labels = cfg["class_labels"]
    vocab = cfg.get("vocab") or {"<PAD>": 0, "<UNK>": 1}

    model, tokenizer, _ = _resolve_transformer_backend(
        cfg.get("model_name", "local-distilbert"),
        num_labels=len(labels),
        vocab=vocab,
        for_classification=True,
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    ids, mask = _encode_batch_inputs(texts, tokenizer, vocab, max_len=int(cfg.get("max_seq_len", 64)))
    with torch.no_grad():
        probs = torch.softmax(model(input_ids=ids, attention_mask=mask).logits, dim=1).numpy()

    predictions = []
    for idx, text in enumerate(texts):
        top_idx = int(np.argmax(probs[idx]))
        predictions.append({
            "row_index": idx,
            "text": text,
            "prediction": labels[top_idx],
            "confidence": round(float(probs[idx, top_idx]), 4),
            "probabilities": {lbl: round(float(p), 4) for lbl, p in zip(labels, probs[idx])},
        })

    return {
        "success": True,
        "model_id": bundle["entry"]["model_id"],
        "task_type": "transformer_classification",
        "predictions": predictions,
    }
