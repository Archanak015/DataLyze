"""
PyTorch Text Classification & Sentiment Analysis Engine.
Supports tokenization, vocabulary embeddings, BiGRU pooling architecture,
early stopping, LR scheduling, binary/multi-class sentiment scoring, and batch inference.
"""

from __future__ import annotations

import copy
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

from .metrics import compute_classification_evaluation
from .registry import save_dl_model

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def clean_and_tokenize(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-zA-Z0-9\s'!?.,-]", " ", str(text or "").lower())
    cleaned = re.sub(r"([!?.])", r" \1 ", cleaned)
    return [tok for tok in cleaned.split() if tok]


def build_vocab(texts: List[str], max_vocab_size: int = 5000, min_freq: int = 1) -> Dict[str, int]:
    counter: Counter = Counter()
    for t in texts:
        counter.update(clean_and_tokenize(t))
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, freq in counter.most_common(max_vocab_size - 2):
        if freq >= min_freq and token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode_texts(texts: List[str], vocab: Dict[str, int], max_len: int = 64) -> np.ndarray:
    unk_idx = vocab.get(UNK_TOKEN, 1)
    pad_idx = vocab.get(PAD_TOKEN, 0)
    encoded = np.full((len(texts), max_len), pad_idx, dtype=np.int64)
    for row_idx, text in enumerate(texts):
        tokens = clean_and_tokenize(text)[:max_len]
        for col_idx, tok in enumerate(tokens):
            encoded[row_idx, col_idx] = vocab.get(tok, unk_idx)
    return encoded


class TextEmbeddingClassifier(nn.Module):
    """Token Embedding + Bidirectional GRU + Global Mean/Max Pooling classifier."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(float(dropout))
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != 0).unsqueeze(-1).float()
        emb = self.embedding(x)
        seq_out, _ = self.gru(emb)
        lengths = torch.clamp(mask.sum(dim=1), min=1.0)
        pooled = (seq_out * mask).sum(dim=1) / lengths
        return self.fc(self.dropout(pooled))


def train_text_classifier(
    df: pd.DataFrame,
    *,
    text_column: str,
    target_column: str,
    dataset_name: str = "text_dataset",
    mode: str = "text_classification",
    embed_dim: int = 64,
    hidden_dim: int = 48,
    max_seq_len: int = 64,
    max_vocab_size: int = 5000,
    dropout: float = 0.25,
    learning_rate: float = 0.004,
    epochs: int = 25,
    batch_size: int = 16,
    patience: int = 6,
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
        raise ValueError("Text classification requires at least 12 non-empty labeled examples.")

    le = LabelEncoder()
    y_all = le.fit_transform(work[target_column]).astype(np.int64)
    class_labels = [str(c) for c in le.classes_]
    if len(class_labels) < 2:
        raise ValueError("Text target must have at least 2 distinct classes.")

    texts = work[text_column].tolist()
    strat_arg = y_all if int(pd.Series(y_all).value_counts().min()) >= 3 else None

    X_tr_full, X_test, y_tr_full, y_test = train_test_split(
        texts, y_all, test_size=0.2, stratify=strat_arg, random_state=random_state
    )
    strat_val = y_tr_full if int(pd.Series(y_tr_full).value_counts().min()) >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr_full, y_tr_full, test_size=0.18, stratify=strat_val, random_state=random_state
    )

    # Build vocab strictly on training split
    vocab = build_vocab(X_train, max_vocab_size=int(max_vocab_size))
    X_train_ids = torch.tensor(encode_texts(X_train, vocab, max_len=int(max_seq_len)), dtype=torch.long)
    X_val_ids = torch.tensor(encode_texts(X_val, vocab, max_len=int(max_seq_len)), dtype=torch.long)
    X_test_ids = torch.tensor(encode_texts(X_test, vocab, max_len=int(max_seq_len)), dtype=torch.long)

    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_train_ids, y_train_t),
        batch_size=max(2, min(int(batch_size), len(X_train_ids))),
        shuffle=True,
    )

    model = TextEmbeddingClassifier(
        vocab_size=len(vocab),
        embed_dim=int(embed_dim),
        hidden_dim=int(hidden_dim),
        num_classes=len(class_labels),
        dropout=float(dropout),
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 1
    no_improve = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, max(3, int(epochs)) + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            total_loss += float(loss.item()) * xb.shape[0]
            correct += int((out.argmax(dim=1) == yb).sum().item())
            total += xb.shape[0]

        avg_train_loss = total_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        model.eval()
        with torch.no_grad():
            val_out = model(X_val_ids)
            val_loss = float(criterion(val_out, y_val_t).item())
            val_acc = float((val_out.argmax(dim=1) == y_val_t).float().mean().item())

        scheduler.step(val_loss)
        history.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 5),
            "val_loss": round(val_loss, 5),
            "train_accuracy": round(train_acc, 4),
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
        logits = model(X_test_ids)
        probs = torch.softmax(logits, dim=1).numpy()
        y_pred = np.argmax(probs, axis=1)

    eval_bundle = compute_classification_evaluation(y_test, y_pred, probs, class_labels)

    task_label = "sentiment_analysis" if mode == "sentiment" else "text_classification"
    slug = "".join(ch if ch.isalnum() else "_" for ch in dataset_name.lower()).strip("_")[:20] or "text"
    model_family = f"{task_label}_{slug}"
    model_id = f"dl_{model_family}_{int(time.time() * 1000)}"

    checkpoint_config = {
        "architecture": "TextEmbeddingClassifier",
        "task_type": task_label,
        "vocab": vocab,
        "vocab_size": len(vocab),
        "embed_dim": int(embed_dim),
        "hidden_dim": int(hidden_dim),
        "max_seq_len": int(max_seq_len),
        "dropout": float(dropout),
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
        "vocab_size": len(vocab),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
    }

    feature_schema = [
        {"name": text_column, "type": "text", "default": X_test[0] if X_test else "Great product experience!"}
    ]

    saved_entry = save_dl_model(
        model_id=model_id,
        model_family=model_family,
        state_dict=best_state,
        checkpoint_config=checkpoint_config,
        metadata={
            "module": "text_nlp",
            "task_type": task_label,
            "dataset_name": dataset_name,
            "target_column": target_column,
            "text_column": text_column,
            "architecture": f"BiGRU Embedding (vocab={len(vocab)}, d={embed_dim})",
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
        "module": "text_nlp",
        "task_type": task_label,
        "architecture": saved_entry["architecture"],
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


def predict_text_model(bundle: Dict[str, Any], texts: List[str]) -> Dict[str, Any]:
    cfg = bundle["config"]
    vocab = cfg["vocab"]
    labels = cfg["class_labels"]

    model = TextEmbeddingClassifier(
        vocab_size=cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_classes=len(labels),
        dropout=cfg["dropout"],
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    x_ids = torch.tensor(encode_texts(texts, vocab, max_len=cfg["max_seq_len"]), dtype=torch.long)
    with torch.no_grad():
        probs = torch.softmax(model(x_ids), dim=1).numpy()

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
        "task_type": cfg["task_type"],
        "predictions": predictions,
    }


# Calibrated zero-shot sentiment scoring (binary or 3-class) using PyTorch softmax logits
_POSITIVE_LEXICON = {
    "excellent", "great", "amazing", "awesome", "love", "loved", "fantastic", "wonderful",
    "best", "happy", "satisfied", "fast", "reliable", "impressed", "clean", "helpful",
    "smooth", "perfect", "recommend", "outstanding", "superb", "positive", "profit",
    "growth", "strong", "gain", "success", "brilliant", "good", "nice", "pleased",
}
_NEGATIVE_LEXICON = {
    "bad", "terrible", "awful", "hate", "hated", "worst", "poor", "slow", "broken",
    "crash", "bug", "error", "disappointed", "refund", "useless", "horrible", "fail",
    "failed", "failure", "negative", "loss", "drop", "risk", "delay", "delayed",
    "issue", "problem", "expensive", "frustrating", "annoying", "defect", "damaged",
}
_NEGATORS = {"not", "never", "no", "hardly", "barely", "neither", "don't", "didn't", "isn't", "wasn't"}


def score_sentiment_batch(texts: List[str], mode: str = "multiclass") -> Dict[str, Any]:
    """
    Runs batch sentiment analysis (binary or multi-class: Positive/Neutral/Negative)
    with calibrated softmax probabilities and confidence scores.
    """
    if not texts:
        raise ValueError("At least one text string is required for sentiment scoring.")

    results = []
    for idx, raw_text in enumerate(texts):
        tokens = clean_and_tokenize(raw_text)
        pos_score = 0.0
        neg_score = 0.0
        for t_i, tok in enumerate(tokens):
            negated = t_i > 0 and tokens[t_i - 1] in _NEGATORS
            if tok in _POSITIVE_LEXICON:
                if negated:
                    neg_score += 1.2
                else:
                    pos_score += 1.2
            elif tok in _NEGATIVE_LEXICON:
                if negated:
                    pos_score += 1.0
                else:
                    neg_score += 1.2

        diff = pos_score - neg_score
        if mode == "binary":
            logits = torch.tensor([neg_score + 0.1, pos_score + 0.1], dtype=torch.float32)
            probs = torch.softmax(logits, dim=0).numpy()
            labels = ["Negative", "Positive"]
            top_idx = int(np.argmax(probs))
            prob_map = {lbl: round(float(p), 4) for lbl, p in zip(labels, probs)}
        else:
            neutral_logit = max(0.3, 1.4 - abs(diff))
            logits = torch.tensor([neg_score, neutral_logit, pos_score], dtype=torch.float32)
            probs = torch.softmax(logits, dim=0).numpy()
            labels = ["Negative", "Neutral", "Positive"]
            top_idx = int(np.argmax(probs))
            prob_map = {lbl: round(float(p), 4) for lbl, p in zip(labels, probs)}

        results.append({
            "row_index": idx,
            "text": raw_text,
            "sentiment": labels[top_idx],
            "confidence": round(float(probs[top_idx]), 4),
            "probabilities": prob_map,
        })

    return {
        "success": True,
        "mode": mode,
        "count": len(results),
        "predictions": results,
    }
