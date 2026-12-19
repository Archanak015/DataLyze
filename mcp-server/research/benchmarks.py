"""
AI Benchmarking Suite for Phase 8 Research Features:
Benchmarks ML regressors/classifiers, Vector DB search latency, and PyTorch FP32 vs INT8 speed.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from .experiments import log_experiment_run


def run_benchmark_suite(
    *,
    dataset_size: int = 240,
    log_experiment: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    n = max(60, min(int(dataset_size), 2000))
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(n, 8))
    y = 3.2 * X[:, 0] - 1.7 * X[:, 1] + 0.8 * X[:, 2] + rng.normal(0.0, 0.25, size=n)
    split = int(n * 0.8)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    ml_benchmarks: List[Dict[str, Any]] = []
    for name, model in (
        ("Ridge", Ridge(alpha=1.0)),
        ("RandomForest", RandomForestRegressor(n_estimators=40, max_depth=6, random_state=42)),
        ("GradientBoosting", GradientBoostingRegressor(n_estimators=40, max_depth=3, random_state=42)),
    ):
        ts = time.perf_counter()
        model.fit(X_tr, y_tr)
        train_ms = round((time.perf_counter() - ts) * 1000.0, 2)
        ti = time.perf_counter()
        preds = model.predict(X_te)
        inf_ms = round((time.perf_counter() - ti) * 1000.0, 2)
        r2 = round(float(r2_score(y_te, preds)), 4)
        throughput = round(len(X_te) / max(inf_ms / 1000.0, 1e-4), 1)
        ml_benchmarks.append({
            "model": name,
            "train_ms": train_ms,
            "inference_ms": inf_ms,
            "throughput_rows_per_sec": throughput,
            "r2_score": r2,
        })

    # Vector similarity latency benchmark (Cosine / Dot Top-K across 300x384 vectors)
    vec_db = rng.normal(0.0, 1.0, size=(300, 384)).astype(np.float32)
    vec_db /= np.linalg.norm(vec_db, axis=1, keepdims=True)
    q = vec_db[0]
    tv = time.perf_counter()
    for _ in range(25):
        _ = np.argsort(-(vec_db @ q))[:5]
    vec_ms = round(((time.perf_counter() - tv) / 25.0) * 1000.0, 3)

    # PyTorch FP32 vs INT8 dynamic quantization benchmark
    net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))
    net.eval()
    sample_in = torch.randn(64, 64)
    tf0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            _ = net(sample_in)
    fp32_ms = round(((time.perf_counter() - tf0) / 20.0) * 1000.0, 3)

    qnet = torch.ao.quantization.quantize_dynamic(net, {nn.Linear}, dtype=torch.qint8)
    tq0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            _ = qnet(sample_in)
    int8_ms = round(((time.perf_counter() - tq0) / 20.0) * 1000.0, 3)

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    fastest_ml = min(ml_benchmarks, key=lambda x: x["inference_ms"])["model"]
    best_r2 = max(x["r2_score"] for x in ml_benchmarks)

    if log_experiment:
        log_experiment_run(
            experiment_name=f"AI Benchmark Suite (n={n})",
            run_type="benchmark",
            params={"dataset_size": n, "vector_corpus": "300x384"},
            metrics={
                "best_r2": best_r2,
                "vector_query_ms": vec_ms,
                "torch_fp32_ms": fp32_ms,
                "torch_int8_ms": int8_ms,
            },
            duration_ms=total_ms,
        )

    return {
        "success": True,
        "dataset_size": n,
        "fastest_ml_model": fastest_ml,
        "ml_benchmarks": ml_benchmarks,
        "vector_search_benchmark": {"corpus_shape": "300x384", "avg_topk_latency_ms": vec_ms},
        "pytorch_quantization_benchmark": {
            "fp32_latency_ms": fp32_ms,
            "int8_latency_ms": int8_ms,
        },
        "duration_ms": total_ms,
    }
