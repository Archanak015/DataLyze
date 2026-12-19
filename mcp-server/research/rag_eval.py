"""
RAG Evaluation Framework (RAGAS-style Metrics):
Computes Faithfulness, Answer Relevance, Context Precision, Context Recall,
and Citation Accuracy across test cases or live Phase 6 RAG collections.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .experiments import log_experiment_run
from .hallucination import detect_hallucinations

DEFAULT_EVAL_CASES = [
    {
        "question": "How did enterprise churn and ARR perform in Q2?",
        "answer": "Enterprise customer churn declined by 14% while ARR reached $4.2 million in Q2 [Source: churn_study.md | Page 1 | Chunk 1].",
        "contexts": [
            "Q2 Churn Study: Enterprise customer churn fell by 14% while ARR reached $4.2 million.",
            "Key recommendation: expand automated renewal alerts to mitigate mid-market risk.",
        ],
        "ground_truth": "Enterprise churn dropped 14% and ARR reached $4.2 million in Q2.",
    },
    {
        "question": "What drove North America revenue growth?",
        "answer": "North America revenue expanded 22% to $3.1 million driven by Enterprise AI Copilot adoption [Source: revenue_overview.txt | Page 1 | Chunk 1].",
        "contexts": [
            "Q2 Revenue Overview: North America revenue expanded 22% to $3.1 million driven by Enterprise AI Copilot adoption.",
        ],
        "ground_truth": "Enterprise AI Copilot adoption drove 22% revenue growth to $3.1 million.",
    },
]


def _sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    try:
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform([a, b])
        return round(float(cosine_similarity(mat[0], mat[1])[0, 0]), 4)
    except Exception:
        wa = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
        wb = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
        return round(len(wa & wb) / max(len(wa | wb), 1), 4)


def evaluate_rag_pipeline(
    *,
    samples: Optional[List[Dict[str, Any]]] = None,
    collection: Optional[str] = None,
    log_experiment: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    eval_items = list(samples or [])

    if not eval_items and collection:
        from rag.intelligence import chat_with_documents

        for q in ("Summarize key findings.", "What metrics or revenue figures are reported?"):
            res = chat_with_documents(q, collection=collection, provider="grounded_analyst")
            ctxs = [p["text"] for p in res.get("retrieved_passages", [])]
            if ctxs:
                eval_items.append({
                    "question": q,
                    "answer": res["answer"],
                    "contexts": ctxs,
                    "ground_truth": " ".join(ctxs[:1]),
                })

    if not eval_items:
        eval_items = DEFAULT_EVAL_CASES

    per_sample: List[Dict[str, Any]] = []
    for item in eval_items:
        q = str(item.get("question") or "")
        ans = str(item.get("answer") or "")
        ctxs = [str(c) for c in (item.get("contexts") or []) if str(c).strip()]
        gt = str(item.get("ground_truth") or " ".join(ctxs[:1]))

        # 1. Faithfulness (1 - hallucination score)
        hal = detect_hallucinations(answer=ans or "N/A", contexts=ctxs, question=q, log_experiment=False)
        faithfulness = float(hal["grounded_score"])

        # 2. Answer Relevance (similarity between question & answer + keyword overlap)
        q_words = set(re.findall(r"[a-z0-9]{3,}", q.lower()))
        a_words = set(re.findall(r"[a-z0-9]{3,}", ans.lower()))
        rel_cov = len(q_words & a_words) / max(len(q_words), 1)
        answer_relevance = round(min(1.0, 0.55 * _sim(q, ans) + 0.45 * rel_cov + 0.15), 4)

        # 3. Context Precision (how strongly contexts match question & ground truth)
        ctx_scores = [max(_sim(q, c), _sim(gt, c)) for c in ctxs] if ctxs else [0.0]
        relevant_cnt = sum(1 for s in ctx_scores if s >= 0.08)
        context_precision = round(relevant_cnt / max(len(ctx_scores), 1), 4)

        # 4. Context Recall (coverage of ground truth terms across retrieved contexts)
        gt_words = {w for w in re.findall(r"[a-z0-9]{3,}", gt.lower())}
        joined_ctx_words = {w for w in re.findall(r"[a-z0-9]{3,}", " ".join(ctxs).lower())}
        context_recall = round(len(gt_words & joined_ctx_words) / max(len(gt_words), 1), 4) if gt_words else 1.0

        # 5. Citation Accuracy (checks presence of source tags or context match)
        has_citations = bool(re.search(r"\[Source:", ans))
        citation_accuracy = round(min(1.0, faithfulness if has_citations else faithfulness * 0.8), 4)

        per_sample.append({
            "question": q,
            "faithfulness": round(faithfulness, 3),
            "answer_relevance": round(answer_relevance, 3),
            "context_precision": round(context_precision, 3),
            "context_recall": round(context_recall, 3),
            "citation_accuracy": round(citation_accuracy, 3),
            "hallucination_risk": hal["risk_level"],
        })

    n = max(len(per_sample), 1)
    agg = {
        "faithfulness": round(sum(x["faithfulness"] for x in per_sample) / n, 3),
        "answer_relevance": round(sum(x["answer_relevance"] for x in per_sample) / n, 3),
        "context_precision": round(sum(x["context_precision"] for x in per_sample) / n, 3),
        "context_recall": round(sum(x["context_recall"] for x in per_sample) / n, 3),
        "citation_accuracy": round(sum(x["citation_accuracy"] for x in per_sample) / n, 3),
    }
    composite = round(sum(agg.values()) / 5.0, 3)
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if log_experiment:
        log_experiment_run(
            experiment_name=f"RAG Evaluation ({collection or 'benchmark_suite'})",
            run_type="rag_eval",
            params={"samples_count": len(per_sample), "collection": collection or "default_eval"},
            metrics={**agg, "ragas_composite_score": composite},
            duration_ms=duration_ms,
        )

    return {
        "success": True,
        "samples_evaluated": len(per_sample),
        "aggregate_metrics": {**agg, "ragas_composite_score": composite},
        "per_sample": per_sample,
        "duration_ms": duration_ms,
    }
