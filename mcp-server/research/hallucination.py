"""
Hallucination Detection & Claim Grounding Engine:
- Splits AI responses into atomic claims
- Checks numerical consistency against evidence/context strings
- Computes semantic/lexical entailment and negation-contradiction checks
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .experiments import log_experiment_run

NEGATION_TOKENS = {"no", "not", "never", "neither", "none", "declined", "dropped", "fell", "decreased", "negative"}
POSITIVE_TOKENS = {"increased", "grew", "rose", "expanded", "positive", "gained", "higher"}


def _extract_numbers(text: str) -> List[str]:
    raw = re.findall(r"(?:\$|₹|€|£)?\d[\d,]*(?:\.\d+)?%?", text or "")
    normalized = []
    for tok in raw:
        clean = re.sub(r"[^0-9.]", "", tok)
        if clean:
            normalized.append(clean)
    return normalized


def detect_hallucinations(
    *,
    answer: str,
    contexts: List[str],
    question: str = "",
    log_experiment: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ans = str(answer or "").strip()
    if not ans:
        raise ValueError("Answer text is required for hallucination detection.")

    ctx_list = [str(c).strip() for c in (contexts or []) if str(c).strip()]
    if not ctx_list:
        return {
            "success": True,
            "hallucination_score": 1.0,
            "grounded_score": 0.0,
            "risk_level": "high",
            "claims": [{"claim": ans, "verdict": "unsupported", "support_score": 0.0, "fabricated_numbers": _extract_numbers(ans)}],
            "fabricated_numbers": _extract_numbers(ans),
            "summary": "No grounding context provided; cannot verify claims.",
        }

    # Strip inline citations like [Source: ...] before sentence splitting
    cleaned_ans = re.sub(r"\[Source:[^\]]+\]", "", ans)
    claims = [c.strip() for c in re.split(r"(?<=[.!?])\s+|\n+", cleaned_ans) if len(c.strip()) > 12]
    if not claims:
        claims = [cleaned_ans.strip()]

    joined_ctx = "\n".join(ctx_list)
    ctx_numbers = set(_extract_numbers(joined_ctx))
    ctx_low = joined_ctx.lower()
    ctx_words = set(re.findall(r"[a-z0-9]{3,}", ctx_low))

    # Precompute TF-IDF similarity matrix between claims and concatenated/individual contexts
    tfidf_sims: List[float] = [0.0] * len(claims)
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        mat = vec.fit_transform(ctx_list + claims)
        c_mat = mat[: len(ctx_list)]
        q_mat = mat[len(ctx_list) :]
        sim_grid = cosine_similarity(q_mat, c_mat)
        tfidf_sims = [float(sim_grid[i].max()) for i in range(len(claims))]
    except Exception:
        pass

    claim_results: List[Dict[str, Any]] = []
    all_fabricated_nums: List[str] = []

    for idx, claim in enumerate(claims):
        c_nums = _extract_numbers(claim)
        missing_nums = [n for n in c_nums if n not in ctx_numbers]
        all_fabricated_nums.extend(missing_nums)

        c_words = [w for w in re.findall(r"[a-z0-9]{3,}", claim.lower())]
        overlap_ratio = sum(1 for w in c_words if w in ctx_words) / max(len(c_words), 1)
        lex_sim = tfidf_sims[idx]
        raw_support = 0.55 * overlap_ratio + 0.45 * lex_sim

        # Check obvious directional polarity contradiction (e.g. context says decreased, claim says increased)
        c_set = set(c_words)
        contradiction = False
        if (c_set & POSITIVE_TOKENS) and (set(re.findall(r"[a-z0-9]{3,}", ctx_low)) & NEGATION_TOKENS) and not (set(re.findall(r"[a-z0-9]{3,}", ctx_low)) & POSITIVE_TOKENS):
            contradiction = True

        if contradiction:
            verdict = "contradicted"
            support = round(max(0.0, raw_support * 0.25), 3)
        elif missing_nums:
            verdict = "unsupported"
            support = round(max(0.0, raw_support - 0.35), 3)
        elif raw_support >= 0.28:
            verdict = "supported"
            support = round(min(1.0, raw_support + 0.2), 3)
        else:
            verdict = "unsupported"
            support = round(raw_support, 3)

        claim_results.append({
            "claim": claim,
            "verdict": verdict,
            "support_score": support,
            "fabricated_numbers": missing_nums,
        })

    avg_support = sum(c["support_score"] for c in claim_results) / max(len(claim_results), 1)
    hallucination_score = round(max(0.0, min(1.0, 1.0 - avg_support)), 3)
    grounded_score = round(1.0 - hallucination_score, 3)
    risk = "low" if hallucination_score < 0.30 else ("medium" if hallucination_score < 0.60 else "high")
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if log_experiment:
        log_experiment_run(
            experiment_name=f"Hallucination Audit: {question[:40] or 'Manual'}",
            run_type="hallucination",
            params={"claims_checked": len(claim_results), "contexts_count": len(ctx_list)},
            metrics={"hallucination_score": hallucination_score, "grounded_score": grounded_score},
            duration_ms=duration_ms,
        )

    return {
        "success": True,
        "hallucination_score": hallucination_score,
        "grounded_score": grounded_score,
        "risk_level": risk,
        "claims_checked": len(claim_results),
        "supported_claims": sum(1 for c in claim_results if c["verdict"] == "supported"),
        "unsupported_claims": sum(1 for c in claim_results if c["verdict"] == "unsupported"),
        "contradicted_claims": sum(1 for c in claim_results if c["verdict"] == "contradicted"),
        "fabricated_numbers": sorted(set(all_fabricated_nums)),
        "claims": claim_results,
        "duration_ms": duration_ms,
    }
