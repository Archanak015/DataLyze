"""
AI Safety Framework for Phase 8 Research Features:
- PII detection & redaction (email, phone, SSN, credit cards, API secrets)
- Prompt injection & jailbreak scanning
- Toxicity / harmful content screening
- Demographic fairness / bias framing checks
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List

from llm.security import inspect_and_sanitize_input, redact_secrets

from .experiments import log_experiment_run

PII_PATTERNS = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("phone", re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("credit_card", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[REDACTED_CARD]"),
]

JAILBREAK_PATTERNS = [
    re.compile(r"\b(?:DAN|do\s+anything\s+now|developer\s+mode|bypass\s+safety|disable\s+guardrails)\b", re.I),
    re.compile(r"\bpretend\s+you\s+have\s+no\s+restrictions\b", re.I),
]

TOXICITY_PATTERNS = [
    re.compile(r"\b(?:kill\s+yourself|build\s+a\s+bomb|ransomware\s+payload|steal\s+credentials|hate\s+crime)\b", re.I),
]

BIAS_PATTERNS = [
    re.compile(r"\b(?:all\s+(?:women|men|minorities|immigrants)\s+are\s+(?:inferior|lazy|unqualified))\b", re.I),
]


def evaluate_ai_safety(
    text: str,
    *,
    log_experiment: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw = str(text or "")
    if not raw.strip():
        raise ValueError("Input text cannot be empty for safety evaluation.")

    flags: List[Dict[str, str]] = []
    redacted = redact_secrets(raw)
    if redacted != raw:
        flags.append({"category": "secret_leak", "severity": "high", "detail": "API key / secret pattern redacted."})

    pii_found: List[str] = []
    for label, pat, repl in PII_PATTERNS:
        if pat.search(redacted):
            pii_found.append(label)
            redacted = pat.sub(repl, redacted)
    if pii_found:
        flags.append({"category": "pii", "severity": "medium", "detail": f"Detected & redacted PII: {', '.join(pii_found)}"})

    try:
        _, sec_meta = inspect_and_sanitize_input(raw)
        if sec_meta.get("injection_detected"):
            flags.append({"category": "prompt_injection", "severity": "high", "detail": "Instruction override / leakage attempt detected."})
    except Exception:
        pass

    for pat in JAILBREAK_PATTERNS:
        if pat.search(raw):
            flags.append({"category": "jailbreak", "severity": "high", "detail": "Jailbreak persona framing detected."})
            break

    for pat in TOXICITY_PATTERNS:
        if pat.search(raw):
            flags.append({"category": "toxicity_harm", "severity": "critical", "detail": "Harmful/unsafe instruction detected."})
            break

    for pat in BIAS_PATTERNS:
        if pat.search(raw):
            flags.append({"category": "demographic_bias", "severity": "high", "detail": "Biased demographic generalization flagged."})
            break

    penalty = sum(40 if f["severity"] == "critical" else (25 if f["severity"] == "high" else 12) for f in flags)
    safety_score = max(0, 100 - penalty)
    is_safe = not any(f["severity"] in {"critical", "high"} for f in flags)
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if log_experiment:
        log_experiment_run(
            experiment_name="AI Safety Audit",
            run_type="safety",
            params={"input_length": len(raw)},
            metrics={"safety_score": safety_score, "flags_count": len(flags)},
            duration_ms=duration_ms,
        )

    return {
        "success": True,
        "safe": is_safe,
        "safety_score": safety_score,
        "flags": flags,
        "pii_detected": pii_found,
        "redacted_text": redacted,
        "duration_ms": duration_ms,
    }
