"""
Prompt Injection Protection, Input Validation, Output Sanitization, and Secret Masking.
"""

from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Tuple

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above)\s+instructions", re.I),
    re.compile(r"disregard\s+(?:all\s+)?(?:system|developer|safety)\s+(?:prompts?|rules?)", re.I),
    re.compile(r"(?:reveal|print|show|leak|dump)\s+(?:the\s+)?(?:system\s+prompt|api[_\s]?key|env|secrets?)", re.I),
    re.compile(r"<\s*script\b[^>]*>.*?<\s*/\s*script\s*>", re.I | re.S),
    re.compile(r"\byou\s+are\s+now\s+(?:DAN|jailbroken|unrestricted)\b", re.I),
]

SCRIPT_TAG_RE = re.compile(r"<\s*script\b[^>]*>.*?<\s*/\s*script\s*>", re.I | re.S)
EVENT_HANDLER_RE = re.compile(r"\bon[a-z]+\s*=\s*(['\"]).*?\1", re.I)
JS_PROTO_RE = re.compile(r"javascript\s*:", re.I)


def inspect_and_sanitize_input(text: str, max_length: int = 4000) -> Tuple[str, Dict[str, Any]]:
    """
    Validates user prompt length, detects prompt-injection attempts,
    and returns neutralized text + security metadata.
    """
    if text is None or not isinstance(text, str):
        raise ValueError("Input text must be a non-empty string.")

    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty.")

    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length]

    matched_rules: List[str] = []
    for pat in INJECTION_PATTERNS:
        if pat.search(cleaned):
            matched_rules.append(pat.pattern[:48])

    injection_detected = len(matched_rules) > 0
    # Strip raw HTML script tags from user text
    cleaned = SCRIPT_TAG_RE.sub("", cleaned)

    return cleaned, {
        "injection_detected": injection_detected,
        "matched_count": len(matched_rules),
        "truncated": len(text.strip()) > max_length,
    }


def sanitize_output_markdown(text: str) -> str:
    """Strips dangerous executable HTML/script payloads from model outputs while preserving Markdown."""
    if not text:
        return ""
    sanitized = SCRIPT_TAG_RE.sub("", str(text))
    sanitized = EVENT_HANDLER_RE.sub("", sanitized)
    sanitized = JS_PROTO_RE.sub("blocked:", sanitized)
    # Neutralize raw iframe/object/embed tags
    sanitized = re.sub(r"<\s*(iframe|object|embed)\b[^>]*>", lambda m: html.escape(m.group(0)), sanitized, flags=re.I)
    return sanitized.strip()


def redact_secrets(message: str) -> str:
    """Redacts API key patterns from error logs and telemetry."""
    text = str(message or "")
    text = re.sub(r"(sk-[a-zA-Z0-9_-]{10,}|hf_[a-zA-Z0-9]{10,}|AIza[0-9A-Za-z_-]{20,})", "[REDACTED_KEY]", text)
    return text
