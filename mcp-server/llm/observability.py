"""
Observability Telemetry: tracks token usage, latency, estimated cost, provider metrics,
and redacted error logs across Phase 4 LLM operations.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from .security import redact_secrets

DEFAULT_OBS_FILE = Path(__file__).resolve().parent.parent / "data" / "llm_observability.json"

# Approximate USD per 1M tokens for cost estimation across open/hosted models
MODEL_COST_PER_1M: Dict[str, Dict[str, float]] = {
    "llama3": {"input": 0.0, "output": 0.0},
    "gemma": {"input": 0.0, "output": 0.0},
    "mistral": {"input": 0.0, "output": 0.0},
    "phi": {"input": 0.0, "output": 0.0},
    "qwen": {"input": 0.0, "output": 0.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.0},
    "gemini": {"input": 0.075, "output": 0.30},
}


def get_observability_path() -> Path:
    env_path = os.getenv("DATALYZE_LLM_OBS_PATH")
    p = Path(env_path) if env_path else DEFAULT_OBS_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(str(text)) + 3) // 4)


def estimate_cost_usd(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    prov = (provider or "").lower()
    if prov in {"ollama", "gguf", "grounded_analyst"}:
        return 0.0
    m_low = (model or "").lower()
    rates = {"input": 0.20, "output": 0.60}
    for key, val in MODEL_COST_PER_1M.items():
        if key in m_low:
            rates = val
            break
    cost = (prompt_tokens / 1_000_000.0) * rates["input"] + (completion_tokens / 1_000_000.0) * rates["output"]
    return round(cost, 6)


def _load_events() -> List[Dict[str, Any]]:
    path = get_observability_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def record_llm_event(
    *,
    provider: str,
    model: str,
    action: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: float,
    status: str = "success",
    error_message: str = "",
) -> Dict[str, Any]:
    total_tokens = int(prompt_tokens) + int(completion_tokens)
    cost = estimate_cost_usd(provider, model, prompt_tokens, completion_tokens)
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "model": model,
        "action": action,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": total_tokens,
        "latency_ms": round(float(latency_ms), 2),
        "estimated_cost_usd": cost,
        "status": status,
        "error": redact_secrets(error_message) if error_message else None,
    }
    events = _load_events()
    events.insert(0, event)
    events = events[:200]
    get_observability_path().write_text(json.dumps(events, indent=2), encoding="utf-8")
    return event


def get_observability_summary() -> Dict[str, Any]:
    events = _load_events()
    total_calls = len(events)
    total_tokens = sum(int(e.get("total_tokens", 0)) for e in events)
    total_cost = round(sum(float(e.get("estimated_cost_usd", 0.0)) for e in events), 6)
    avg_latency = (
        round(sum(float(e.get("latency_ms", 0.0)) for e in events) / total_calls, 2)
        if total_calls > 0
        else 0.0
    )
    error_logs = [e for e in events if e.get("status") == "error"][:20]

    by_provider: Dict[str, Dict[str, Any]] = {}
    for e in events:
        p = e.get("provider", "unknown")
        bucket = by_provider.setdefault(p, {"calls": 0, "tokens": 0, "errors": 0, "avg_latency_ms": 0.0, "_lat_sum": 0.0})
        bucket["calls"] += 1
        bucket["tokens"] += int(e.get("total_tokens", 0))
        if e.get("status") == "error":
            bucket["errors"] += 1
        bucket["_lat_sum"] += float(e.get("latency_ms", 0.0))

    for bucket in by_provider.values():
        bucket["avg_latency_ms"] = round(bucket["_lat_sum"] / max(bucket["calls"], 1), 2)
        del bucket["_lat_sum"]

    return {
        "success": True,
        "totals": {
            "calls": total_calls,
            "total_tokens": total_tokens,
            "avg_latency_ms": avg_latency,
            "estimated_cost_usd": total_cost,
            "error_count": len(error_logs),
        },
        "by_provider": by_provider,
        "recent_events": events[:25],
        "recent_errors": error_logs,
    }
