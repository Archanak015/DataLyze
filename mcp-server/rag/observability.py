"""
Phase 6 RAG Observability Telemetry:
Tracks indexing time, embedding latency, retrieval latency, vector DB backend stats,
storage usage, token usage, and citation statistics.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_RAG_OBS_FILE = Path(__file__).resolve().parent.parent / "data" / "rag_observability.json"


def get_rag_obs_path() -> Path:
    p = Path(os.getenv("DATALYZE_RAG_OBS_PATH") or DEFAULT_RAG_OBS_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_events() -> List[Dict[str, Any]]:
    path = get_rag_obs_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def record_rag_event(
    *,
    action: str,
    vector_backend: str = "chromadb",
    embedding_provider: str = "sentence_transformers",
    indexing_ms: float = 0.0,
    embedding_ms: float = 0.0,
    retrieval_ms: float = 0.0,
    tokens_used: int = 0,
    chunks_count: int = 0,
    citations_count: int = 0,
    storage_bytes: int = 0,
    status: str = "success",
    error: str = "",
) -> Dict[str, Any]:
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "vector_backend": vector_backend,
        "embedding_provider": embedding_provider,
        "indexing_ms": round(float(indexing_ms), 2),
        "embedding_ms": round(float(embedding_ms), 2),
        "retrieval_ms": round(float(retrieval_ms), 2),
        "tokens_used": int(tokens_used),
        "chunks_count": int(chunks_count),
        "citations_count": int(citations_count),
        "storage_bytes": int(storage_bytes),
        "status": status,
        "error": error[:300] if error else None,
    }
    events = _load_events()
    events.insert(0, event)
    get_rag_obs_path().write_text(json.dumps(events[:300], indent=2), encoding="utf-8")
    return event


def get_rag_observability(storage_usage_bytes: int = 0) -> Dict[str, Any]:
    events = _load_events()
    total = len(events)
    if total == 0:
        return {
            "success": True,
            "totals": {
                "operations": 0,
                "index_ops": 0,
                "query_ops": 0,
                "avg_indexing_ms": 0.0,
                "avg_embedding_ms": 0.0,
                "avg_retrieval_ms": 0.0,
                "total_tokens": 0,
                "total_citations": 0,
                "storage_usage_bytes": int(storage_usage_bytes),
            },
            "by_vector_backend": {},
            "recent_events": [],
        }

    index_events = [e for e in events if e.get("action") == "index"]
    query_events = [e for e in events if e.get("action") in {"search", "chat", "compare"}]

    by_backend: Dict[str, Dict[str, Any]] = {}
    for e in events:
        b = e.get("vector_backend") or "unknown"
        bucket = by_backend.setdefault(b, {"operations": 0, "avg_retrieval_ms": 0.0, "_sum_r": 0.0, "_r_cnt": 0})
        bucket["operations"] += 1
        if float(e.get("retrieval_ms", 0.0)) > 0:
            bucket["_sum_r"] += float(e["retrieval_ms"])
            bucket["_r_cnt"] += 1
    for b in by_backend.values():
        b["avg_retrieval_ms"] = round(b["_sum_r"] / max(b["_r_cnt"], 1), 2)
        del b["_sum_r"], b["_r_cnt"]

    return {
        "success": True,
        "totals": {
            "operations": total,
            "index_ops": len(index_events),
            "query_ops": len(query_events),
            "avg_indexing_ms": round(sum(float(e.get("indexing_ms", 0)) for e in index_events) / max(len(index_events), 1), 2),
            "avg_embedding_ms": round(sum(float(e.get("embedding_ms", 0)) for e in events) / total, 2),
            "avg_retrieval_ms": round(sum(float(e.get("retrieval_ms", 0)) for e in query_events) / max(len(query_events), 1), 2),
            "total_tokens": sum(int(e.get("tokens_used", 0)) for e in events),
            "total_citations": sum(int(e.get("citations_count", 0)) for e in events),
            "storage_usage_bytes": int(storage_usage_bytes),
        },
        "by_vector_backend": by_backend,
        "recent_events": events[:25],
    }
