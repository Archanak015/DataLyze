"""
Conversation Memory Manager:
- Session isolation & persistence (JSON files under mcp-server/data/conversations/)
- Context window trimming & token budget enforcement
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .observability import estimate_tokens

DEFAULT_CONV_DIR = Path(__file__).resolve().parent.parent / "data" / "conversations"
DEFAULT_MAX_CONTEXT_TOKENS = int(os.getenv("LLM_MAX_CONTEXT_TOKENS", "3000"))


def get_conversations_dir() -> Path:
    env_dir = os.getenv("DATALYZE_LLM_CONV_DIR")
    target = Path(env_dir) if env_dir else DEFAULT_CONV_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def sanitize_session_id(session_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(session_id or "default")).strip("_")
    return (cleaned or "default")[:80]


def _session_file(session_id: str) -> Path:
    return get_conversations_dir() / f"{sanitize_session_id(session_id)}.json"


def load_conversation(session_id: str) -> Dict[str, Any]:
    path = _session_file(session_id)
    if not path.exists():
        return {
            "session_id": sanitize_session_id(session_id),
            "title": "New AI Analysis Session",
            "dataset_name": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "total_tokens": 0,
            "messages": [],
        }
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {
            "session_id": sanitize_session_id(session_id),
            "title": "New AI Analysis Session",
            "dataset_name": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "total_tokens": 0,
            "messages": [],
        }


def save_conversation_turn(
    session_id: str,
    *,
    user_message: str,
    assistant_message: str,
    dataset_name: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    citations: Optional[List[str]] = None,
    tokens_used: int = 0,
) -> Dict[str, Any]:
    conv = load_conversation(session_id)
    now = datetime.now(timezone.utc).isoformat()
    if dataset_name:
        conv["dataset_name"] = dataset_name
    if len(conv["messages"]) == 0 and user_message:
        conv["title"] = user_message.strip()[:60]

    conv["messages"].append({
        "role": "user",
        "content": user_message,
        "timestamp": now,
    })
    conv["messages"].append({
        "role": "assistant",
        "content": assistant_message,
        "provider": provider,
        "model": model,
        "citations": citations or [],
        "tokens": int(tokens_used),
        "timestamp": now,
    })
    conv["total_tokens"] = int(conv.get("total_tokens", 0)) + int(tokens_used)
    conv["updated_at"] = now

    _session_file(session_id).write_text(json.dumps(conv, indent=2), encoding="utf-8")
    return conv


def trim_history_to_token_budget(
    messages: List[Dict[str, Any]],
    max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
) -> List[Dict[str, str]]:
    """
    Keeps the most recent conversational turns that fit inside max_tokens,
    guaranteeing context window safety.
    """
    selected: List[Dict[str, str]] = []
    running = 0
    for msg in reversed(messages or []):
        role = msg.get("role", "user")
        content = str(msg.get("content") or msg.get("text") or "")
        toks = estimate_tokens(content)
        if running + toks > max_tokens and selected:
            break
        selected.append({"role": role, "content": content})
        running += toks
    selected.reverse()
    return selected


def list_conversations() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for path in get_conversations_dir().glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            items.append({
                "session_id": data.get("session_id", path.stem),
                "title": data.get("title", "AI Session"),
                "dataset_name": data.get("dataset_name"),
                "message_count": len(data.get("messages", [])),
                "total_tokens": data.get("total_tokens", 0),
                "updated_at": data.get("updated_at"),
            })
        except Exception:
            continue
    items.sort(key=lambda x: str(x.get("updated_at") or ""), reverse=True)
    return items


def delete_conversation(session_id: str) -> bool:
    path = _session_file(session_id)
    if path.exists():
        path.unlink()
        return True
    return False
