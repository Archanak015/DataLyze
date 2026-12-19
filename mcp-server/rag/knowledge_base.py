"""
Knowledge Base Manager for Phase 6 RAG:
- Knowledge collections (shared/private)
- Document registry with tags, categories, folder hierarchy, permissions
- Version history & SHA-256 duplicate tracking
- Favorites & Search history
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_KB_DOCS_FILE = Path(__file__).resolve().parent.parent / "data" / "rag_documents.json"
DEFAULT_KB_COLS_FILE = Path(__file__).resolve().parent.parent / "data" / "rag_collections.json"
DEFAULT_KB_SEARCH_FILE = Path(__file__).resolve().parent.parent / "data" / "rag_search_history.json"


def _docs_path() -> Path:
    p = Path(os.getenv("DATALYZE_RAG_DOCS_PATH") or DEFAULT_KB_DOCS_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _cols_path() -> Path:
    p = Path(os.getenv("DATALYZE_RAG_COLLECTIONS_PATH") or DEFAULT_KB_COLS_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _search_hist_path() -> Path:
    p = Path(os.getenv("DATALYZE_RAG_SEARCH_HISTORY_PATH") or DEFAULT_KB_SEARCH_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _save_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def list_collections() -> List[Dict[str, Any]]:
    cols = _load_json(_cols_path(), [])
    if not any(c.get("id") == "default" for c in cols):
        cols.insert(0, {
            "id": "default",
            "name": "General Knowledge Base",
            "description": "Default shared repository for uploaded documents.",
            "shared": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
        })
    docs = _load_json(_docs_path(), [])
    for col in cols:
        cid = col["id"]
        col["document_count"] = sum(1 for d in docs if d.get("collection") == cid)
    return cols


def create_collection(
    *,
    name: str,
    description: str = "",
    shared: bool = True,
) -> Dict[str, Any]:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Collection name is required.")
    cid = "".join(c if c.isalnum() or c in "-_" else "_" for c in clean_name.lower()).strip("_") or f"col_{int(time.time())}"
    cols = [c for c in list_collections() if c.get("id") != cid]
    entry = {
        "id": cid,
        "name": clean_name,
        "description": description.strip(),
        "shared": bool(shared),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "document_count": 0,
    }
    cols.append(entry)
    _save_json(_cols_path(), cols)
    return entry


def delete_collection_record(collection_id: str) -> bool:
    if collection_id == "default":
        raise ValueError("Cannot delete default collection.")
    cols = _load_json(_cols_path(), [])
    next_cols = [c for c in cols if c.get("id") != collection_id]
    if len(next_cols) == len(cols):
        return False
    _save_json(_cols_path(), next_cols)
    return True


def upsert_document_record(
    *,
    doc_id: str,
    doc_name: str,
    file_path: str,
    sha256: str,
    collection: str,
    tags: List[str],
    category: str,
    metadata: Dict[str, Any],
    chunks_count: int,
    full_text: str,
    pages: List[Dict[str, Any]],
    tables: List[Dict[str, Any]],
    images: List[str],
    relative_path: str = "",
    visibility: str = "shared",
    owner_id: str = "",
    embedding_provider: str = "",
    vector_backend: str = "",
) -> Dict[str, Any]:
    docs = _load_json(_docs_path(), [])
    now = datetime.now(timezone.utc).isoformat()

    # Check exact SHA-256 duplicate or matching name version increment
    duplicate_of = None
    existing_same_name = None
    for d in docs:
        if d.get("sha256") == sha256 and d.get("collection") == collection and d.get("doc_id") != doc_id:
            duplicate_of = d["doc_id"]
        if d.get("doc_name") == doc_name and d.get("collection") == collection:
            existing_same_name = d

    version = 1
    version_history: List[Dict[str, Any]] = []
    if existing_same_name:
        version = int(existing_same_name.get("version", 1)) + 1
        version_history = list(existing_same_name.get("version_history", []))
        docs = [d for d in docs if d.get("doc_id") != existing_same_name["doc_id"]]

    version_history.append({
        "version": version,
        "doc_id": doc_id,
        "sha256": sha256[:16],
        "indexed_at": now,
        "chunks_count": chunks_count,
    })

    record = {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "relative_path": relative_path or doc_name,
        "file_path": file_path,
        "sha256": sha256,
        "duplicate_of": duplicate_of,
        "collection": collection or "default",
        "tags": tags or [],
        "category": category or "general",
        "visibility": visibility or "shared",
        "owner_id": owner_id or "local_user",
        "favorite": bool(existing_same_name.get("favorite", False)) if existing_same_name else False,
        "version": version,
        "version_history": version_history[-10:],
        "chunks_count": int(chunks_count),
        "metadata": metadata,
        "embedding_provider": embedding_provider,
        "vector_backend": vector_backend,
        "preview_excerpt": (full_text or "")[:1200],
        "full_text": (full_text or "")[:120000],
        "pages": pages[:40],
        "tables": tables[:20],
        "images": images[:20],
        "created_at": existing_same_name.get("created_at", now) if existing_same_name else now,
        "updated_at": now,
    }
    docs.insert(0, record)
    _save_json(_docs_path(), docs)
    return record


def list_documents(
    *,
    collection: Optional[str] = None,
    category: Optional[str] = None,
    tag: Optional[str] = None,
    favorite_only: bool = False,
    user_role: str = "viewer",
    user_id: str = "",
) -> List[Dict[str, Any]]:
    docs = _load_json(_docs_path(), [])
    filtered: List[Dict[str, Any]] = []
    for d in docs:
        if d.get("visibility") == "private" and user_role != "admin" and d.get("owner_id") != (user_id or "local_user"):
            continue
        if collection and collection != "all" and d.get("collection") != collection:
            continue
        if category and category != "all" and str(d.get("category") or "").lower() != category.lower():
            continue
        if tag and tag.lower() not in {str(t).lower() for t in d.get("tags", [])}:
            continue
        if favorite_only and not d.get("favorite"):
            continue
        compact = {k: v for k, v in d.items() if k not in {"full_text", "pages"}}
        filtered.append(compact)
    return filtered


def get_document_record(doc_id: str) -> Optional[Dict[str, Any]]:
    docs = _load_json(_docs_path(), [])
    for d in docs:
        if d.get("doc_id") == doc_id:
            return d
    return None


def delete_document_record(doc_id: str) -> Optional[Dict[str, Any]]:
    docs = _load_json(_docs_path(), [])
    target = next((d for d in docs if d.get("doc_id") == doc_id), None)
    if not target:
        return None
    remaining = [d for d in docs if d.get("doc_id") != doc_id]
    _save_json(_docs_path(), remaining)
    return target


def update_document_metadata(
    doc_id: str,
    *,
    tags: Optional[List[str]] = None,
    category: Optional[str] = None,
    visibility: Optional[str] = None,
) -> Dict[str, Any]:
    docs = _load_json(_docs_path(), [])
    for d in docs:
        if d.get("doc_id") == doc_id:
            if tags is not None:
                d["tags"] = tags
            if category is not None:
                d["category"] = category
            if visibility is not None:
                d["visibility"] = visibility
            d["updated_at"] = datetime.now(timezone.utc).isoformat()
            _save_json(_docs_path(), docs)
            return {k: v for k, v in d.items() if k not in {"full_text", "pages"}}
    raise ValueError(f"Document `{doc_id}` not found.")


def toggle_favorite(doc_id: str) -> Dict[str, Any]:
    docs = _load_json(_docs_path(), [])
    for d in docs:
        if d.get("doc_id") == doc_id:
            d["favorite"] = not bool(d.get("favorite", False))
            _save_json(_docs_path(), docs)
            return {"doc_id": doc_id, "favorite": d["favorite"]}
    raise ValueError(f"Document `{doc_id}` not found.")


def record_search_history(query: str, collection: str, result_count: int) -> None:
    items = _load_json(_search_hist_path(), [])
    items.insert(0, {
        "query": str(query or "")[:300],
        "collection": collection,
        "result_count": int(result_count),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    _save_json(_search_hist_path(), items[:60])


def list_search_history(limit: int = 25) -> List[Dict[str, Any]]:
    return _load_json(_search_hist_path(), [])[:limit]
