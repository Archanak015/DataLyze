"""
CLI runner & pipeline orchestrator for Phase 6 RAG & Document Intelligence.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

MCP_ROOT = Path(__file__).resolve().parent.parent
if str(MCP_ROOT) not in sys.path:
    sys.path.insert(0, str(MCP_ROOT))

from rag.embeddings import (  # noqa: E402
    embed_texts_with_timing,
    get_embedding_config,
    list_embedding_catalog,
    set_embedding_config,
)
from rag.intelligence import (  # noqa: E402
    analyze_document_intelligence,
    chat_with_documents,
    compare_documents,
)
from rag.knowledge_base import (  # noqa: E402
    create_collection,
    delete_collection_record,
    delete_document_record,
    get_document_record,
    list_collections,
    list_documents,
    list_search_history,
    toggle_favorite,
    update_document_metadata,
    upsert_document_record,
)
from rag.observability import get_rag_observability, record_rag_event  # noqa: E402
from rag.processor import process_document  # noqa: E402
from rag.retriever import find_similar_documents, hybrid_search  # noqa: E402
from rag.vectordb import (  # noqa: E402
    get_vector_dir,
    get_vector_store,
    list_vector_backends,
    reindex_collection,
)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "item"):
        return _sanitize_json(obj.item())
    return obj


def index_single_document(payload: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cfg = get_embedding_config()
    file_path = payload.get("filePath") or ""
    original_name = payload.get("originalName") or Path(file_path).name
    doc_id = payload.get("docId") or f"doc_{int(time.time() * 1000)}_{os.getpid()}"
    collection = payload.get("collection") or "default"
    tags = payload.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    category = payload.get("category") or "general"
    chunk_size = int(payload.get("chunkSize") or cfg.get("chunk_size", 750))
    chunk_overlap = int(payload.get("chunkOverlap") or cfg.get("chunk_overlap", 140))
    vector_backend = payload.get("vectorBackend") or cfg.get("vector_backend", "chromadb")
    embedding_provider = payload.get("embeddingProvider") or cfg.get("embedding_provider")
    embedding_model = payload.get("embeddingModel") or cfg.get("embedding_model")

    processed = process_document(
        file_path,
        doc_id=doc_id,
        original_name=original_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        collection=collection,
        tags=tags,
        category=category,
    )

    chunks = processed["chunks"]
    store = get_vector_store(vector_backend, collection=collection)
    emb_ms = 0.0
    if chunks:
        emb = embed_texts_with_timing(
            [c["text"] for c in chunks],
            provider_name=embedding_provider,
            model_name=embedding_model,
        )
        emb_ms = emb["embedding_ms"]
        store.upsert_chunks(chunks, emb["vectors"])
        used_provider = emb["provider"]
    else:
        used_provider = embedding_provider or "sentence_transformers"

    record = upsert_document_record(
        doc_id=doc_id,
        doc_name=processed["doc_name"],
        file_path=processed["file_path"],
        sha256=processed["sha256"],
        collection=collection,
        tags=tags,
        category=category,
        metadata=processed["metadata"],
        chunks_count=len(chunks),
        full_text=processed["full_text"],
        pages=processed["pages"],
        tables=processed["tables"],
        images=processed["images"],
        relative_path=payload.get("relativePath") or processed["doc_name"],
        visibility=payload.get("visibility") or "shared",
        owner_id=payload.get("ownerId") or "local_user",
        embedding_provider=used_provider,
        vector_backend=store.backend_name,
    )

    indexing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    record_rag_event(
        action="index",
        vector_backend=store.backend_name,
        embedding_provider=used_provider,
        indexing_ms=indexing_ms,
        embedding_ms=emb_ms,
        chunks_count=len(chunks),
        storage_bytes=store.storage_bytes(),
    )

    compact = {k: v for k, v in record.items() if k not in {"full_text"}}
    return {
        "success": True,
        "document": compact,
        "indexing_ms": indexing_ms,
        "embedding_ms": emb_ms,
        "vector_backend": store.backend_name,
        "embedding_provider": used_provider,
    }


def execute_rag_action(action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = payload or {}

    if action == "index":
        return index_single_document(payload)

    if action == "index_batch":
        files: List[Dict[str, Any]] = payload.get("files") or []
        indexed = []
        failed = []
        for f in files:
            merged = {
                **payload,
                **f,
            }
            try:
                res = index_single_document(merged)
                indexed.append(res["document"])
            except Exception as exc:
                failed.append({"file": f.get("originalName") or f.get("filePath"), "error": str(exc)})
        return {"success": True, "indexed": indexed, "failed": failed, "indexed_count": len(indexed)}

    if action == "documents_list":
        docs = list_documents(
            collection=payload.get("collection"),
            category=payload.get("category"),
            tag=payload.get("tag"),
            favorite_only=bool(payload.get("favoriteOnly", False)),
            user_role=str(payload.get("userRole") or "viewer"),
            user_id=str(payload.get("userId") or ""),
        )
        return {"success": True, "documents": docs}

    if action == "document_get":
        doc = get_document_record(payload.get("docId") or "")
        if not doc:
            raise ValueError(f"Document `{payload.get('docId')}` not found.")
        return {"success": True, "document": doc}

    if action == "document_delete":
        doc_id = payload.get("docId") or ""
        deleted_doc = delete_document_record(doc_id)
        if not deleted_doc:
            return {"success": False, "deleted": False, "error": "Document not found."}
        col = deleted_doc.get("collection") or "default"
        for backend in ("chromadb", "faiss"):
            get_vector_store(backend, collection=col).delete_document(doc_id)
        return {"success": True, "deleted": True, "doc_id": doc_id}

    if action == "document_update":
        updated = update_document_metadata(
            payload.get("docId") or "",
            tags=payload.get("tags"),
            category=payload.get("category"),
            visibility=payload.get("visibility"),
        )
        return {"success": True, "document": updated}

    if action == "document_favorite":
        return {"success": True, **toggle_favorite(payload.get("docId") or "")}

    if action == "search":
        return hybrid_search(
            payload.get("query") or "",
            collection=payload.get("collection") or "default",
            top_k=int(payload.get("topK") or 6),
            filters=payload.get("filters"),
            mode=payload.get("mode") or "hybrid",
            vector_backend=payload.get("vectorBackend"),
            embedding_provider=payload.get("embeddingProvider"),
            embedding_model=payload.get("embeddingModel"),
        )

    if action == "chat":
        return chat_with_documents(
            payload.get("question") or "",
            collection=payload.get("collection") or "default",
            top_k=int(payload.get("topK") or 5),
            filters=payload.get("filters"),
            mode=payload.get("mode") or "hybrid",
            provider=payload.get("provider"),
            model=payload.get("model"),
        )

    if action == "intelligence":
        return analyze_document_intelligence(
            payload.get("docId") or "",
            provider=payload.get("provider"),
            model=payload.get("model"),
        )

    if action == "compare":
        return compare_documents(
            payload.get("docIds") or [],
            provider=payload.get("provider"),
            model=payload.get("model"),
        )

    if action == "similar":
        return find_similar_documents(
            payload.get("docId") or "",
            collection=payload.get("collection"),
            top_k=int(payload.get("topK") or 4),
        )

    if action == "collections_list":
        return {"success": True, "collections": list_collections()}

    if action == "collections_create":
        col = create_collection(
            name=payload.get("name") or "",
            description=payload.get("description") or "",
            shared=bool(payload.get("shared", True)),
        )
        return {"success": True, "collection": col}

    if action == "collections_delete":
        deleted = delete_collection_record(payload.get("collectionId") or "")
        return {"success": deleted, "deleted": deleted}

    if action == "embeddings_catalog":
        return list_embedding_catalog()

    if action == "embeddings_config":
        updated = set_embedding_config(
            embedding_provider=payload.get("embeddingProvider"),
            embedding_model=payload.get("embeddingModel"),
            vector_backend=payload.get("vectorBackend"),
            chunk_size=payload.get("chunkSize"),
            chunk_overlap=payload.get("chunkOverlap"),
        )
        return {"success": True, "active": updated}

    if action == "vectordb_list":
        return list_vector_backends()

    if action == "vectordb_reindex":
        return reindex_collection(
            collection=payload.get("collection") or "default",
            vector_backend=payload.get("vectorBackend"),
            embedding_provider=payload.get("embeddingProvider"),
            embedding_model=payload.get("embeddingModel"),
        )

    if action == "search_history":
        return {"success": True, "history": list_search_history()}

    if action == "observability":
        root = get_vector_dir()
        storage_bytes = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
        return get_rag_observability(storage_usage_bytes=storage_bytes)

    raise ValueError(f"Unknown RAG action: {action}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if len(sys.argv) < 2:
        print(json.dumps({"success": False, "error": "RAG action required"}))
        return 1

    action = sys.argv[1]
    payload: Dict[str, Any] = {}
    if len(sys.argv) >= 3 and sys.argv[2] and os.path.exists(sys.argv[2]):
        with open(sys.argv[2], "r", encoding="utf-8") as f:
            payload = json.load(f)

    try:
        result = execute_rag_action(action, payload)
        print(json.dumps(_sanitize_json(result), ensure_ascii=False, default=str))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
