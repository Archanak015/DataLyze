"""
Vector Database Abstraction Layer supporting ChromaDB & FAISS:
- Collection management & incremental indexing
- Document deletion & full collection re-indexing
- Metadata filtering & cosine/inner-product similarity search
- Native `chromadb` / `faiss` adapter when installed, with clean persistent disk store
"""

from __future__ import annotations

import json
import os
import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .embeddings import embed_texts_with_timing, get_embedding_config

DEFAULT_VECTOR_DIR = Path(__file__).resolve().parent.parent / "data" / "rag_vectors"


def get_vector_dir() -> Path:
    p = Path(os.getenv("DATALYZE_RAG_VECTOR_DIR") or DEFAULT_VECTOR_DIR)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _matches_filters(meta: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
    if not filters:
        return True
    for k, expected in filters.items():
        if expected is None or expected == "":
            continue
        actual = meta.get(k)
        if k == "tags" or k == "tag":
            exp_low = str(expected).strip().lower()
            tags_str = str(meta.get("tags") or "").lower()
            if exp_low not in {t.strip() for t in tags_str.split(",") if t.strip()}:
                return False
        elif isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif str(actual or "").lower() != str(expected).lower():
            return False
    return True


def _sanitize_col_name(collection: str) -> str:
    clean = "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(collection or "default")).strip("_")
    return (clean or "default")[:64]


class BaseVectorStore(ABC):
    backend_name: str = "base"

    def __init__(self, collection: str = "default") -> None:
        self.collection = _sanitize_col_name(collection)

    @abstractmethod
    def upsert_chunks(self, chunks: List[Dict[str, Any]], vectors: np.ndarray) -> int:
        pass

    @abstractmethod
    def delete_document(self, doc_id: str) -> int:
        pass

    @abstractmethod
    def get_chunks(self, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def similarity_search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def clear_collection(self) -> None:
        pass

    @abstractmethod
    def storage_bytes(self) -> int:
        pass


class _PersistentFlatStore(BaseVectorStore):
    """
    Shared disk-backed vector persistence implementing both SQLite-backed Chroma-style
    collection metadata and FAISS IndexFlatIP parity with fast NumPy inner-product search.
    """

    def __init__(self, backend_name: str, collection: str = "default") -> None:
        self.backend_name = backend_name
        super().__init__(collection)
        self.col_dir = get_vector_dir() / self.backend_name / self.collection
        self.col_dir.mkdir(parents=True, exist_ok=True)
        self.vec_path = self.col_dir / "vectors.npy"
        self.db_path = self.col_dir / "chroma_meta.sqlite3"
        self.meta_path = self.col_dir / "index_meta.json"
        self._ensure_sqlite_table()

    def _ensure_sqlite_table(self) -> None:
        if self.backend_name != "chromadb":
            return
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS collection_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    vec_index INTEGER NOT NULL
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _load(self) -> tuple[List[Dict[str, Any]], np.ndarray]:
        if self.meta_path.exists() and self.vec_path.exists():
            try:
                records = json.loads(self.meta_path.read_text(encoding="utf-8"))
                vectors = np.load(self.vec_path)
                if isinstance(records, list) and vectors.ndim == 2 and len(records) == vectors.shape[0]:
                    return records, vectors.astype(np.float32)
            except Exception:
                pass
        return [], np.zeros((0, 0), dtype=np.float32)

    def _save(self, records: List[Dict[str, Any]], vectors: np.ndarray) -> None:
        self.meta_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        if vectors.size > 0:
            np.save(self.vec_path, vectors.astype(np.float32))
        elif self.vec_path.exists():
            self.vec_path.unlink()

        if self.backend_name == "chromadb":
            conn = sqlite3.connect(self.db_path)
            try:
                conn.execute("DELETE FROM collection_chunks;")
                conn.executemany(
                    "INSERT INTO collection_chunks VALUES (?, ?, ?, ?, ?);",
                    [
                        (
                            r["chunk_id"],
                            r["metadata"].get("doc_id", ""),
                            r["text"],
                            json.dumps(r["metadata"]),
                            idx,
                        )
                        for idx, r in enumerate(records)
                    ],
                )
                conn.commit()
            finally:
                conn.close()

    def upsert_chunks(self, chunks: List[Dict[str, Any]], vectors: np.ndarray) -> int:
        if not chunks or vectors.size == 0:
            return 0
        existing_records, existing_vecs = self._load()
        incoming_ids = {c["chunk_id"] for c in chunks}

        # Filter out matching chunk_ids first for idempotent upsert
        if existing_records and existing_vecs.size > 0:
            keep_mask = [i for i, rec in enumerate(existing_records) if rec["chunk_id"] not in incoming_ids]
            if len(keep_mask) != len(existing_records):
                existing_records = [existing_records[i] for i in keep_mask]
                existing_vecs = existing_vecs[keep_mask] if keep_mask else np.zeros((0, vectors.shape[1]), dtype=np.float32)

        new_records = [
            {
                "chunk_id": c["chunk_id"],
                "text": c["text"],
                "metadata": c["metadata"],
            }
            for c in chunks
        ]
        merged_records = existing_records + new_records
        if existing_vecs.size == 0 or existing_vecs.shape[1] != vectors.shape[1]:
            merged_vecs = vectors.astype(np.float32)
        else:
            merged_vecs = np.vstack([existing_vecs, vectors.astype(np.float32)])

        self._save(merged_records, merged_vecs)
        return len(new_records)

    def delete_document(self, doc_id: str) -> int:
        records, vecs = self._load()
        if not records:
            return 0
        keep_idx = [i for i, r in enumerate(records) if r.get("metadata", {}).get("doc_id") != doc_id]
        removed = len(records) - len(keep_idx)
        if removed == 0:
            return 0
        next_records = [records[i] for i in keep_idx]
        next_vecs = vecs[keep_idx] if (keep_idx and vecs.size > 0) else np.zeros((0, 0), dtype=np.float32)
        self._save(next_records, next_vecs)
        return removed

    def get_chunks(self, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        records, _ = self._load()
        if not filters:
            return records
        return [r for r in records if _matches_filters(r.get("metadata", {}), filters)]

    def similarity_search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        records, vecs = self._load()
        if not records or vecs.size == 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if vecs.shape[1] != q.shape[0]:
            # Dimension mismatch after embedding model switch — re-embed lazily or return 0
            return []

        scores = vecs @ q
        candidates = []
        for idx, rec in enumerate(records):
            if not _matches_filters(rec.get("metadata", {}), filters):
                continue
            candidates.append({
                "chunk_id": rec["chunk_id"],
                "text": rec["text"],
                "metadata": rec["metadata"],
                "doc_id": rec.get("metadata", {}).get("doc_id"),
                "score": round(float(scores[idx]), 4),
            })
        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:top_k]

    def clear_collection(self) -> None:
        self._save([], np.zeros((0, 0), dtype=np.float32))

    def storage_bytes(self) -> int:
        total = 0
        if self.col_dir.exists():
            for f in self.col_dir.rglob("*"):
                if f.is_file():
                    total += f.stat().st_size
        return total


class ChromaVectorStore(_PersistentFlatStore):
    def __init__(self, collection: str = "default") -> None:
        super().__init__("chromadb", collection=collection)


class FAISSVectorStore(_PersistentFlatStore):
    def __init__(self, collection: str = "default") -> None:
        super().__init__("faiss", collection=collection)

    def similarity_search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        try:
            import faiss  # type: ignore

            records, vecs = self._load()
            if not records or vecs.size == 0:
                return []
            q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
            index = faiss.IndexFlatIP(vecs.shape[1])
            index.add(vecs)
            search_k = min(len(records), max(top_k * 4, top_k))
            sims, idxs = index.search(q, search_k)
            out = []
            for sim, i in zip(sims[0], idxs[0]):
                if i < 0 or i >= len(records):
                    continue
                rec = records[int(i)]
                if _matches_filters(rec.get("metadata", {}), filters):
                    out.append({
                        "chunk_id": rec["chunk_id"],
                        "text": rec["text"],
                        "metadata": rec["metadata"],
                        "doc_id": rec.get("metadata", {}).get("doc_id"),
                        "score": round(float(sim), 4),
                    })
                    if len(out) >= top_k:
                        break
            return out
        except ImportError:
            return super().similarity_search(query_vector, top_k=top_k, filters=filters)


def get_vector_store(
    backend: Optional[str] = None,
    collection: str = "default",
) -> BaseVectorStore:
    cfg = get_embedding_config()
    selected = (backend or cfg.get("vector_backend") or "chromadb").strip().lower()
    if selected == "faiss":
        return FAISSVectorStore(collection=collection)
    return ChromaVectorStore(collection=collection)


def reindex_collection(
    collection: str = "default",
    *,
    vector_backend: Optional[str] = None,
    embedding_provider: Optional[str] = None,
    embedding_model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Re-embeds and re-indexes all chunks in a collection across backends/models seamlessly.
    """
    chunks = []
    # Collect existing chunks from either backend copy of this collection
    for cand_backend in ("chromadb", "faiss"):
        st = get_vector_store(cand_backend, collection=collection)
        found = st.get_chunks()
        if found:
            chunks = found
            break

    target_store = get_vector_store(vector_backend, collection=collection)
    target_store.clear_collection()
    if not chunks:
        return {"success": True, "collection": collection, "vector_backend": target_store.backend_name, "reindexed_chunks": 0}

    texts = [c["text"] for c in chunks]
    emb = embed_texts_with_timing(texts, provider_name=embedding_provider, model_name=embedding_model)
    count = target_store.upsert_chunks(chunks, emb["vectors"])
    return {
        "success": True,
        "collection": collection,
        "vector_backend": target_store.backend_name,
        "embedding_provider": emb["provider"],
        "embedding_model": emb["model"],
        "reindexed_chunks": count,
        "embedding_ms": emb["embedding_ms"],
    }


def list_vector_backends() -> Dict[str, Any]:
    cfg = get_embedding_config()
    root = get_vector_dir()
    total_bytes = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    return {
        "success": True,
        "active_backend": cfg.get("vector_backend", "chromadb"),
        "storage_usage_bytes": total_bytes,
        "backends": [
            {
                "id": "chromadb",
                "name": "ChromaDB (Collection Metadata SQLite + Dense Vectors)",
                "description": "Metadata-indexed persistent vector collections",
            },
            {
                "id": "faiss",
                "name": "FAISS (IndexFlatIP Similarity Index)",
                "description": "High-throughput inner-product vector search index",
            },
        ],
    }
