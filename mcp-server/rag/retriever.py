"""
Phase 6 Hybrid Retrieval Engine:
- Semantic Vector Similarity Search (ChromaDB / FAISS)
- Sparse Lexical BM25 / TF-IDF Scoring
- Metadata Filtering & Multi-Document Retrieval
- Exact Phrase & Diversity Re-Ranking + Citation Extraction
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .embeddings import embed_texts_with_timing, get_embedding_config
from .knowledge_base import get_document_record, record_search_history
from .observability import record_rag_event
from .vectordb import get_vector_store


def _highlight_snippet(text: str, query: str) -> str:
    terms = [t for t in re.findall(r"[a-zA-Z0-9]{3,}", query or "") if len(t) >= 3]
    out = str(text or "")
    for term in sorted(set(terms), key=len, reverse=True)[:6]:
        out = re.sub(rf"\b({re.escape(term)})\b", r"**\1**", out, flags=re.I)
    return out


def hybrid_search(
    query: str,
    *,
    collection: str = "default",
    top_k: int = 6,
    filters: Optional[Dict[str, Any]] = None,
    mode: str = "hybrid",
    vector_backend: Optional[str] = None,
    embedding_provider: Optional[str] = None,
    embedding_model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes semantic vector search + TF-IDF lexical scoring + metadata filtering + re-ranking.
    Returns ranked passages with exact source citations (`doc_id`, `doc_name`, `page`, `chunk_index`).
    """
    t0 = time.perf_counter()
    cfg = get_embedding_config()
    active_backend = vector_backend or cfg.get("vector_backend", "chromadb")
    store = get_vector_store(active_backend, collection=collection)

    all_chunks = store.get_chunks(filters=filters)
    if not all_chunks:
        record_search_history(query, collection, 0)
        return {
            "success": True,
            "query": query,
            "collection": collection,
            "mode": mode,
            "vector_backend": active_backend,
            "results": [],
            "citations": [],
            "referenced_documents": [],
            "retrieval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # 1. Semantic vector scoring
    emb = embed_texts_with_timing([query], provider_name=embedding_provider, model_name=embedding_model)
    q_vec = emb["vectors"][0]
    sem_hits = store.similarity_search(q_vec, top_k=max(top_k * 4, 20), filters=filters)
    sem_score_map = {h["chunk_id"]: float(h["score"]) for h in sem_hits}

    # 2. Lexical TF-IDF scoring across metadata-filtered chunks
    lex_score_map: Dict[str, float] = {}
    try:
        texts = [c["text"] for c in all_chunks]
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform(texts + [query])
        sims = cosine_similarity(mat[-1], mat[:-1]).flatten()
        for chunk, s in zip(all_chunks, sims):
            lex_score_map[chunk["chunk_id"]] = float(s)
    except Exception:
        pass

    # 3. Combine + Re-rank (exact phrase boost & multi-document diversity)
    q_terms = {w for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower())}
    scored_chunks: List[Dict[str, Any]] = []
    for ch in all_chunks:
        cid = ch["chunk_id"]
        sem_s = max(0.0, sem_score_map.get(cid, 0.0))
        lex_s = max(0.0, lex_score_map.get(cid, 0.0))
        if mode == "semantic":
            base = sem_s
        elif mode == "lexical":
            base = lex_s
        else:
            base = 0.52 * sem_s + 0.48 * lex_s

        txt_low = ch["text"].lower()
        term_hits = sum(1 for w in q_terms if w in txt_low)
        coverage_boost = min(0.25, 0.06 * term_hits)
        phrase_boost = 0.15 if (query and len(query.strip()) > 3 and query.strip().lower() in txt_low) else 0.0
        final_score = round(min(1.0, base + coverage_boost + phrase_boost), 4)

        meta = ch.get("metadata", {})
        doc_name = meta.get("doc_name") or meta.get("doc_id")
        page = int(meta.get("page") or 1)
        chunk_idx = int(meta.get("chunk_index") or 1)
        citation_label = f"[Source: {doc_name} | Page {page} | Chunk {chunk_idx}]"

        scored_chunks.append({
            "chunk_id": cid,
            "doc_id": meta.get("doc_id"),
            "doc_name": doc_name,
            "page": page,
            "chunk_index": chunk_idx,
            "score": final_score,
            "semantic_score": round(sem_s, 4),
            "lexical_score": round(lex_s, 4),
            "text": ch["text"],
            "highlighted_text": _highlight_snippet(ch["text"], query),
            "citation": citation_label,
            "metadata": meta,
        })

    scored_chunks.sort(key=lambda x: x["score"], reverse=True)
    top_results = scored_chunks[:top_k]

    citations = [r["citation"] for r in top_results]
    referenced_docs = []
    seen_docs = set()
    for r in top_results:
        did = r["doc_id"]
        if did and did not in seen_docs:
            seen_docs.add(did)
            referenced_docs.append({
                "doc_id": did,
                "doc_name": r["doc_name"],
                "top_score": r["score"],
                "pages": sorted({x["page"] for x in top_results if x["doc_id"] == did}),
            })

    retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    record_search_history(query, collection, len(top_results))
    record_rag_event(
        action="search",
        vector_backend=active_backend,
        embedding_provider=emb["provider"],
        embedding_ms=emb["embedding_ms"],
        retrieval_ms=retrieval_ms,
        chunks_count=len(top_results),
        citations_count=len(citations),
        storage_bytes=store.storage_bytes(),
    )

    return {
        "success": True,
        "query": query,
        "collection": collection,
        "mode": mode,
        "vector_backend": active_backend,
        "embedding_provider": emb["provider"],
        "results": top_results,
        "citations": citations,
        "referenced_documents": referenced_docs,
        "retrieval_ms": retrieval_ms,
    }


def find_similar_documents(
    doc_id: str,
    *,
    collection: Optional[str] = None,
    top_k: int = 4,
) -> Dict[str, Any]:
    target = get_document_record(doc_id)
    if not target:
        raise ValueError(f"Document `{doc_id}` not found.")

    col = collection or target.get("collection") or "default"
    query_text = (target.get("full_text") or target.get("preview_excerpt") or target.get("doc_name"))[:1800]
    search_res = hybrid_search(query_text, collection=col, top_k=max(12, top_k * 4))

    similar: List[Dict[str, Any]] = []
    seen = {doc_id}
    for hit in search_res["results"]:
        did = hit["doc_id"]
        if did and did not in seen:
            seen.add(did)
            similar.append({
                "doc_id": did,
                "doc_name": hit["doc_name"],
                "similarity_score": hit["score"],
                "matching_excerpt": hit["text"][:280],
            })
            if len(similar) >= top_k:
                break

    return {
        "success": True,
        "source_doc_id": doc_id,
        "source_doc_name": target["doc_name"],
        "similar_documents": similar,
    }
