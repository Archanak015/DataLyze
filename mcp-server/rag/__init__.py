"""
Phase 6: Retrieval-Augmented Generation (RAG) & Document Intelligence Platform.
"""

from .embeddings import get_embedding_config, get_embedding_provider, set_embedding_config
from .intelligence import (
    analyze_document_intelligence,
    chat_with_documents,
    compare_documents,
)
from .knowledge_base import (
    create_collection,
    delete_document_record,
    get_document_record,
    list_collections,
    list_documents,
    list_search_history,
    toggle_favorite,
    update_document_metadata,
)
from .processor import process_document
from .retriever import hybrid_search
from .security import validate_uploaded_file, verify_citations_against_chunks
from .vectordb import get_vector_store, list_vector_backends

__all__ = [
    "validate_uploaded_file",
    "verify_citations_against_chunks",
    "process_document",
    "get_embedding_config",
    "set_embedding_config",
    "get_embedding_provider",
    "get_vector_store",
    "list_vector_backends",
    "hybrid_search",
    "chat_with_documents",
    "analyze_document_intelligence",
    "compare_documents",
    "create_collection",
    "list_collections",
    "list_documents",
    "get_document_record",
    "delete_document_record",
    "update_document_metadata",
    "toggle_favorite",
    "list_search_history",
]
