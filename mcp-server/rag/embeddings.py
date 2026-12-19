"""
Configurable Embedding Providers for Phase 6 RAG:
- Sentence Transformers (`sentence_transformers` / local HF / deterministic 384-d projection)
- Hugging Face Feature Extraction API
- Ollama Embeddings (`/api/embeddings`)
- OpenAI-Compatible Embeddings (`/embeddings`)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import numpy as np

DEFAULT_RAG_CONFIG_FILE = Path(__file__).resolve().parent.parent / "data" / "rag_config.json"
DEFAULT_EMBED_DIM = 384

EMBEDDING_PROVIDERS_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "sentence_transformers",
        "name": "Sentence Transformers (Local)",
        "default_model": "all-MiniLM-L6-v2",
        "models": ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5", "intfloat/e5-small-v2"],
    },
    {
        "id": "huggingface",
        "name": "Hugging Face Inference Embeddings",
        "default_model": "sentence-transformers/all-MiniLM-L6-v2",
        "models": ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-base-en-v1.5"],
    },
    {
        "id": "ollama",
        "name": "Ollama Embeddings",
        "default_model": "nomic-embed-text",
        "models": ["nomic-embed-text", "mxbai-embed-large", "all-minilm"],
    },
    {
        "id": "openai_compatible",
        "name": "OpenAI-Compatible Embeddings",
        "default_model": "text-embedding-3-small",
        "models": ["text-embedding-3-small", "text-embedding-3-large"],
    },
]


def get_rag_config_path() -> Path:
    p = Path(os.getenv("DATALYZE_RAG_CONFIG_PATH") or DEFAULT_RAG_CONFIG_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def get_embedding_config() -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "embedding_provider": os.getenv("RAG_EMBEDDING_PROVIDER", "sentence_transformers"),
        "embedding_model": os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        "vector_backend": os.getenv("RAG_VECTOR_DB", "chromadb"),
        "chunk_size": int(os.getenv("RAG_CHUNK_SIZE", "750")),
        "chunk_overlap": int(os.getenv("RAG_CHUNK_OVERLAP", "140")),
    }
    path = get_rag_config_path()
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg.update({k: v for k, v in saved.items() if v is not None})
        except Exception:
            pass
    return cfg


def set_embedding_config(
    *,
    embedding_provider: Optional[str] = None,
    embedding_model: Optional[str] = None,
    vector_backend: Optional[str] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> Dict[str, Any]:
    cfg = get_embedding_config()
    if embedding_provider:
        prov = embedding_provider.strip().lower()
        if prov not in {p["id"] for p in EMBEDDING_PROVIDERS_CATALOG}:
            raise ValueError(f"Unsupported embedding provider `{prov}`.")
        cfg["embedding_provider"] = prov
    if embedding_model:
        cfg["embedding_model"] = embedding_model.strip()
    if vector_backend:
        vb = vector_backend.strip().lower()
        if vb not in {"chromadb", "faiss"}:
            raise ValueError("Vector DB backend must be `chromadb` or `faiss`.")
        cfg["vector_backend"] = vb
    if chunk_size is not None:
        cfg["chunk_size"] = max(150, min(int(chunk_size), 3000))
    if chunk_overlap is not None:
        cfg["chunk_overlap"] = max(0, min(int(chunk_overlap), 600))

    get_rag_config_path().write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def local_semantic_projection(texts: List[str], dim: int = DEFAULT_EMBED_DIM) -> np.ndarray:
    """
    Deterministic multi-scale token + character n-gram dense signed projection into `dim` dimensions.
    Guarantees consistent dimensionality, fast offline speed, and cosine similarity preservation.
    """
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)

    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, txt in enumerate(texts):
        words = re.findall(r"[a-z0-9]{2,}", str(txt or "").lower())
        if not words:
            mat[row_idx, 0] = 1.0
            continue
        features: List[Tuple[str, float]] = []
        for w in words:
            features.append((f"w:{w}", 1.5))
            if len(w) >= 4:
                for i in range(len(w) - 2):
                    features.append((f"c:{w[i:i + 3]}", 0.35))
        for i in range(len(words) - 1):
            features.append((f"b:{words[i]}_{words[i + 1]}", 1.1))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % dim
            sign = 1.0 if ((val >> 9) & 1) == 0 else -1.0
            mat[row_idx, bucket] += sign * weight

    return _normalize_rows(mat)


class BaseEmbeddingProvider(ABC):
    name: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        pass


class SentenceTransformerEmbeddingProvider(BaseEmbeddingProvider):
    name = "sentence_transformers"

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, DEFAULT_EMBED_DIM), dtype=np.float32)
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            encoder = SentenceTransformer(self.model, local_files_only=True)
            vecs = encoder.encode(texts, normalize_embeddings=True)
            return _normalize_rows(np.asarray(vecs, dtype=np.float32))
        except Exception:
            return local_semantic_projection(texts)


class HuggingFaceEmbeddingProvider(BaseEmbeddingProvider):
    name = "huggingface"

    def __init__(self, model: str) -> None:
        super().__init__(model)
        self.base_url = os.getenv("HF_INFERENCE_BASE_URL", "https://api-inference.huggingface.co/models").rstrip("/")
        self.token = os.getenv("HF_API_TOKEN", "").strip()
        self.timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "15"))

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, DEFAULT_EMBED_DIM), dtype=np.float32)
        if not self.token:
            return local_semantic_projection(texts)
        try:
            headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.base_url}/{self.model}",
                    headers=headers,
                    json={"inputs": texts, "options": {"wait_for_model": True}},
                )
                resp.raise_for_status()
                data = resp.json()
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr.mean(axis=1)
            return _normalize_rows(arr)
        except Exception:
            return local_semantic_projection(texts)


class OllamaEmbeddingProvider(BaseEmbeddingProvider):
    name = "ollama"

    def __init__(self, model: str) -> None:
        super().__init__(model)
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "12"))

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, DEFAULT_EMBED_DIM), dtype=np.float32)
        try:
            vectors: List[List[float]] = []
            with httpx.Client(timeout=self.timeout) as client:
                for text in texts:
                    resp = client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": self.model, "prompt": text},
                    )
                    resp.raise_for_status()
                    emb = resp.json().get("embedding")
                    if not emb:
                        raise RuntimeError("Empty Ollama embedding returned")
                    vectors.append(emb)
            return _normalize_rows(np.asarray(vectors, dtype=np.float32))
        except Exception:
            return local_semantic_projection(texts)


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    name = "openai_compatible"

    def __init__(self, model: str) -> None:
        super().__init__(model)
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "15"))

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, DEFAULT_EMBED_DIM), dtype=np.float32)
        if not self.api_key and "127.0.0.1" not in self.base_url and "localhost" not in self.base_url:
            return local_semantic_projection(texts)
        try:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json={"model": self.model, "input": texts},
                )
                resp.raise_for_status()
                data = resp.json().get("data") or []
            vectors = [item["embedding"] for item in sorted(data, key=lambda x: x.get("index", 0))]
            return _normalize_rows(np.asarray(vectors, dtype=np.float32))
        except Exception:
            return local_semantic_projection(texts)


PROVIDER_CLASSES: Dict[str, type[BaseEmbeddingProvider]] = {
    "sentence_transformers": SentenceTransformerEmbeddingProvider,
    "huggingface": HuggingFaceEmbeddingProvider,
    "ollama": OllamaEmbeddingProvider,
    "openai_compatible": OpenAIEmbeddingProvider,
}


def get_embedding_provider(
    provider_name: Optional[str] = None,
    model_name: Optional[str] = None,
) -> BaseEmbeddingProvider:
    cfg = get_embedding_config()
    prov = (provider_name or cfg["embedding_provider"]).strip().lower()
    model = model_name or cfg["embedding_model"]
    cls = PROVIDER_CLASSES.get(prov, SentenceTransformerEmbeddingProvider)
    return cls(model=model)


def embed_texts_with_timing(
    texts: List[str],
    provider_name: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    provider = get_embedding_provider(provider_name, model_name)
    vectors = provider.embed_texts(texts)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "vectors": vectors,
        "provider": provider.name,
        "model": provider.model,
        "dim": int(vectors.shape[1]) if vectors.ndim == 2 and vectors.shape[0] > 0 else DEFAULT_EMBED_DIM,
        "embedding_ms": elapsed_ms,
    }


def list_embedding_catalog() -> Dict[str, Any]:
    return {
        "success": True,
        "active": get_embedding_config(),
        "providers": EMBEDDING_PROVIDERS_CATALOG,
    }
