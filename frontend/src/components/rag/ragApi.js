const API_URL =
  (typeof import.meta !== "undefined" &&
    import.meta.env &&
    import.meta.env.VITE_API_BASE_URL) ||
  "http://localhost:5000";

function getAuthHeaders(extra = {}, includeJson = true) {
  const token =
    typeof localStorage !== "undefined" ? localStorage.getItem("datalyze_token") : null;
  return {
    ...(includeJson ? { "Content-Type": "application/json" } : {}),
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...extra,
  };
}

async function ragRequest(path, options = {}) {
  const res = await fetch(`${API_URL}${path}`, {
    ...options,
    headers: getAuthHeaders(options.headers || {}, !(options.body instanceof FormData)),
  });
  const data = await res.json();
  if (!res.ok || data.success === false) {
    throw new Error(data.error || data.message || `RAG request failed (${res.status})`);
  }
  return data;
}

/**
 * Builds nested folder tree nodes from indexed document `relative_path` values.
 */
export function buildFolderTree(documents = []) {
  const root = { name: "root", folders: {}, files: [] };
  for (const doc of documents) {
    const rel = String(doc.relative_path || doc.doc_name || "document");
    const parts = rel.split("/").filter(Boolean);
    let cursor = root;
    for (let i = 0; i < parts.length - 1; i += 1) {
      const seg = parts[i];
      if (!cursor.folders[seg]) {
        cursor.folders[seg] = { name: seg, folders: {}, files: [] };
      }
      cursor = cursor.folders[seg];
    }
    cursor.files.push(doc);
  }
  return root;
}

export function uploadRagDocuments(files, options = {}) {
  const form = new FormData();
  const relPaths = [];
  Array.from(files || []).forEach((file) => {
    form.append("files", file);
    relPaths.push(file.webkitRelativePath || file.name);
  });
  form.append("relativePaths", JSON.stringify(relPaths));
  if (options.collection) form.append("collection", options.collection);
  if (options.category) form.append("category", options.category);
  if (options.tags) form.append("tags", options.tags);
  if (options.visibility) form.append("visibility", options.visibility);
  if (options.vectorBackend) form.append("vectorBackend", options.vectorBackend);
  if (options.embeddingProvider) form.append("embeddingProvider", options.embeddingProvider);
  if (options.embeddingModel) form.append("embeddingModel", options.embeddingModel);
  if (options.background !== undefined) form.append("background", String(Boolean(options.background)));

  return ragRequest("/api/rag/upload", {
    method: "POST",
    body: form,
  });
}

export function getRagJobStatus(jobId) {
  return ragRequest(`/api/rag/jobs/${encodeURIComponent(jobId)}`);
}

export function listRagDocuments(params = {}) {
  const qs = new URLSearchParams();
  if (params.collection) qs.set("collection", params.collection);
  if (params.category) qs.set("category", params.category);
  if (params.tag) qs.set("tag", params.tag);
  if (params.favoriteOnly) qs.set("favoriteOnly", "true");
  const queryStr = qs.toString();
  return ragRequest(`/api/rag/documents${queryStr ? `?${queryStr}` : ""}`);
}

export function getRagDocument(docId) {
  return ragRequest(`/api/rag/documents/${encodeURIComponent(docId)}`);
}

export function getRagDocumentPreviewUrl(docId) {
  return `${API_URL}/api/rag/documents/${encodeURIComponent(docId)}/preview`;
}

export function updateRagDocument(docId, payload) {
  return ragRequest(`/api/rag/documents/${encodeURIComponent(docId)}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function toggleRagFavorite(docId) {
  return ragRequest(`/api/rag/documents/${encodeURIComponent(docId)}/favorite`, {
    method: "POST",
  });
}

export function deleteRagDocument(docId) {
  return ragRequest(`/api/rag/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
  });
}

export function findSimilarRagDocuments(docId, collection) {
  const qs = collection ? `?collection=${encodeURIComponent(collection)}` : "";
  return ragRequest(`/api/rag/documents/${encodeURIComponent(docId)}/similar${qs}`);
}

export function analyzeRagIntelligence(docId, payload = {}) {
  return ragRequest(`/api/rag/documents/${encodeURIComponent(docId)}/intelligence`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function searchRagDocuments(payload) {
  return ragRequest("/api/rag/search", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function chatWithRagDocuments(payload) {
  return ragRequest("/api/rag/chat", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function compareRagDocuments(payload) {
  return ragRequest("/api/rag/compare", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listRagCollections() {
  return ragRequest("/api/rag/collections");
}

export function createRagCollection(payload) {
  return ragRequest("/api/rag/collections", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function deleteRagCollection(id) {
  return ragRequest(`/api/rag/collections/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

export function getRagEmbeddingsCatalog() {
  return ragRequest("/api/rag/embeddings");
}

export function updateRagEmbeddingsConfig(payload) {
  return ragRequest("/api/rag/embeddings/config", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listRagVectorDbs() {
  return ragRequest("/api/rag/vectordb");
}

export function reindexRagVectorDb(payload) {
  return ragRequest("/api/rag/vectordb/reindex", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listRagSearchHistory() {
  return ragRequest("/api/rag/history");
}

export function getRagObservability() {
  return ragRequest("/api/rag/observability");
}
