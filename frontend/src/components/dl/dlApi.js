const API_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:5000";

async function dlRequest(path, options = {}) {
  const token = localStorage.getItem("datalyze_token");
  const headers = {
    "Content-Type": "application/json",
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...(options.headers || {}),
  };

  const res = await fetch(`${API_URL}${path}`, {
    ...options,
    headers,
  });
  const data = await res.json();
  if (!res.ok || data.success === false) {
    throw new Error(data.error || data.message || `Request failed (${res.status})`);
  }
  return data;
}

export function trainDlModel(payload) {
  return dlRequest("/api/dl/train", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function evaluateDlModel(modelId) {
  return dlRequest(`/api/dl/models/${encodeURIComponent(modelId)}/evaluate`);
}

export function predictDlModel(payload) {
  return dlRequest("/api/dl/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function analyzeSentimentBatch(payload) {
  return dlRequest("/api/dl/sentiment", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function extractTransformerFeatures(payload) {
  return dlRequest("/api/dl/transformers/features", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listDlModels() {
  return dlRequest("/api/dl/models");
}

export function getDlModel(modelId) {
  return dlRequest(`/api/dl/models/${encodeURIComponent(modelId)}`);
}

export function deleteDlModel(modelId) {
  return dlRequest(`/api/dl/models/${encodeURIComponent(modelId)}`, {
    method: "DELETE",
  });
}

export function getDlModelDownloadUrl(modelId) {
  return `${API_URL}/api/dl/models/${encodeURIComponent(modelId)}/download`;
}
