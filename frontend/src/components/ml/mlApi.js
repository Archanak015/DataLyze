const API_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:5000";

async function mlRequest(path, options = {}) {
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

export function preprocessPreview(payload) {
  return mlRequest("/api/ml/preprocess-preview", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function trainMlModel(payload) {
  return mlRequest("/api/ml/train", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function predictWithMlModel(payload) {
  return mlRequest("/api/ml/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function recommendWithMlModel(payload) {
  return mlRequest("/api/ml/recommend", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listMlModels() {
  return mlRequest("/api/ml/models");
}

export function getMlModel(modelId) {
  return mlRequest(`/api/ml/models/${encodeURIComponent(modelId)}`);
}

export function deleteMlModel(modelId) {
  return mlRequest(`/api/ml/models/${encodeURIComponent(modelId)}`, {
    method: "DELETE",
  });
}

export function getMlReportDownloadUrl(modelId, format = "markdown") {
  return `${API_URL}/api/ml/models/${encodeURIComponent(modelId)}/report?format=${encodeURIComponent(format)}`;
}
