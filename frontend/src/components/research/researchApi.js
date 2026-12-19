const API_URL =
  (typeof import.meta !== "undefined" &&
    import.meta.env &&
    import.meta.env.VITE_API_BASE_URL) ||
  "http://localhost:5000";

async function researchRequest(path, options = {}) {
  const token =
    typeof localStorage !== "undefined" ? localStorage.getItem("datalyze_token") : null;
  const headers = {
    "Content-Type": "application/json",
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...(options.headers || {}),
  };
  const res = await fetch(`${API_URL}${path}`, { ...options, headers });
  const data = await res.json();
  if (!res.ok || data.success === false) {
    throw new Error(data.error || data.message || `Research request failed (${res.status})`);
  }
  return data;
}

export function explainModelXai(payload) {
  return researchRequest("/api/research/xai/explain", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function checkHallucination(payload) {
  return researchRequest("/api/research/hallucination", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function evaluateRagPipeline(payload) {
  return researchRequest("/api/research/rag-eval", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function auditAiSafety(payload) {
  return researchRequest("/api/research/safety", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function processMultilingualQuery(payload) {
  return researchRequest("/api/research/multilingual", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runAiBenchmarks(payload) {
  return researchRequest("/api/research/benchmarks", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runEfficientInference(payload) {
  return researchRequest("/api/research/inference", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listExperiments(params = {}) {
  const qs = new URLSearchParams();
  if (params.runType) qs.set("runType", params.runType);
  if (params.experimentName) qs.set("experimentName", params.experimentName);
  const q = qs.toString();
  return researchRequest(`/api/research/experiments${q ? `?${q}` : ""}`);
}

export function logExperiment(payload) {
  return researchRequest("/api/research/experiments", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function compareExperiments(runIds) {
  return researchRequest("/api/research/experiments/compare", {
    method: "POST",
    body: JSON.stringify({ runIds }),
  });
}

export function deleteExperiment(runId) {
  return researchRequest(`/api/research/experiments/${encodeURIComponent(runId)}`, {
    method: "DELETE",
  });
}
