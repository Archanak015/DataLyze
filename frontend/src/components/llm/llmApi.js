const API_URL =
  (typeof import.meta !== "undefined" &&
    import.meta.env &&
    import.meta.env.VITE_API_BASE_URL) ||
  "http://localhost:5000";

function getAuthHeaders(extra = {}) {
  const token =
    typeof localStorage !== "undefined" ? localStorage.getItem("datalyze_token") : null;
  return {
    "Content-Type": "application/json",
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...extra,
  };
}

async function llmRequest(path, options = {}) {
  const headers = getAuthHeaders(options.headers || {});
  const res = await fetch(`${API_URL}${path}`, {
    ...options,
    headers,
  });
  const data = await res.json();
  if (!res.ok || data.success === false) {
    throw new Error(data.error || data.message || `LLM request failed (${res.status})`);
  }
  return data;
}

/**
 * Parses an accumulated SSE buffer into complete JSON events plus leftover buffer.
 */
export function parseSseBuffer(buffer) {
  const normalized = String(buffer || "").replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const events = [];

  for (const block of blocks) {
    const dataLines = block
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trim());
    if (dataLines.length === 0) continue;
    const rawJson = dataLines.join("\n");
    try {
      events.push(JSON.parse(rawJson));
    } catch {
      events.push({ type: "delta", delta: rawJson });
    }
  }

  return { events, remainder };
}

export function getLlmProviders() {
  return llmRequest("/api/llm/providers");
}

export function updateLlmConfig(payload) {
  return llmRequest("/api/llm/config", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listLlmPrompts() {
  return llmRequest("/api/llm/prompts");
}

export function getLlmObservability() {
  return llmRequest("/api/llm/observability");
}

export function listLlmConversations() {
  return llmRequest("/api/llm/conversations");
}

export function getLlmConversation(sessionId) {
  return llmRequest(`/api/llm/conversations/${encodeURIComponent(sessionId)}`);
}

export function deleteLlmConversation(sessionId) {
  return llmRequest(`/api/llm/conversations/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
}

export function summarizeLlmDataset(payload) {
  return llmRequest("/api/llm/summarize", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function explainLlmChart(payload) {
  return llmRequest("/api/llm/explain-chart", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function generateLlmReport(payload) {
  return llmRequest("/api/llm/report", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function analyzeLlmTrends(payload) {
  return llmRequest("/api/llm/trends", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function generateLlmRecommendations(payload) {
  return llmRequest("/api/llm/recommendations", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function sendLlmChat(payload) {
  return llmRequest("/api/llm/chat", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

/**
 * Streams conversational AI chat over Server-Sent Events from POST /api/llm/chat/stream.
 */
export async function streamLlmChat(payload, callbacks = {}) {
  const { onMeta, onDelta, onDone, onError, signal } = callbacks;
  const response = await fetch(`${API_URL}/api/llm/chat/stream`, {
    method: "POST",
    headers: getAuthHeaders({ Accept: "text/event-stream" }),
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok || !response.body) {
    let message = `Streaming chat failed (${response.status})`;
    try {
      const errJson = await response.json();
      message = errJson.error || errJson.message || message;
    } catch {
      // Ignore non-JSON error body
    }
    throw new Error(message);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let donePayload = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parsed = parseSseBuffer(buffer);
    buffer = parsed.remainder;

    for (const evt of parsed.events) {
      if (evt.type === "meta" && onMeta) onMeta(evt);
      else if (evt.type === "delta" && onDelta) onDelta(evt.text ?? evt.delta ?? "", evt);
      else if (evt.type === "done") {
        donePayload = evt;
        if (onDone) onDone(evt);
      } else if (evt.type === "error") {
        const err = new Error(evt.error || "Stream error");
        if (onError) onError(err);
        throw err;
      }
    }
  }

  if (buffer.trim()) {
    const tail = parseSseBuffer(`${buffer}\n\n`);
    for (const evt of tail.events) {
      if (evt.type === "done") {
        donePayload = evt;
        if (onDone) onDone(evt);
      } else if (evt.type === "delta" && onDelta) {
        onDelta(evt.delta || "", evt);
      }
    }
  }

  return donePayload;
}
