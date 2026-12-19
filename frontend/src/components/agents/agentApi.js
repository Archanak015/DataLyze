const API_URL =
  (typeof import.meta !== "undefined" &&
    import.meta.env &&
    import.meta.env.VITE_API_BASE_URL) ||
  "http://localhost:5000";

async function agentRequest(path, options = {}) {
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
    throw new Error(data.error || data.message || `Agents request failed (${res.status})`);
  }
  return data;
}

/**
 * Pure DAG dependency validation helper used by the drag-and-drop workflow editor.
 */
export function buildSequentialDag(nodes = []) {
  return nodes.map((node, idx) => ({
    task_id: node.task_id || `step_${idx + 1}`,
    agent_id: node.agent_id,
    title: node.title || node.agent_id,
    depends_on: idx === 0 ? [] : [nodes[idx - 1].task_id || `step_${idx}`],
    checkpoint: Boolean(node.checkpoint),
  }));
}

export function getAgentRegistry() {
  return agentRequest("/api/agents/registry");
}

export function getAgentFramework() {
  return agentRequest("/api/agents/framework");
}

export function setAgentFramework(framework) {
  return agentRequest("/api/agents/framework", {
    method: "POST",
    body: JSON.stringify({ framework }),
  });
}

export function createAgentWorkflow(payload) {
  return agentRequest("/api/agents/workflows", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runAgentWorkflow(payload) {
  return agentRequest("/api/agents/workflows/run", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function pauseAgentWorkflow(workflowId) {
  return agentRequest(`/api/agents/workflows/${encodeURIComponent(workflowId)}/pause`, {
    method: "POST",
  });
}

export function resumeAgentWorkflow(workflowId, overrides) {
  return agentRequest(`/api/agents/workflows/${encodeURIComponent(workflowId)}/resume`, {
    method: "POST",
    body: JSON.stringify({ overrides }),
  });
}

export function cancelAgentWorkflow(workflowId) {
  return agentRequest(`/api/agents/workflows/${encodeURIComponent(workflowId)}/cancel`, {
    method: "POST",
  });
}

export function approveAgentWorkflow(workflowId, payload) {
  return agentRequest(`/api/agents/workflows/${encodeURIComponent(workflowId)}/approve`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getAgentWorkflowStatus(workflowId) {
  return agentRequest(`/api/agents/workflows/${encodeURIComponent(workflowId)}`);
}

export function listAgentWorkflowHistory() {
  return agentRequest("/api/agents/workflows");
}

export function getAgentLogs(workflowId) {
  return agentRequest(`/api/agents/workflows/${encodeURIComponent(workflowId)}/logs`);
}

export function getAgentExecutionTrace(workflowId) {
  return agentRequest(`/api/agents/workflows/${encodeURIComponent(workflowId)}/trace`);
}

export function getAgentArtifacts(workflowId) {
  return agentRequest(`/api/agents/workflows/${encodeURIComponent(workflowId)}/artifacts`);
}

export function getAgentMemory(workflowId) {
  const path = workflowId
    ? `/api/agents/workflows/${encodeURIComponent(workflowId)}/memory`
    : "/api/agents/memory";
  return agentRequest(path);
}

export function getAgentObservability() {
  return agentRequest("/api/agents/observability");
}
