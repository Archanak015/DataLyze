const API_URL =
  (typeof import.meta !== "undefined" &&
    import.meta.env &&
    import.meta.env.VITE_API_BASE_URL) ||
  "http://localhost:5000";

async function nl2sqlRequest(path, options = {}) {
  const token =
    typeof localStorage !== "undefined" ? localStorage.getItem("datalyze_token") : null;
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
    throw new Error(data.error || data.message || `NL2SQL request failed (${res.status})`);
  }
  return data;
}

const SQL_KEYWORDS = new Set([
  "SELECT", "FROM", "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "CROSS", "ON",
  "GROUP", "BY", "HAVING", "ORDER", "ASC", "DESC", "LIMIT", "OFFSET", "WITH", "AS",
  "AND", "OR", "NOT", "IN", "BETWEEN", "LIKE", "IS", "NULL", "OVER", "PARTITION",
  "DISTINCT", "CASE", "WHEN", "THEN", "ELSE", "END", "UNION", "ALL", "EXISTS",
]);

const SQL_FUNCTIONS = new Set([
  "SUM", "AVG", "COUNT", "MIN", "MAX", "ROUND", "COALESCE", "ROW_NUMBER", "RANK", "DENSE_RANK",
]);

/**
 * Tokenizes SQL into typed spans (`keyword`, `function`, `string`, `number`, `comment`, `text`)
 * so the SQL Editor can render clean syntax highlighting without raw HTML injection.
 */
export function tokenizeSqlForHighlight(sql) {
  const src = String(sql || "");
  if (!src) return [];
  const pattern = /(--[^\n]*|\/\*[\s\S]*?\*\/|'(?:''|[^'])*'|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
  const tokens = [];
  let lastIdx = 0;
  let match;

  while ((match = pattern.exec(src)) !== null) {
    if (match.index > lastIdx) {
      tokens.push({ type: "text", value: src.slice(lastIdx, match.index) });
    }
    const raw = match[0];
    let type = "text";
    if (raw.startsWith("--") || raw.startsWith("/*")) {
      type = "comment";
    } else if (raw.startsWith("'")) {
      type = "string";
    } else if (/^\d/.test(raw)) {
      type = "number";
    } else {
      const upper = raw.toUpperCase();
      if (SQL_KEYWORDS.has(upper)) type = "keyword";
      else if (SQL_FUNCTIONS.has(upper)) type = "function";
    }
    tokens.push({ type, value: raw });
    lastIdx = pattern.lastIndex;
  }

  if (lastIdx < src.length) {
    tokens.push({ type: "text", value: src.slice(lastIdx) });
  }
  return tokens;
}

export function askNl2Sql(payload) {
  return nl2sqlRequest("/api/nl2sql/ask", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function generateSql(payload) {
  return nl2sqlRequest("/api/nl2sql/generate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function validateSql(payload) {
  return nl2sqlRequest("/api/nl2sql/validate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function executeSql(payload) {
  return nl2sqlRequest("/api/nl2sql/execute", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function explainSql(payload) {
  return nl2sqlRequest("/api/nl2sql/explain", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function optimizeSql(payload) {
  return nl2sqlRequest("/api/nl2sql/optimize", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function visualizeSql(payload) {
  return nl2sqlRequest("/api/nl2sql/visualize", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function inspectSqlSchema(payload) {
  return nl2sqlRequest("/api/nl2sql/schema", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listSqlConnections() {
  return nl2sqlRequest("/api/nl2sql/connections");
}

export function saveSqlConnection(payload) {
  return nl2sqlRequest("/api/nl2sql/connections", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function testSqlConnection(payload) {
  return nl2sqlRequest("/api/nl2sql/connections/test", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function deleteSqlConnection(id) {
  return nl2sqlRequest(`/api/nl2sql/connections/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

export function listSqlHistory() {
  return nl2sqlRequest("/api/nl2sql/history");
}

export function clearSqlHistory() {
  return nl2sqlRequest("/api/nl2sql/history", { method: "DELETE" });
}

export function listSavedSqlQueries() {
  return nl2sqlRequest("/api/nl2sql/saved");
}

export function saveSqlQuery(payload) {
  return nl2sqlRequest("/api/nl2sql/saved", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function deleteSavedSqlQuery(id) {
  return nl2sqlRequest(`/api/nl2sql/saved/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

export function getNl2SqlObservability() {
  return nl2sqlRequest("/api/nl2sql/observability");
}
