const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const http = require("node:http");

const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "datalyze-nl2sql-api-test-"));
process.env.DATALYZE_NL2SQL_AUDIT_PATH = path.join(tempDir, "audit.json");
process.env.DATALYZE_NL2SQL_CONN_PATH = path.join(tempDir, "conns.json");
process.env.DATALYZE_NL2SQL_HISTORY_PATH = path.join(tempDir, "history.json");
process.env.DATALYZE_NL2SQL_SAVED_PATH = path.join(tempDir, "saved.json");
process.env.DATALYZE_NL2SQL_MEMORY_DIR = path.join(tempDir, "memory");
process.env.DATALYZE_NL2SQL_OBS_PATH = path.join(tempDir, "obs.json");
process.env.DATALYZE_LLM_OBS_PATH = path.join(tempDir, "llm_obs.json");
process.env.DATALYZE_LLM_CONFIG_PATH = path.join(tempDir, "llm_cfg.json");

const { app } = require("../src/server");

let server;
let baseUrl;

function requestHttp(method, urlPath, body = null) {
  return new Promise((resolve, reject) => {
    const payload = body ? JSON.stringify(body) : null;
    const req = http.request(
      `${baseUrl}${urlPath}`,
      {
        method,
        headers: payload
          ? { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(payload) }
          : {},
      },
      (res) => {
        const chunks = [];
        res.on("data", (c) => chunks.push(c));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          let parsed = text;
          try {
            parsed = JSON.parse(text);
          } catch {}
          resolve({ status: res.statusCode, headers: res.headers, body: parsed });
        });
      }
    );
    req.on("error", reject);
    if (payload) req.write(payload);
    req.end();
  });
}

test.before(async () => {
  await new Promise((resolve) => {
    server = app.listen(0, "127.0.0.1", () => {
      baseUrl = `http://127.0.0.1:${server.address().port}`;
      resolve();
    });
  });
});

test.after(async () => {
  if (server) {
    await new Promise((resolve) => server.close(resolve));
  }
  fs.rmSync(tempDir, { recursive: true, force: true });
  delete process.env.DATALYZE_NL2SQL_AUDIT_PATH;
  delete process.env.DATALYZE_NL2SQL_CONN_PATH;
  delete process.env.DATALYZE_NL2SQL_HISTORY_PATH;
  delete process.env.DATALYZE_NL2SQL_SAVED_PATH;
  delete process.env.DATALYZE_NL2SQL_MEMORY_DIR;
  delete process.env.DATALYZE_NL2SQL_OBS_PATH;
  delete process.env.DATALYZE_LLM_OBS_PATH;
  delete process.env.DATALYZE_LLM_CONFIG_PATH;
});

test("NL2SQL API end-to-end: connections, schema, ask, generate, validate, execute, explain, optimize, visualize, history, saved & observability", async () => {
  const connsRes = await requestHttp("GET", "/api/nl2sql/connections");
  assert.equal(connsRes.status, 200);
  assert.ok(connsRes.body.connections.some((c) => c.id === "sample_ecommerce"));

  const testConnRes = await requestHttp("POST", "/api/nl2sql/connections/test", {
    connectionId: "sample_ecommerce",
  });
  assert.equal(testConnRes.status, 200);
  assert.equal(testConnRes.body.success, true);

  const schemaRes = await requestHttp("POST", "/api/nl2sql/schema", {
    connectionId: "sample_ecommerce",
  });
  assert.equal(schemaRes.status, 200);
  assert.equal(schemaRes.body.table_count, 3);
  assert.ok(Array.isArray(schemaRes.body.relationships));

  const askRes = await requestHttp("POST", "/api/nl2sql/ask", {
    connectionId: "sample_ecommerce",
    question: "Show total revenue by category top 5",
    provider: "grounded_analyst",
  });
  assert.equal(askRes.status, 200);
  assert.equal(askRes.body.success, true);
  assert.ok(askRes.body.rows.length > 0);
  assert.ok(askRes.body.visualization.recommended_chart);
  assert.ok(askRes.body.explanation.plain_english);
  assert.ok(askRes.body.optimization.efficiency_score >= 10);

  const genRes = await requestHttp("POST", "/api/nl2sql/generate", {
    connectionId: "sample_ecommerce",
    question: "Show monthly revenue trend",
    provider: "grounded_analyst",
  });
  assert.equal(genRes.status, 200);
  assert.match(genRes.body.sql, /SELECT/i);

  const badValRes = await requestHttp("POST", "/api/nl2sql/validate", {
    connectionId: "sample_ecommerce",
    sql: "DROP TABLE sales_orders;",
  });
  assert.equal(badValRes.status, 200);
  assert.equal(badValRes.body.valid, false);

  const execRes = await requestHttp("POST", "/api/nl2sql/execute", {
    connectionId: "sample_ecommerce",
    sql: "SELECT category, SUM(revenue) AS total_rev FROM sales_orders GROUP BY category ORDER BY total_rev DESC;",
  });
  assert.equal(execRes.status, 200);
  assert.ok(execRes.body.rows.length >= 3);

  const expRes = await requestHttp("POST", "/api/nl2sql/explain", {
    connectionId: "sample_ecommerce",
    sql: "SELECT category, SUM(revenue) AS total_rev FROM sales_orders GROUP BY category;",
    provider: "grounded_analyst",
  });
  assert.equal(expRes.status, 200);
  assert.ok(expRes.body.plain_english);

  const optRes = await requestHttp("POST", "/api/nl2sql/optimize", {
    connectionId: "sample_ecommerce",
    sql: "SELECT * FROM sales_orders WHERE city LIKE '%bai';",
  });
  assert.equal(optRes.status, 200);
  assert.ok(optRes.body.warnings.length >= 1);

  const vizRes = await requestHttp("POST", "/api/nl2sql/visualize", {
    rows: execRes.body.rows,
    question: "Compare revenue across categories",
  });
  assert.equal(vizRes.status, 200);
  assert.equal(vizRes.body.recommended_chart, "bar");

  const saveRes = await requestHttp("POST", "/api/nl2sql/saved", {
    title: "Revenue by Category",
    sql: "SELECT category, SUM(revenue) AS total_rev FROM sales_orders GROUP BY category;",
    connectionId: "sample_ecommerce",
  });
  assert.equal(saveRes.status, 200);
  const savedId = saveRes.body.query.id;

  const listSavedRes = await requestHttp("GET", "/api/nl2sql/saved");
  assert.equal(listSavedRes.status, 200);
  assert.ok(listSavedRes.body.saved.some((q) => q.id === savedId));

  const delSavedRes = await requestHttp("DELETE", `/api/nl2sql/saved/${savedId}`);
  assert.equal(delSavedRes.status, 200);

  const histRes = await requestHttp("GET", "/api/nl2sql/history");
  assert.equal(histRes.status, 200);
  assert.ok(histRes.body.history.length >= 2);

  const obsRes = await requestHttp("GET", "/api/nl2sql/observability");
  assert.equal(obsRes.status, 200);
  assert.ok(obsRes.body.totals.queries >= 2);
  assert.ok(Array.isArray(obsRes.body.audit_logs));
});

test("NL2SQL API rejects unsafe SQLite path traversal with 403 and blocks DROP execution", async () => {
  const traversalRes = await requestHttp("POST", "/api/nl2sql/schema", {
    connectionConfig: { type: "sqlite", path: "../../etc/passwd" },
  });
  assert.equal(traversalRes.status, 403);

  const dropExecRes = await requestHttp("POST", "/api/nl2sql/execute", {
    connectionId: "sample_ecommerce",
    sql: "DROP TABLE customers;",
  });
  assert.equal(dropExecRes.status, 400);
  assert.equal(dropExecRes.body.success, false);
});
