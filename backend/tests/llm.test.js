const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const http = require("node:http");

const tempLlmDir = fs.mkdtempSync(path.join(os.tmpdir(), "datalyze-llm-api-test-"));
process.env.DATALYZE_LLM_CONV_DIR = path.join(tempLlmDir, "conversations");
process.env.DATALYZE_LLM_OBS_PATH = path.join(tempLlmDir, "observability.json");
process.env.DATALYZE_LLM_CONFIG_PATH = path.join(tempLlmDir, "config.json");

const { app } = require("../src/server");
const { createRateLimiter } = require("../src/middleware/rateLimiter");

let server;
let baseUrl;

const SAMPLE_ROWS = [
  { date: "2026-01-05", region: "North", segment: "Enterprise", revenue: 28400, orders: 14 },
  { date: "2026-01-18", region: "South", segment: "Growth", revenue: 14200, orders: 9 },
  { date: "2026-02-04", region: "East", segment: "Enterprise", revenue: 31900, orders: 16 },
  { date: "2026-02-20", region: "West", segment: "Standard", revenue: 6400, orders: 4 },
  { date: "2026-03-08", region: "North", segment: "Enterprise", revenue: 34200, orders: 17 },
  { date: "2026-04-03", region: "West", segment: "Enterprise", revenue: 41500, orders: 21 },
];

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
          } catch {
            // Keep raw string for SSE / text endpoints
          }
          resolve({ status: res.statusCode, headers: res.headers, body: parsed, rawText: text });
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
  fs.rmSync(tempLlmDir, { recursive: true, force: true });
  delete process.env.DATALYZE_LLM_CONV_DIR;
  delete process.env.DATALYZE_LLM_OBS_PATH;
  delete process.env.DATALYZE_LLM_CONFIG_PATH;
});

test("LLM providers, config switch, prompt catalog, summarize, chart explanation, insights, report, chat & SSE stream", async () => {
  const provRes = await requestHttp("GET", "/api/llm/providers");
  assert.equal(provRes.status, 200);
  assert.equal(provRes.body.success, true);
  assert.ok(Array.isArray(provRes.body.providers));
  assert.ok(Array.isArray(provRes.body.models));

  const cfgRes = await requestHttp("POST", "/api/llm/config", {
    provider: "grounded_analyst",
    model: "qwen",
    temperature: 0.25,
    maxTokens: 800,
  });
  assert.equal(cfgRes.status, 200);
  assert.equal(cfgRes.body.active.provider, "grounded_analyst");
  assert.equal(cfgRes.body.active.model, "qwen");

  const promptsRes = await requestHttp("GET", "/api/llm/prompts");
  assert.equal(promptsRes.status, 200);
  assert.ok(promptsRes.body.templates.length >= 8);

  const sumRes = await requestHttp("POST", "/api/llm/summarize", {
    datasetName: "api_sales_test",
    rows: SAMPLE_ROWS,
    provider: "grounded_analyst",
    model: "llama3",
  });
  assert.equal(sumRes.status, 200);
  assert.equal(sumRes.body.success, true);
  assert.equal(sumRes.body.grounded_profile.rows, 6);

  const chartRes = await requestHttp("POST", "/api/llm/explain-chart", {
    datasetName: "api_sales_test",
    rows: SAMPLE_ROWS,
    chartType: "bar",
    xColumn: "region",
    yColumn: "revenue",
    provider: "grounded_analyst",
  });
  assert.equal(chartRes.status, 200);
  assert.equal(chartRes.body.chart_type, "bar");
  assert.ok(chartRes.body.trend_summary);

  const trendsRes = await requestHttp("POST", "/api/llm/trends", {
    datasetName: "api_sales_test",
    rows: SAMPLE_ROWS,
    focus: "trends",
    provider: "grounded_analyst",
  });
  assert.equal(trendsRes.status, 200);
  assert.ok(trendsRes.body.analysis_markdown);

  const recRes = await requestHttp("POST", "/api/llm/recommendations", {
    datasetName: "api_sales_test",
    rows: SAMPLE_ROWS,
    provider: "grounded_analyst",
  });
  assert.equal(recRes.status, 200);
  assert.ok(Array.isArray(recRes.body.opportunities));

  const reportRes = await requestHttp("POST", "/api/llm/report", {
    datasetName: "api_sales_test",
    rows: SAMPLE_ROWS,
    reportType: "executive_summary",
    provider: "grounded_analyst",
  });
  assert.equal(reportRes.status, 200);
  assert.match(reportRes.body.report_markdown, /Executive Summary Report/);

  const sessionId = "llm_api_session_1";
  const chatRes = await requestHttp("POST", "/api/llm/chat", {
    sessionId,
    question: "Summarize this dataset",
    datasetName: "api_sales_test",
    rows: SAMPLE_ROWS,
    provider: "grounded_analyst",
    model: "mistral",
  });
  assert.equal(chatRes.status, 200);
  assert.equal(chatRes.body.session_id, sessionId);
  assert.ok(chatRes.body.answer);

  const streamRes = await requestHttp("POST", "/api/llm/chat/stream", {
    sessionId,
    question: "Explain anomalies",
    datasetName: "api_sales_test",
    rows: SAMPLE_ROWS,
    provider: "grounded_analyst",
    model: "phi",
  });
  assert.equal(streamRes.status, 200);
  assert.match(String(streamRes.headers["content-type"] || ""), /text\/event-stream/);
  assert.match(streamRes.rawText, /"type":\s*"meta"/);
  assert.match(streamRes.rawText, /"type":\s*"done"/);

  const convList = await requestHttp("GET", "/api/llm/conversations");
  assert.equal(convList.status, 200);
  assert.ok(convList.body.conversations.some((c) => c.session_id === sessionId));

  const convOne = await requestHttp("GET", `/api/llm/conversations/${sessionId}`);
  assert.equal(convOne.status, 200);
  const convMsgs = convOne.body.conversation?.messages || convOne.body.messages;
  assert.equal(convMsgs.length, 4);

  const obsRes = await requestHttp("GET", "/api/llm/observability");
  assert.equal(obsRes.status, 200);
  assert.ok(obsRes.body.totals.calls >= 6);

  const delRes = await requestHttp("DELETE", `/api/llm/conversations/${sessionId}`);
  assert.equal(delRes.status, 200);
  assert.equal(delRes.body.deleted, true);
});

test("LLM routes block unsafe filePath outside uploads and rate limiter enforces 429", async () => {
  const traversalRes = await requestHttp("POST", "/api/llm/summarize", {
    filePath: "../../etc/passwd",
  });
  assert.equal(traversalRes.status, 403);

  const limiter = createRateLimiter({ windowMs: 2000, max: 2 });
  let statusCodes = [];
  for (let i = 0; i < 3; i += 1) {
    let code = 200;
    const req = { headers: {}, socket: { remoteAddress: "127.0.0.99" } };
    const res = {
      setHeader() {},
      status(s) {
        code = s;
        return this;
      },
      json() {},
    };
    limiter(req, res, () => {});
    statusCodes.push(code);
  }
  assert.deepEqual(statusCodes, [200, 200, 429]);
});
