const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const http = require("node:http");

const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "datalyze-agents-api-test-"));
process.env.DATALYZE_AGENT_WORKFLOWS_DIR = path.join(tempDir, "workflows");
process.env.DATALYZE_AGENT_LTM_PATH = path.join(tempDir, "ltm.json");
process.env.DATALYZE_AGENT_AUDIT_PATH = path.join(tempDir, "audit.json");
process.env.DATALYZE_AGENT_OBS_PATH = path.join(tempDir, "obs.json");
process.env.DATALYZE_AGENT_CONFIG_PATH = path.join(tempDir, "fw.json");
process.env.DATALYZE_ML_MODELS_DIR = path.join(tempDir, "ml_models");
process.env.DATALYZE_LLM_OBS_PATH = path.join(tempDir, "llm_obs.json");
process.env.DATALYZE_LLM_CONFIG_PATH = path.join(tempDir, "llm_cfg.json");
process.env.LLM_DEFAULT_PROVIDER = "grounded_analyst";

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
          resolve({ status: res.statusCode, body: parsed });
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
  for (const k of [
    "DATALYZE_AGENT_WORKFLOWS_DIR",
    "DATALYZE_AGENT_LTM_PATH",
    "DATALYZE_AGENT_AUDIT_PATH",
    "DATALYZE_AGENT_OBS_PATH",
    "DATALYZE_AGENT_CONFIG_PATH",
    "DATALYZE_ML_MODELS_DIR",
    "DATALYZE_LLM_OBS_PATH",
    "DATALYZE_LLM_CONFIG_PATH",
    "LLM_DEFAULT_PROVIDER",
  ]) {
    delete process.env[k];
  }
});

test("Agents API end-to-end: registry, framework switch, create/run workflow, HITL approve, logs, trace, artifacts, memory & observability", async () => {
  const regRes = await requestHttp("GET", "/api/agents/registry");
  assert.equal(regRes.status, 200);
  assert.ok(regRes.body.agents.length >= 16);

  const fwRes = await requestHttp("POST", "/api/agents/framework", { framework: "langgraph" });
  assert.equal(fwRes.status, 200);
  assert.equal(fwRes.body.active_framework, "langgraph");

  const runRes = await requestHttp("POST", "/api/agents/workflows", {
    goal: "Analyze this sales dataset.",
    requireApproval: true,
    autoRun: true,
  });
  assert.equal(runRes.status, 200);
  assert.equal(runRes.body.workflow.status, "waiting_approval");
  const wfId = runRes.body.workflow.workflow_id;

  const approveRes = await requestHttp("POST", `/api/agents/workflows/${wfId}/approve`, {
    approved: true,
    comment: "Approved ML benchmark step",
    overrides: { reviewer: "qa_lead" },
    autoResume: true,
  });
  assert.equal(approveRes.status, 200);
  assert.equal(approveRes.body.workflow.status, "completed");

  const statusRes = await requestHttp("GET", `/api/agents/workflows/${wfId}`);
  assert.equal(statusRes.status, 200);
  assert.equal(statusRes.body.workflow.status, "completed");

  const traceRes = await requestHttp("GET", `/api/agents/workflows/${wfId}/trace`);
  assert.equal(traceRes.status, 200);
  assert.ok(traceRes.body.events.length >= 5);

  const logsRes = await requestHttp("GET", `/api/agents/workflows/${wfId}/logs`);
  assert.equal(logsRes.status, 200);
  assert.ok(logsRes.body.agent_logs.length >= 5);

  const artRes = await requestHttp("GET", `/api/agents/workflows/${wfId}/artifacts`);
  assert.equal(artRes.status, 200);
  assert.ok(artRes.body.artifacts.executive_report);

  const memRes = await requestHttp("GET", `/api/agents/workflows/${wfId}/memory`);
  assert.equal(memRes.status, 200);
  assert.ok(memRes.body.long_term_memory.length >= 1);

  const histRes = await requestHttp("GET", "/api/agents/workflows");
  assert.equal(histRes.status, 200);
  assert.ok(histRes.body.workflows.some((w) => w.workflow_id === wfId));

  const obsRes = await requestHttp("GET", "/api/agents/observability");
  assert.equal(obsRes.status, 200);
  assert.ok(obsRes.body.totals.workflows >= 1);
  assert.ok(Array.isArray(obsRes.body.audit_logs));
});

test("Agents API pause and cancel lifecycle plus invalid framework error handling", async () => {
  const cRes = await requestHttp("POST", "/api/agents/workflows", {
    goal: "Paused test workflow",
    autoRun: false,
  });
  assert.equal(cRes.status, 200);
  const wfId = cRes.body.workflow.workflow_id;

  const pRes = await requestHttp("POST", `/api/agents/workflows/${wfId}/pause`);
  assert.equal(pRes.status, 200);
  assert.equal(pRes.body.workflow.status, "paused");

  const xRes = await requestHttp("POST", `/api/agents/workflows/${wfId}/cancel`);
  assert.equal(xRes.status, 200);
  assert.equal(xRes.body.workflow.status, "cancelled");

  const badFw = await requestHttp("POST", "/api/agents/framework", { framework: "invalid_fw" });
  assert.equal(badFw.status, 400);
});
