const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const http = require("node:http");

const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "datalyze-rag-api-test-"));
process.env.DATALYZE_RAG_OBS_PATH = path.join(tempDir, "rag_obs.json");
process.env.DATALYZE_RAG_MEDIA_DIR = path.join(tempDir, "rag_media");
process.env.DATALYZE_RAG_CONFIG_PATH = path.join(tempDir, "rag_cfg.json");
process.env.DATALYZE_RAG_VECTOR_DIR = path.join(tempDir, "rag_vectors");
process.env.DATALYZE_RAG_DOCS_PATH = path.join(tempDir, "rag_docs.json");
process.env.DATALYZE_RAG_COLLECTIONS_PATH = path.join(tempDir, "rag_cols.json");
process.env.DATALYZE_RAG_SEARCH_HISTORY_PATH = path.join(tempDir, "rag_hist.json");
process.env.DATALYZE_LLM_OBS_PATH = path.join(tempDir, "llm_obs.json");
process.env.DATALYZE_LLM_CONFIG_PATH = path.join(tempDir, "llm_cfg.json");
process.env.LLM_DEFAULT_PROVIDER = "grounded_analyst";

const { app } = require("../src/server");
const { RAG_UPLOAD_DIR } = require("../src/services/ragService");

let server;
let baseUrl;
const createdDocFilePaths = [];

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
  for (const fp of createdDocFilePaths) {
    try {
      if (fp && fs.existsSync(fp)) fs.unlinkSync(fp);
    } catch {}
  }
  fs.rmSync(tempDir, { recursive: true, force: true });
  for (const k of [
    "DATALYZE_RAG_OBS_PATH",
    "DATALYZE_RAG_MEDIA_DIR",
    "DATALYZE_RAG_CONFIG_PATH",
    "DATALYZE_RAG_VECTOR_DIR",
    "DATALYZE_RAG_DOCS_PATH",
    "DATALYZE_RAG_COLLECTIONS_PATH",
    "DATALYZE_RAG_SEARCH_HISTORY_PATH",
    "DATALYZE_LLM_OBS_PATH",
    "DATALYZE_LLM_CONFIG_PATH",
    "LLM_DEFAULT_PROVIDER",
  ]) {
    delete process.env[k];
  }
});

test("RAG API end-to-end: upload, index, collections, search, chat, intelligence, compare, FAISS reindex & observability", async () => {
  const colRes = await requestHttp("POST", "/api/rag/collections", {
    name: "Research Papers",
    description: "RAG benchmark test collection",
    shared: true,
  });
  assert.equal(colRes.status, 200);
  assert.equal(colRes.body.collection.id, "research_papers");

  const form = new FormData();
  form.append("collection", "research_papers");
  form.append("category", "research");
  form.append("tags", "churn,revenue");
  form.append(
    "files",
    new Blob(
      [
        "# Q2 Churn Study\nEnterprise customer churn fell by 14% while ARR reached $4.2 million.\n" +
          "Key recommendation: expand automated renewal alerts to mitigate mid-market risk.\n",
      ],
      { type: "text/markdown" }
    ),
    "churn_study.md"
  );
  form.append(
    "files",
    new Blob(
      [
        "Q2 Revenue Overview\nNorth America revenue expanded 22% to $3.1 million driven by Enterprise AI Copilot adoption.\n",
      ],
      { type: "text/plain" }
    ),
    "revenue_overview.txt"
  );

  const upResp = await fetch(`${baseUrl}/api/rag/upload`, {
    method: "POST",
    body: form,
  });
  const upJson = await upResp.json();
  assert.equal(upResp.status, 200);
  assert.equal(upJson.success, true);
  assert.equal(upJson.indexed_count, 2);
  for (const d of upJson.indexed) {
    createdDocFilePaths.push(d.file_path);
  }

  const doc1 = upJson.indexed[0].doc_id;
  const doc2 = upJson.indexed[1].doc_id;

  const listRes = await requestHttp("GET", "/api/rag/documents?collection=research_papers");
  assert.equal(listRes.status, 200);
  assert.equal(listRes.body.documents.length, 2);

  const previewRes = await requestHttp("GET", `/api/rag/documents/${doc1}/preview`);
  assert.equal(previewRes.status, 200);
  assert.ok(previewRes.rawText.includes("Enterprise customer churn"));

  const searchRes = await requestHttp("POST", "/api/rag/search", {
    query: "customer churn decline",
    collection: "research_papers",
    mode: "hybrid",
  });
  assert.equal(searchRes.status, 200);
  assert.ok(searchRes.body.results.length >= 1);
  assert.ok(searchRes.body.citations.length >= 1);

  const chatRes = await requestHttp("POST", "/api/rag/chat", {
    question: "Which document discusses customer churn and what is the ARR?",
    collection: "research_papers",
    provider: "grounded_analyst",
  });
  assert.equal(chatRes.status, 200);
  assert.ok(chatRes.body.citations.length >= 1);
  assert.ok(chatRes.body.confidence_score > 0.1);
  assert.equal(chatRes.body.citation_verification.verified, true);

  const intelRes = await requestHttp("POST", `/api/rag/documents/${doc1}/intelligence`, {
    provider: "grounded_analyst",
  });
  assert.equal(intelRes.status, 200);
  assert.ok(intelRes.body.executive_summary);
  assert.ok(intelRes.body.kpis.length >= 1);

  const cmpRes = await requestHttp("POST", "/api/rag/compare", {
    docIds: [doc1, doc2],
    provider: "grounded_analyst",
  });
  assert.equal(cmpRes.status, 200);
  assert.ok(cmpRes.body.comparison_markdown);

  const favRes = await requestHttp("POST", `/api/rag/documents/${doc1}/favorite`);
  assert.equal(favRes.status, 200);
  assert.equal(favRes.body.favorite, true);

  const embRes = await requestHttp("GET", "/api/rag/embeddings");
  assert.equal(embRes.status, 200);
  assert.ok(embRes.body.providers.length >= 4);

  const reindexRes = await requestHttp("POST", "/api/rag/vectordb/reindex", {
    collection: "research_papers",
    vectorBackend: "faiss",
  });
  assert.equal(reindexRes.status, 200);
  assert.equal(reindexRes.body.vector_backend, "faiss");
  assert.ok(reindexRes.body.reindexed_chunks >= 2);

  const obsRes = await requestHttp("GET", "/api/rag/observability");
  assert.equal(obsRes.status, 200);
  assert.ok(obsRes.body.totals.operations >= 4);

  const delRes = await requestHttp("DELETE", `/api/rag/documents/${doc2}`);
  assert.equal(delRes.status, 200);
  assert.equal(delRes.body.deleted, true);
});

test("RAG API blocks traversal filePath with 403 and rejects executable disguised as PDF", async () => {
  const traversalRes = await requestHttp("POST", "/api/rag/index", {
    filePath: "../../etc/passwd",
  });
  assert.equal(traversalRes.status, 403);

  const form = new FormData();
  form.append("files", new Blob([Buffer.from("MZ\x90\x00fake-exe")], { type: "application/pdf" }), "malware.pdf");
  const resp = await fetch(`${baseUrl}/api/rag/upload`, { method: "POST", body: form });
  assert.equal(resp.status, 400);
  const body = await resp.json();
  assert.equal(body.success, false);

  // Clean up any leftover malware.pdf written by multer before python validator rejected it
  if (fs.existsSync(RAG_UPLOAD_DIR)) {
    for (const f of fs.readdirSync(RAG_UPLOAD_DIR)) {
      if (f.endsWith("malware.pdf")) {
        fs.unlinkSync(path.join(RAG_UPLOAD_DIR, f));
      }
    }
  }
});
