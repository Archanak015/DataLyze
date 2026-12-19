import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const dlApiPath = path.join(__dirname, "..", "src", "components", "dl", "dlApi.js");
const dlApiCode = fs.readFileSync(dlApiPath, "utf8");

test("dlApi exposes all Phase 3 endpoints and sanitizes modelId download URL", async () => {
  // Stub import.meta.env fallback via dynamic import with replacement
  const runnable = dlApiCode.replace(
    'import.meta.env.VITE_API_BASE_URL || "http://localhost:5000"',
    '"http://localhost:5000"'
  );
  const mod = await import(`data:text/javascript;base64,${Buffer.from(runnable, "utf8").toString("base64")}`);

  assert.equal(typeof mod.trainDlModel, "function");
  assert.equal(typeof mod.evaluateDlModel, "function");
  assert.equal(typeof mod.predictDlModel, "function");
  assert.equal(typeof mod.analyzeSentimentBatch, "function");
  assert.equal(typeof mod.extractTransformerFeatures, "function");
  assert.equal(typeof mod.listDlModels, "function");
  assert.equal(typeof mod.deleteDlModel, "function");

  const url = mod.getDlModelDownloadUrl("dl_nn_test/v1");
  assert.equal(url, "http://localhost:5000/api/dl/models/dl_nn_test%2Fv1/download");
});
