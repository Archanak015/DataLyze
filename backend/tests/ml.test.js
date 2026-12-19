const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const http = require("node:http");

const tempModelsDir = fs.mkdtempSync(path.join(os.tmpdir(), "datalyze-ml-api-test-"));
process.env.DATALYZE_MODELS_DIR = tempModelsDir;

const { app } = require("../src/server");

let server;
let baseUrl;

const SAMPLE_ROWS = Array.from({ length: 24 }, (_, idx) => {
    const spend = 1000 + idx * 450;
    const visits = 50 + idx * 14;
    const segment = idx % 2 === 0 ? "Enterprise" : "Consumer";
    const revenue = spend * 3.1 + visits * 25 + (segment === "Enterprise" ? 1500 : 200);
    return {
        date: `2026-01-${String((idx % 28) + 1).padStart(2, "0")}`,
        segment,
        spend,
        visits,
        revenue
    };
});

function requestJson(method, urlPath, body = null) {
    return new Promise((resolve, reject) => {
        const payload = body ? JSON.stringify(body) : null;
        const req = http.request(
            `${baseUrl}${urlPath}`,
            {
                method,
                headers: payload
                    ? { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(payload) }
                    : {}
            },
            (res) => {
                let raw = "";
                res.on("data", (c) => { raw += c; });
                res.on("end", () => {
                    let parsed = raw;
                    try { parsed = JSON.parse(raw); } catch {}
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
    fs.rmSync(tempModelsDir, { recursive: true, force: true });
    delete process.env.DATALYZE_MODELS_DIR;
});

test("ML API preprocess-preview profiles dataset and recommends tasks", async () => {
    const res = await requestJson("POST", "/api/ml/preprocess-preview", { rows: SAMPLE_ROWS });
    assert.equal(res.status, 200);
    assert.equal(res.body.success, true);
    assert.equal(res.body.profile.rows, 24);
    assert.ok(res.body.profile.numeric_columns.includes("revenue"));
    assert.ok(res.body.profile.recommended_tasks.includes("regression"));
});

test("ML API lifecycle: train regression, list, predict, download report, and delete", async () => {
    const trainRes = await requestJson("POST", "/api/ml/train", {
        taskType: "regression",
        datasetName: "api_ml_test.csv",
        targetColumn: "revenue",
        rows: SAMPLE_ROWS,
        cvFolds: 3,
        enableTuning: true
    });
    assert.equal(trainRes.status, 200);
    assert.equal(trainRes.body.success, true);
    const modelId = trainRes.body.model_id;
    assert.ok(modelId);

    const listRes = await requestJson("GET", "/api/ml/models");
    assert.equal(listRes.status, 200);
    assert.ok(listRes.body.models.some((m) => m.model_id === modelId));

    const predictRes = await requestJson("POST", "/api/ml/predict", {
        modelId,
        records: [{ date: "2026-02-01", segment: "Enterprise", spend: 6000, visits: 210 }]
    });
    assert.equal(predictRes.status, 200);
    assert.equal(predictRes.body.success, true);
    assert.equal(typeof predictRes.body.predictions[0].prediction, "number");

    const mdReportRes = await requestJson("GET", `/api/ml/models/${encodeURIComponent(modelId)}/report?format=markdown`);
    assert.equal(mdReportRes.status, 200);
    assert.ok(String(mdReportRes.body).includes("DataLyze Automated ML Report"));

    const delRes = await requestJson("DELETE", `/api/ml/models/${encodeURIComponent(modelId)}`);
    assert.equal(delRes.status, 200);

    const getDeleted = await requestJson("GET", `/api/ml/models/${encodeURIComponent(modelId)}`);
    assert.equal(getDeleted.status, 404);
});

test("ML API rejects unsafe filePath traversal and invalid payloads", async () => {
    const badPath = await requestJson("POST", "/api/ml/train", {
        taskType: "regression",
        filePath: "../../package.json",
        targetColumn: "revenue"
    });
    assert.equal(badPath.status, 403);

    const missingBody = await requestJson("POST", "/api/ml/predict", {});
    assert.equal(missingBody.status, 400);
});
