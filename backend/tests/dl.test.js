const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const http = require("node:http");

const tempDlDir = fs.mkdtempSync(path.join(os.tmpdir(), "datalyze-dl-api-test-"));
process.env.DATALYZE_DL_MODELS_DIR = tempDlDir;

const { app } = require("../src/server");

let server;
let baseUrl;

const TABULAR_ROWS = Array.from({ length: 20 }, (_, i) => {
    const spend = 1000 + i * 400;
    const visits = 60 + i * 12;
    return {
        region: i % 2 === 0 ? "North" : "South",
        spend,
        visits,
        revenue: spend * 2.5 + visits * 35
    };
});

function requestHttp(method, urlPath, body = null) {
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
                const chunks = [];
                res.on("data", (c) => chunks.push(c));
                res.on("end", () => {
                    const buf = Buffer.concat(chunks);
                    const text = buf.toString("utf8");
                    let parsed = text;
                    try { parsed = JSON.parse(text); } catch {}
                    resolve({ status: res.statusCode, headers: res.headers, body: parsed, buffer: buf });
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
    fs.rmSync(tempDlDir, { recursive: true, force: true });
    delete process.env.DATALYZE_DL_MODELS_DIR;
});

test("DL API end-to-end: train neural network, evaluate, predict, download .pt, and delete", async () => {
    const trainRes = await requestHttp("POST", "/api/dl/train", {
        taskType: "nn_regression",
        datasetName: "dl_api_test.csv",
        targetColumn: "revenue",
        rows: TABULAR_ROWS,
        hiddenLayers: [32, 16],
        epochs: 12,
        patience: 5
    });
    assert.equal(trainRes.status, 200);
    assert.equal(trainRes.body.success, true);
    const modelId = trainRes.body.model_id;
    assert.ok(modelId);

    const evalRes = await requestHttp("GET", `/api/dl/models/${encodeURIComponent(modelId)}/evaluate`);
    assert.equal(evalRes.status, 200);
    assert.equal(evalRes.body.model_id, modelId);

    const predRes = await requestHttp("POST", "/api/dl/predict", {
        modelId,
        records: [{ region: "North", spend: 5000, visits: 200 }]
    });
    assert.equal(predRes.status, 200);
    assert.equal(typeof predRes.body.predictions[0].prediction, "number");

    const listRes = await requestHttp("GET", "/api/dl/models");
    assert.equal(listRes.status, 200);
    assert.ok(listRes.body.models.some((m) => m.model_id === modelId));

    const dlRes = await requestHttp("GET", `/api/dl/models/${encodeURIComponent(modelId)}/download`);
    assert.equal(dlRes.status, 200);
    assert.ok(dlRes.buffer.length > 100);

    const delRes = await requestHttp("DELETE", `/api/dl/models/${encodeURIComponent(modelId)}`);
    assert.equal(delRes.status, 200);

    const missingRes = await requestHttp("GET", `/api/dl/models/${encodeURIComponent(modelId)}`);
    assert.equal(missingRes.status, 404);
});

test("DL API sentiment batch and Hugging Face transformer feature extraction", async () => {
    const sentRes = await requestHttp("POST", "/api/dl/sentiment", {
        texts: ["Excellent charts and fast engine", "Terrible crash bug"],
        mode: "binary"
    });
    assert.equal(sentRes.status, 200);
    assert.equal(sentRes.body.predictions[0].sentiment, "Positive");
    assert.equal(sentRes.body.predictions[1].sentiment, "Negative");

    const featRes = await requestHttp("POST", "/api/dl/transformers/features", {
        texts: ["Revenue increased rapidly", "System error crashed"],
        modelName: "local-distilbert"
    });
    assert.equal(featRes.status, 200);
    assert.equal(featRes.body.embedding_dim, 64);
});

test("DL API security guards reject unsafe filePath and imageDir traversal", async () => {
    const badPath = await requestHttp("POST", "/api/dl/train", {
        taskType: "nn_regression",
        filePath: "../../package.json",
        targetColumn: "revenue"
    });
    assert.equal(badPath.status, 403);

    const badImgDir = await requestHttp("POST", "/api/dl/train", {
        taskType: "image_classification",
        imageDir: "../../src"
    });
    assert.equal(badImgDir.status, 403);
});
