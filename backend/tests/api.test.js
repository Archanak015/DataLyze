const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const http = require("node:http");

const { app } = require("../src/server");
const { safeJsonParse } = require("../src/utils/safeJson");

const USERS_FILE = path.join(__dirname, "..", "data", "users.json");
const UPLOAD_DIR = path.join(__dirname, "..", "uploads");

let server;
let baseUrl;
let originalUsersSnapshot = null;

function requestJson(method, urlPath, body = null, headers = {}) {
    return new Promise((resolve, reject) => {
        const payload = body ? JSON.stringify(body) : null;
        const req = http.request(
            `${baseUrl}${urlPath}`,
            {
                method,
                headers: {
                    ...(payload ? { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(payload) } : {}),
                    ...headers
                }
            },
            (res) => {
                let raw = "";
                res.on("data", (chunk) => { raw += chunk; });
                res.on("end", () => {
                    let parsed = null;
                    try { parsed = JSON.parse(raw); } catch { parsed = raw; }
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
    if (fs.existsSync(USERS_FILE)) {
        originalUsersSnapshot = fs.readFileSync(USERS_FILE, "utf8");
    }
    await new Promise((resolve) => {
        server = app.listen(0, "127.0.0.1", () => {
            const addr = server.address();
            baseUrl = `http://127.0.0.1:${addr.port}`;
            resolve();
        });
    });
});

test.after(async () => {
    if (server) {
        await new Promise((resolve) => server.close(resolve));
    }
    if (originalUsersSnapshot !== null) {
        fs.writeFileSync(USERS_FILE, originalUsersSnapshot, "utf8");
    }
});

test("safeJsonParse converts NaN and Infinity literals to null", () => {
    const parsed = safeJsonParse('{"a": NaN, "b": [Infinity, -Infinity, 42]}');
    assert.deepEqual(parsed, { a: null, b: [null, null, 42] });
});

test("GET /api/health returns service status", async () => {
    const res = await requestJson("GET", "/api/health");
    assert.equal(res.status, 200);
    assert.equal(res.body.success, true);
    assert.equal(res.body.server, "Node.js + Express");
});

test("Authentication flow: demo login, /me protection, register and login", async () => {
    const unauth = await requestJson("GET", "/api/auth/me");
    assert.equal(unauth.status, 401);

    const badToken = await requestJson("GET", "/api/auth/me", null, {
        Authorization: "Bearer invalid.jwt.token"
    });
    assert.equal(badToken.status, 401);

    const demo = await requestJson("POST", "/api/auth/demo");
    assert.equal(demo.status, 200);
    assert.equal(demo.body.success, true);
    assert.ok(demo.body.token);

    const me = await requestJson("GET", "/api/auth/me", null, {
        Authorization: `Bearer ${demo.body.token}`
    });
    assert.equal(me.status, 200);
    assert.equal(me.body.user.email, "demo@datalyze.ai");

    const uniqueEmail = `phase1_${Date.now()}@datalyze.test`;
    const reg = await requestJson("POST", "/api/auth/register", {
        name: "Phase1 Tester",
        email: uniqueEmail,
        password: "secret123"
    });
    assert.equal(reg.status, 201);
    assert.equal(reg.body.success, true);

    const login = await requestJson("POST", "/api/auth/login", {
        email: uniqueEmail,
        password: "secret123"
    });
    assert.equal(login.status, 200);
    assert.equal(login.body.user.email, uniqueEmail);
});

test("SQLite connector endpoints test connection, list tables, and query with limit", async () => {
    const testRes = await requestJson("POST", "/api/sql/test", {
        type: "sqlite",
        config: { path: "sample" }
    });
    assert.equal(testRes.status, 200);
    assert.equal(testRes.body.success, true);

    const tablesRes = await requestJson("POST", "/api/sql/tables", {
        type: "sqlite",
        config: { path: "sample" }
    });
    assert.equal(tablesRes.status, 200);
    assert.ok(tablesRes.body.tables.includes("sales_orders"));

    const queryRes = await requestJson("POST", "/api/sql/query", {
        type: "sqlite",
        config: { path: "sample" },
        query: "SELECT order_id, revenue, category FROM sales_orders ORDER BY order_id",
        limit: 3
    });
    assert.equal(queryRes.status, 200);
    assert.equal(queryRes.body.rowCount, 3);
    assert.deepEqual(queryRes.body.columns, ["order_id", "revenue", "category"]);
});

test("Security guards reject path traversal, unsafe SQL table names, and non-allowlisted raw Git URLs", async () => {
    const traversal = await requestJson("POST", "/api/analyze", {
        filePath: "../../package.json"
    });
    assert.equal(traversal.status, 403);

    const sqlInject = await requestJson("POST", "/api/sql/analyze", {
        type: "sqlite",
        config: { path: "sample" },
        tableName: "sales_orders; DROP TABLE customers"
    });
    assert.equal(sqlInject.status, 400);

    const ssrf = await requestJson("POST", "/api/git/analyze-raw", {
        rawUrl: "http://127.0.0.1:5000/api/health"
    });
    assert.equal(ssrf.status, 400);

    const notFound = await requestJson("GET", "/api/does-not-exist");
    assert.equal(notFound.status, 404);
});

test("CSV multipart upload triggers Python analytics pipeline and cleans up", async () => {
    const csvContent = "department,revenue,units\nEngineering,12000,4\nSales,18000,7\nMarketing,9500,3\nSales,21000,8\n";
    const formData = new FormData();
    formData.append("files", new Blob([csvContent], { type: "text/csv" }), "phase1_sample.csv");

    let uploadedFilename = null;
    try {
        const response = await fetch(`${baseUrl}/api/upload`, {
            method: "POST",
            body: formData
        });
        const payload = await response.json();
        assert.equal(response.status, 200);
        assert.equal(payload.success, true);
        assert.equal(payload.count, 1);
        assert.equal(payload.data.profile.rows, 4);
        assert.ok(payload.data.results.statistical_analysis.success);
        uploadedFilename = payload.file?.filename || null;
    } finally {
        if (uploadedFilename) {
            const p = path.join(UPLOAD_DIR, uploadedFilename);
            if (fs.existsSync(p)) fs.unlinkSync(p);
        }
    }
});
