const path = require("path");
const { spawn } = require("child_process");
const mysql = require("mysql2/promise");
const { Client: PgClient } = require("pg");

const projectRoot = path.resolve(__dirname, "../../../");
const pythonPath = path.join(
    projectRoot,
    "mcp-server",
    "venv",
    "Scripts",
    "python.exe"
);
const mcpServerPath = path.join(projectRoot, "mcp-server");

function runPythonSql(action, dbParam = "sample", query = "", limit = null) {
    return new Promise((resolve, reject) => {
        const args = ["-m", "utils.sql_runner", action, dbParam];
        if (query) {
            args.push(query);
            if (limit !== null && limit !== undefined) {
                args.push(String(limit));
            }
        }

        const child = spawn(pythonPath, args, {
            cwd: mcpServerPath,
            windowsHide: true
        });

        let stdout = "";
        let stderr = "";

        child.stdout.on("data", (data) => {
            stdout += data.toString();
        });

        child.stderr.on("data", (data) => {
            stderr += data.toString();
        });

        child.on("close", (code) => {
            if (code !== 0) {
                return reject(new Error(stderr || `Process exited with code ${code}`));
            }
            try {
                const parsed = JSON.parse(stdout);
                if (parsed.success === false) {
                    return reject(new Error(parsed.error || "SQL runner failed"));
                }
                resolve(parsed);
            } catch (err) {
                reject(new Error(`Failed to parse SQL output: ${stdout}`));
            }
        });

        child.on("error", reject);
    });
}

async function testConnection(type, config = {}) {
    if (type === "sqlite") {
        const dbPath = config.path || "sample";
        const res = await runPythonSql("list_tables", dbPath);
        return { success: true, message: `Connected to SQLite (${res.tables.length} tables found)` };
    }

    if (type === "mysql") {
        const connection = await mysql.createConnection({
            host: config.host || "127.0.0.1",
            port: Number(config.port) || 3306,
            user: config.user || "root",
            password: config.password || "",
            database: config.database
        });
        await connection.ping();
        await connection.end();
        return { success: true, message: "Connected to MySQL successfully" };
    }

    if (type === "postgres") {
        const client = new PgClient({
            host: config.host || "127.0.0.1",
            port: Number(config.port) || 5432,
            user: config.user || "postgres",
            password: config.password || "",
            database: config.database || "postgres",
            ssl: config.ssl ? { rejectUnauthorized: false } : false
        });
        await client.connect();
        await client.query("SELECT 1;");
        await client.end();
        return { success: true, message: "Connected to PostgreSQL successfully" };
    }

    throw new Error(`Unsupported SQL type: ${type}`);
}

async function getTables(type, config = {}) {
    if (type === "sqlite") {
        const dbPath = config.path || "sample";
        const res = await runPythonSql("list_tables", dbPath);
        return res.tables;
    }

    if (type === "mysql") {
        const connection = await mysql.createConnection({
            host: config.host || "127.0.0.1",
            port: Number(config.port) || 3306,
            user: config.user || "root",
            password: config.password || "",
            database: config.database
        });
        const [rows] = await connection.query("SHOW TABLES;");
        await connection.end();
        return rows.map((r) => Object.values(r)[0]);
    }

    if (type === "postgres") {
        const client = new PgClient({
            host: config.host || "127.0.0.1",
            port: Number(config.port) || 5432,
            user: config.user || "postgres",
            password: config.password || "",
            database: config.database || "postgres",
            ssl: config.ssl ? { rejectUnauthorized: false } : false
        });
        await client.connect();
        const res = await client.query(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='public' AND table_type='BASE TABLE';"
        );
        await client.end();
        return res.rows.map((r) => r.table_name);
    }

    throw new Error(`Unsupported SQL type: ${type}`);
}

async function executeQuery(type, config = {}, sqlQuery, limit = 1000) {
    if (type === "sqlite") {
        const dbPath = config.path || "sample";
        const res = await runPythonSql("query", dbPath, sqlQuery, limit);
        return {
            columns: res.columns,
            rows: res.data,
            rowCount: res.rowCount
        };
    }

    if (type === "mysql") {
        const connection = await mysql.createConnection({
            host: config.host || "127.0.0.1",
            port: Number(config.port) || 3306,
            user: config.user || "root",
            password: config.password || "",
            database: config.database
        });
        const [rows, fields] = await connection.query(sqlQuery);
        await connection.end();
        const columns = fields ? fields.map((f) => f.name) : (rows[0] ? Object.keys(rows[0]) : []);
        return {
            columns,
            rows: Array.isArray(rows) ? rows : [],
            rowCount: Array.isArray(rows) ? rows.length : 0
        };
    }

    if (type === "postgres") {
        const client = new PgClient({
            host: config.host || "127.0.0.1",
            port: Number(config.port) || 5432,
            user: config.user || "postgres",
            password: config.password || "",
            database: config.database || "postgres",
            ssl: config.ssl ? { rejectUnauthorized: false } : false
        });
        await client.connect();
        const res = await client.query(sqlQuery);
        await client.end();
        const columns = res.fields ? res.fields.map((f) => f.name) : (res.rows[0] ? Object.keys(res.rows[0]) : []);
        return {
            columns,
            rows: res.rows || [],
            rowCount: res.rowCount || 0
        };
    }

    throw new Error(`Unsupported SQL type: ${type}`);
}

module.exports = {
    testConnection,
    getTables,
    executeQuery
};
