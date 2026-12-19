const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const { spawn } = require("child_process");
const { safeJsonParse } = require("./safeJson");

const projectRoot = path.resolve(__dirname, "../../../");
const pythonPath = path.join(projectRoot, "mcp-server", "venv", "Scripts", "python.exe");
const mcpServerPath = path.join(projectRoot, "mcp-server");
const uploadDir = path.resolve(path.join(projectRoot, "backend", "uploads"));

function validatePathInsideUploads(rawPath, fieldName = "filePath") {
    if (!rawPath) return null;
    const resolved = path.resolve(
        path.isAbsolute(rawPath) ? rawPath : path.join(projectRoot, "backend", rawPath)
    );
    if (!resolved.startsWith(uploadDir + path.sep) && resolved !== uploadDir) {
        const err = new Error(`Access denied: ${fieldName} must be inside backend uploads directory.`);
        err.statusCode = 403;
        throw err;
    }
    return resolved;
}

function runPythonModuleAction(moduleName, action, payload = {}) {
    return new Promise((resolve, reject) => {
        const safePayload = { ...payload };
        if (safePayload.filePath) {
            safePayload.filePath = validatePathInsideUploads(safePayload.filePath, "filePath");
        }
        if (safePayload.imageDir) {
            safePayload.imageDir = validatePathInsideUploads(safePayload.imageDir, "imageDir");
        }
        if (safePayload.imagePath) {
            safePayload.imagePath = validatePathInsideUploads(safePayload.imagePath, "imagePath");
        }

        const tempPath = path.join(
            os.tmpdir(),
            `datalyze-${moduleName.replace(/\./g, "_")}-${action}-${Date.now()}-${crypto.randomBytes(4).toString("hex")}.json`
        );

        try {
            fs.writeFileSync(tempPath, JSON.stringify(safePayload), "utf8");
        } catch (writeErr) {
            return reject(writeErr);
        }

        const child = spawn(
            pythonPath,
            ["-m", moduleName, action, tempPath],
            {
                cwd: mcpServerPath,
                windowsHide: true,
                env: { ...process.env, PYTHONIOENCODING: "utf-8", PYTHONUNBUFFERED: "1" }
            }
        );

        let stdout = "";
        let stderr = "";

        child.stdout.on("data", (chunk) => {
            stdout += chunk.toString("utf8");
        });
        child.stderr.on("data", (chunk) => {
            stderr += chunk.toString("utf8");
        });

        const cleanup = () => {
            try {
                if (fs.existsSync(tempPath)) fs.unlinkSync(tempPath);
            } catch (e) {}
        };

        child.on("close", (code) => {
            cleanup();
            if (code !== 0 && !stdout.trim()) {
                return reject(new Error(stderr || `${moduleName} exited with code ${code}`));
            }
            try {
                const parsed = safeJsonParse(stdout);
                if (parsed.success === false) {
                    const err = new Error(parsed.error || `Action '${action}' failed`);
                    err.statusCode = String(parsed.error || "").toLowerCase().includes("not found") ? 404 : 400;
                    return reject(err);
                }
                resolve(parsed);
            } catch (parseErr) {
                reject(new Error(`Failed to parse ${moduleName} response: ${parseErr.message}\n${stderr}`));
            }
        });

        child.on("error", (err) => {
            cleanup();
            reject(err);
        });
    });
}

module.exports = {
    runPythonModuleAction,
    validatePathInsideUploads,
    mcpServerPath
};
