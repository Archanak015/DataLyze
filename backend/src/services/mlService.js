const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const { spawn } = require("child_process");
const { safeJsonParse } = require("../utils/safeJson");

const projectRoot = path.resolve(__dirname, "../../../");
const pythonPath = path.join(
    projectRoot,
    "mcp-server",
    "venv",
    "Scripts",
    "python.exe"
);
const mcpServerPath = path.join(projectRoot, "mcp-server");
const uploadDir = path.resolve(path.join(projectRoot, "backend", "uploads"));

function validateOptionalFilePath(filePath) {
    if (!filePath) return null;
    const resolved = path.resolve(
        path.isAbsolute(filePath) ? filePath : path.join(projectRoot, "backend", filePath)
    );
    if (!resolved.startsWith(uploadDir + path.sep) && resolved !== uploadDir) {
        const err = new Error("Access denied: filePath must be inside backend uploads directory.");
        err.statusCode = 403;
        throw err;
    }
    return resolved;
}

function runPythonMl(action, payload = {}) {
    return new Promise((resolve, reject) => {
        const safePayload = { ...payload };
        if (safePayload.filePath) {
            safePayload.filePath = validateOptionalFilePath(safePayload.filePath);
        }

        const tempPath = path.join(
            os.tmpdir(),
            `datalyze-ml-${action}-${Date.now()}-${crypto.randomBytes(4).toString("hex")}.json`
        );

        try {
            fs.writeFileSync(tempPath, JSON.stringify(safePayload), "utf8");
        } catch (writeErr) {
            return reject(writeErr);
        }

        const child = spawn(
            pythonPath,
            ["-m", "ml.runner", action, tempPath],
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
                return reject(new Error(stderr || `ML runner exited with code ${code}`));
            }
            try {
                const parsed = safeJsonParse(stdout);
                if (parsed.success === false) {
                    const err = new Error(parsed.error || `ML action '${action}' failed`);
                    if (String(parsed.error || "").toLowerCase().includes("not found")) {
                        err.statusCode = 404;
                    } else {
                        err.statusCode = 400;
                    }
                    return reject(err);
                }
                resolve(parsed);
            } catch (parseErr) {
                reject(new Error(`Failed to parse ML engine response: ${parseErr.message}\n${stderr}`));
            }
        });

        child.on("error", (err) => {
            cleanup();
            reject(err);
        });
    });
}

module.exports = {
    previewDataset: (payload) => runPythonMl("preview", payload),
    trainModel: (payload) => runPythonMl("train", payload),
    predictWithModel: (payload) => runPythonMl("predict", payload),
    recommendWithModel: (payload) => runPythonMl("recommend", payload),
    listModels: () => runPythonMl("list_models", {}),
    getModel: (modelId) => runPythonMl("get_model", { modelId }),
    deleteModel: (modelId) => runPythonMl("delete_model", { modelId })
};
