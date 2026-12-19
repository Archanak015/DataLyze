const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const { spawn } = require("child_process");
const {
    runPythonModuleAction,
    validatePathInsideUploads,
    mcpServerPath
} = require("../utils/pythonRunner");

const pythonPath = path.join(mcpServerPath, "venv", "Scripts", "python.exe");

function streamChat(payload = {}, onEvent, onClose, onError) {
    const safePayload = { ...payload };
    if (safePayload.filePath) {
        safePayload.filePath = validatePathInsideUploads(safePayload.filePath, "filePath");
    }

    const tempPath = path.join(
        os.tmpdir(),
        `datalyze-llm-stream-${Date.now()}-${crypto.randomBytes(4).toString("hex")}.json`
    );
    fs.writeFileSync(tempPath, JSON.stringify(safePayload), "utf8");

    const child = spawn(pythonPath, ["-m", "llm.runner", "chat_stream", tempPath], {
        cwd: mcpServerPath,
        windowsHide: true,
        env: { ...process.env, PYTHONIOENCODING: "utf-8", PYTHONUNBUFFERED: "1" }
    });

    let buffer = "";
    let stderr = "";

    const cleanup = () => {
        try {
            if (fs.existsSync(tempPath)) fs.unlinkSync(tempPath);
        } catch (e) {}
    };

    child.stdout.on("data", (chunk) => {
        buffer += chunk.toString("utf8");
        let idx;
        while ((idx = buffer.indexOf("\n")) !== -1) {
            const line = buffer.slice(0, idx).trim();
            buffer = buffer.slice(idx + 1);
            if (!line) continue;
            try {
                onEvent(JSON.parse(line));
            } catch (e) {}
        }
    });

    child.stderr.on("data", (chunk) => {
        stderr += chunk.toString("utf8");
    });

    child.on("close", (code) => {
        cleanup();
        if (buffer.trim()) {
            try {
                onEvent(JSON.parse(buffer.trim()));
            } catch (e) {}
        }
        if (code !== 0 && stderr) {
            onError(new Error(stderr));
        } else {
            onClose();
        }
    });

    child.on("error", (err) => {
        cleanup();
        onError(err);
    });

    return child;
}

module.exports = {
    chat: (payload) => runPythonModuleAction("llm.runner", "chat", payload),
    streamChat,
    summarize: (payload) => runPythonModuleAction("llm.runner", "summarize", payload),
    explainChart: (payload) => runPythonModuleAction("llm.runner", "explain_chart", payload),
    generateReport: (payload) => runPythonModuleAction("llm.runner", "report", payload),
    analyzeTrends: (payload) => runPythonModuleAction("llm.runner", "trends", payload),
    generateRecommendations: (payload) => runPythonModuleAction("llm.runner", "recommendations", payload),
    listConversations: () => runPythonModuleAction("llm.runner", "list_conversations", {}),
    getConversation: (sessionId) => runPythonModuleAction("llm.runner", "get_conversation", { sessionId }),
    deleteConversation: (sessionId) => runPythonModuleAction("llm.runner", "delete_conversation", { sessionId }),
    getProviders: () => runPythonModuleAction("llm.runner", "providers", {}),
    updateConfig: (payload) => runPythonModuleAction("llm.runner", "config", payload),
    listPrompts: () => runPythonModuleAction("llm.runner", "prompts", {}),
    getObservability: () => runPythonModuleAction("llm.runner", "observability", {})
};
