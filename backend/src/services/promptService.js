const path = require("path");
const fs = require("fs");
const os = require("os");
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

function generateAndAnalyze(promptText, rowCount) {
    return new Promise((resolve, reject) => {
        let textWithCohort = promptText;
        if (rowCount && typeof rowCount === "number") {
            textWithCohort = `${promptText} (generate exactly ${rowCount} records)`;
        }

        const child = spawn(
            pythonPath,
            ["-m", "agents.runner", "--prompt-generate", textWithCohort],
            {
                cwd: mcpServerPath,
                windowsHide: true
            }
        );

        let stdout = "";
        let stderr = "";

        child.stdout.on("data", (data) => {
            stdout += data.toString();
        });

        child.stderr.on("data", (data) => {
            stderr += data.toString();
            console.log(`[Prompt Agent] ${data.toString().trim()}`);
        });

        child.on("close", (code) => {
            if (code !== 0) {
                return reject(new Error(stderr || `Prompt agent exited with code ${code}`));
            }
            try {
                const parsed = safeJsonParse(stdout);
                if (parsed.success === false) {
                    return reject(new Error(parsed.error || "Prompt generation failed"));
                }
                resolve(parsed);
            } catch (err) {
                reject(
                    new Error(
                        `Failed to parse Prompt Agent output: ${stdout}\nError: ${err.message}`
                    )
                );
            }
        });

        child.on("error", reject);
    });
}

function chatWithData(question, filePath = "", summaryObj = null, history = null) {
    return new Promise((resolve, reject) => {
        let tempSummaryFile = null;
        let tempHistoryFile = null;
        const args = ["-m", "agents.runner", "--chat", question];

        if (filePath && fs.existsSync(filePath)) {
            args.push(path.resolve(filePath));
        } else {
            args.push("");
        }

        if (summaryObj) {
            tempSummaryFile = path.join(
                os.tmpdir(),
                `datalyze-chat-summary-${Date.now()}.json`
            );
            fs.writeFileSync(tempSummaryFile, JSON.stringify(summaryObj), "utf8");
            args.push(tempSummaryFile);
        } else {
            args.push("");
        }

        if (history && Array.isArray(history) && history.length > 0) {
            tempHistoryFile = path.join(
                os.tmpdir(),
                `datalyze-chat-history-${Date.now()}.json`
            );
            fs.writeFileSync(tempHistoryFile, JSON.stringify(history), "utf8");
            args.push(tempHistoryFile);
        }

        const child = spawn(pythonPath, args, {
            cwd: mcpServerPath,
            windowsHide: true,
            env: { ...process.env, PYTHONIOENCODING: "utf-8" }
        });

        let stdout = "";
        let stderr = "";

        child.stdout.on("data", (data) => {
            stdout += data.toString("utf8");
        });

        child.stderr.on("data", (data) => {
            stderr += data.toString("utf8");
        });

        const cleanup = () => {
            if (tempSummaryFile && fs.existsSync(tempSummaryFile)) {
                try { fs.unlinkSync(tempSummaryFile); } catch (e) {}
            }
            if (tempHistoryFile && fs.existsSync(tempHistoryFile)) {
                try { fs.unlinkSync(tempHistoryFile); } catch (e) {}
            }
        };

        child.on("close", (code) => {
            cleanup();
            if (code !== 0) {
                return reject(new Error(stderr || `Chat process exited with code ${code}`));
            }
            try {
                const parsed = safeJsonParse(stdout);
                if (parsed.success === false) {
                    return reject(new Error(parsed.error || "Chat failed"));
                }
                resolve(parsed.answer);
            } catch (err) {
                reject(new Error(`Failed to parse chat output: ${stdout}`));
            }
        });

        child.on("error", (err) => {
            cleanup();
            reject(err);
        });
    });
}

module.exports = {
    generateAndAnalyze,
    chatWithData
};
