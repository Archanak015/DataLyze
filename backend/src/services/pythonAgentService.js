const { spawn } = require("node:child_process");
const path = require("node:path");
const { safeJsonParse } = require("../utils/safeJson");

function runPythonAgent(filePath) {
    return new Promise((resolve, reject) => {
        const projectRoot = path.resolve(__dirname, "../../../");

        const pythonPath = path.join(
            projectRoot, "mcp-server", "venv", "Scripts", "python.exe"
        );

        const mcpServerPath = path.join(projectRoot, "mcp-server");
        const absoluteFilePath = path.resolve(filePath);

        console.log("Starting Python DataLyze Agent...");
        console.log("Python:", pythonPath);
        console.log("Dataset:", absoluteFilePath);

        const pythonProcess = spawn(
            pythonPath,
            ["-m", "agents.runner", absoluteFilePath],
            {
                cwd: mcpServerPath,
                windowsHide: true,
                env: { ...process.env, PYTHONUNBUFFERED: "1" }
            }
        );

        let stdout = "";
        let stderr = "";

        pythonProcess.stdout.on("data", data => {
            stdout += data.toString();
        });

        pythonProcess.stderr.on("data", data => {
            stderr += data.toString();
            console.log(`[Python Agent] ${data.toString().trim()}`);
        });

        pythonProcess.on("error", reject);

        pythonProcess.on("close", code => {
            if (code !== 0) {
                reject(new Error(
                    `Python agent exited with code ${code}\n${stderr}`
                ));
                return;
            }

            try {
                resolve(safeJsonParse(stdout));
            } catch (error) {
                reject(new Error(
                    `Failed to parse Python agent response.\n\n` +
                    `Output:\n${stdout}\n\nError:\n${error.message}`
                ));
            }
        });
    });
}

module.exports = { runPythonAgent };
