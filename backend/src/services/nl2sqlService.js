const {
    runPythonModuleAction,
    validatePathInsideUploads
} = require("../utils/pythonRunner");

function sanitizeConnectionInput(payload = {}) {
    const safe = { ...payload };
    const checkSqlitePath = (rawPath) => {
        if (!rawPath) return rawPath;
        const low = String(rawPath).trim().toLowerCase();
        if (["sample", "sample_ecommerce", "default", "students_db"].includes(low)) {
            return rawPath;
        }
        return validatePathInsideUploads(rawPath, "connectionPath");
    };

    if (safe.type === "sqlite" && safe.path) {
        safe.path = checkSqlitePath(safe.path);
    }
    if (safe.connectionConfig && safe.connectionConfig.type === "sqlite" && safe.connectionConfig.path) {
        safe.connectionConfig = {
            ...safe.connectionConfig,
            path: checkSqlitePath(safe.connectionConfig.path)
        };
    }
    return safe;
}

module.exports = {
    ask: (payload) => runPythonModuleAction("nl2sql.runner", "ask", sanitizeConnectionInput(payload)),
    generate: (payload) => runPythonModuleAction("nl2sql.runner", "generate", sanitizeConnectionInput(payload)),
    validate: (payload) => runPythonModuleAction("nl2sql.runner", "validate", sanitizeConnectionInput(payload)),
    execute: (payload) => runPythonModuleAction("nl2sql.runner", "execute", sanitizeConnectionInput(payload)),
    explain: (payload) => runPythonModuleAction("nl2sql.runner", "explain", sanitizeConnectionInput(payload)),
    optimize: (payload) => runPythonModuleAction("nl2sql.runner", "optimize", sanitizeConnectionInput(payload)),
    visualize: (payload) => runPythonModuleAction("nl2sql.runner", "visualize", payload),
    inspectSchema: (payload) => runPythonModuleAction("nl2sql.runner", "schema", sanitizeConnectionInput(payload)),
    listConnections: () => runPythonModuleAction("nl2sql.runner", "connections_list", {}),
    saveConnection: (payload) => runPythonModuleAction("nl2sql.runner", "connections_save", sanitizeConnectionInput(payload)),
    testConnection: (payload) => runPythonModuleAction("nl2sql.runner", "connections_test", sanitizeConnectionInput(payload)),
    deleteConnection: (connectionId) => runPythonModuleAction("nl2sql.runner", "connections_delete", { connectionId }),
    listHistory: () => runPythonModuleAction("nl2sql.runner", "history_list", {}),
    clearHistory: () => runPythonModuleAction("nl2sql.runner", "history_clear", {}),
    listSaved: () => runPythonModuleAction("nl2sql.runner", "saved_list", {}),
    saveQuery: (payload) => runPythonModuleAction("nl2sql.runner", "saved_add", payload),
    deleteSaved: (queryId) => runPythonModuleAction("nl2sql.runner", "saved_delete", { queryId }),
    getObservability: () => runPythonModuleAction("nl2sql.runner", "observability", {})
};
