const { runPythonModuleAction } = require("../utils/pythonRunner");

module.exports = {
    getRegistry: () => runPythonModuleAction("multi_agent.runner", "registry", {}),
    getFramework: () => runPythonModuleAction("multi_agent.runner", "framework_get", {}),
    setFramework: (framework) => runPythonModuleAction("multi_agent.runner", "framework_set", { framework }),
    createWorkflow: (payload) => runPythonModuleAction("multi_agent.runner", "create", payload),
    runWorkflow: (payload) => runPythonModuleAction("multi_agent.runner", "run", payload),
    pauseWorkflow: (workflowId) => runPythonModuleAction("multi_agent.runner", "pause", { workflowId }),
    resumeWorkflow: (workflowId, overrides) => runPythonModuleAction("multi_agent.runner", "resume", { workflowId, overrides }),
    cancelWorkflow: (workflowId) => runPythonModuleAction("multi_agent.runner", "cancel", { workflowId }),
    approveWorkflow: (workflowId, payload) => runPythonModuleAction("multi_agent.runner", "approve", { ...payload, workflowId }),
    getWorkflowStatus: (workflowId) => runPythonModuleAction("multi_agent.runner", "status", { workflowId }),
    getWorkflowHistory: () => runPythonModuleAction("multi_agent.runner", "history", {}),
    getAgentLogs: (workflowId) => runPythonModuleAction("multi_agent.runner", "logs", { workflowId }),
    getExecutionTrace: (workflowId) => runPythonModuleAction("multi_agent.runner", "trace", { workflowId }),
    getArtifacts: (workflowId) => runPythonModuleAction("multi_agent.runner", "artifacts", { workflowId }),
    getMemory: (workflowId) => runPythonModuleAction("multi_agent.runner", "memory", { workflowId }),
    getObservability: () => runPythonModuleAction("multi_agent.runner", "observability", {})
};
