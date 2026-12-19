const { runPythonModuleAction } = require("../utils/pythonRunner");

module.exports = {
    explainModel: (payload) => runPythonModuleAction("research.runner", "xai_explain", payload),
    checkHallucination: (payload) => runPythonModuleAction("research.runner", "hallucination_check", payload),
    evaluateRag: (payload) => runPythonModuleAction("research.runner", "rag_eval", payload),
    auditSafety: (payload) => runPythonModuleAction("research.runner", "safety_audit", payload),
    processMultilingual: (payload) => runPythonModuleAction("research.runner", "multilingual_process", payload),
    runBenchmarks: (payload) => runPythonModuleAction("research.runner", "benchmark_run", payload),
    runEfficientInference: (payload) => runPythonModuleAction("research.runner", "efficient_inference", payload),
    listExperiments: (payload) => runPythonModuleAction("research.runner", "experiments_list", payload || {}),
    logExperiment: (payload) => runPythonModuleAction("research.runner", "experiments_log", payload),
    compareExperiments: (payload) => runPythonModuleAction("research.runner", "experiments_compare", payload),
    deleteExperiment: (runId) => runPythonModuleAction("research.runner", "experiments_delete", { runId })
};
