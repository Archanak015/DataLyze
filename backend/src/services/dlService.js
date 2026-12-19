const fs = require("fs");
const path = require("path");
const { runPythonModuleAction, mcpServerPath } = require("../utils/pythonRunner");

function getModelsDir() {
    return process.env.DATALYZE_DL_MODELS_DIR
        ? path.resolve(process.env.DATALYZE_DL_MODELS_DIR)
        : path.join(mcpServerPath, "saved_dl_models");
}

function getArtifactFileInfo(modelId) {
    const safeId = String(modelId || "").replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^_+|_+$/g, "");
    if (!safeId) {
        const err = new Error("Invalid modelId");
        err.statusCode = 400;
        throw err;
    }
    const modelsDir = getModelsDir();
    const filePath = path.resolve(path.join(modelsDir, `${safeId}.pt`));
    if (!filePath.startsWith(modelsDir + path.sep) || !fs.existsSync(filePath)) {
        const err = new Error(`Deep Learning checkpoint '${safeId}' not found.`);
        err.statusCode = 404;
        throw err;
    }
    return { safeId, filePath, filename: `${safeId}.pt` };
}

module.exports = {
    trainModel: (payload) => runPythonModuleAction("dl.runner", "train", payload),
    evaluateModel: (modelId) => runPythonModuleAction("dl.runner", "evaluate", { modelId }),
    predict: (payload) => runPythonModuleAction("dl.runner", "predict", payload),
    analyzeSentiment: (payload) => runPythonModuleAction("dl.runner", "sentiment_batch", payload),
    extractTransformerFeatures: (payload) => runPythonModuleAction("dl.runner", "extract_features", payload),
    listModels: () => runPythonModuleAction("dl.runner", "list_models", {}),
    getModel: (modelId) => runPythonModuleAction("dl.runner", "get_model", { modelId }),
    deleteModel: (modelId) => runPythonModuleAction("dl.runner", "delete_model", { modelId }),
    getArtifactFileInfo
};
