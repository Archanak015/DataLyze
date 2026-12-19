const { runPythonModuleAction } = require("../utils/pythonRunner");

module.exports = {
    previewDataset: (payload) => runPythonModuleAction("ml.runner", "preview", payload),
    trainModel: (payload) => runPythonModuleAction("ml.runner", "train", payload),
    predictWithModel: (payload) => runPythonModuleAction("ml.runner", "predict", payload),
    recommendWithModel: (payload) => runPythonModuleAction("ml.runner", "recommend", payload),
    listModels: () => runPythonModuleAction("ml.runner", "list_models", {}),
    getModel: (modelId) => runPythonModuleAction("ml.runner", "get_model", { modelId }),
    deleteModel: (modelId) => runPythonModuleAction("ml.runner", "delete_model", { modelId })
};
