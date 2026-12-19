const dlService = require("../services/dlService");

function sendDlError(res, error, fallbackStatus = 500) {
    const status = error.statusCode || fallbackStatus;
    return res.status(status).json({
        success: false,
        error: error.message || "Deep Learning operation failed"
    });
}

async function trainModel(req, res) {
    try {
        const body = req.body || {};
        const taskType = String(body.taskType || "").trim().toLowerCase();
        if (!taskType) {
            return res.status(400).json({ success: false, error: "taskType is required." });
        }

        if (taskType !== "image_classification") {
            const { rows, datasetId, collectionName, filePath } = body;
            if ((!Array.isArray(rows) || rows.length === 0) && !datasetId && !collectionName && !filePath) {
                return res.status(400).json({
                    success: false,
                    error: "Provide dataset rows, datasetId, collectionName, or filePath."
                });
            }
        }

        const result = await dlService.trainModel(body);
        return res.json(result);
    } catch (error) {
        return sendDlError(res, error);
    }
}

async function evaluateModel(req, res) {
    try {
        const result = await dlService.evaluateModel(req.params.modelId);
        return res.json(result);
    } catch (error) {
        return sendDlError(res, error);
    }
}

async function predict(req, res) {
    try {
        const body = req.body || {};
        if (!body.modelId) {
            return res.status(400).json({ success: false, error: "modelId is required." });
        }
        const hasPayload = Boolean(
            body.record ||
            (Array.isArray(body.records) && body.records.length > 0) ||
            body.text ||
            (Array.isArray(body.texts) && body.texts.length > 0) ||
            body.imageBase64 ||
            body.imagePath
        );
        if (!hasPayload) {
            return res.status(400).json({ success: false, error: "Provide prediction input (records, texts, or imageBase64)." });
        }
        const result = await dlService.predict(body);
        return res.json(result);
    } catch (error) {
        return sendDlError(res, error);
    }
}

async function analyzeSentiment(req, res) {
    try {
        const { texts, text, mode } = req.body || {};
        const inputTexts = Array.isArray(texts) ? texts : (text ? [text] : []);
        if (inputTexts.length === 0) {
            return res.status(400).json({ success: false, error: "Provide text or texts array for sentiment analysis." });
        }
        const result = await dlService.analyzeSentiment({ texts: inputTexts, mode: mode || "multiclass" });
        return res.json(result);
    } catch (error) {
        return sendDlError(res, error);
    }
}

async function extractFeatures(req, res) {
    try {
        const { texts, text, modelName, maxSeqLen } = req.body || {};
        const inputTexts = Array.isArray(texts) ? texts : (text ? [text] : []);
        if (inputTexts.length === 0) {
            return res.status(400).json({ success: false, error: "Provide text or texts array for feature extraction." });
        }
        const result = await dlService.extractTransformerFeatures({
            texts: inputTexts,
            modelName: modelName || "local-distilbert",
            maxSeqLen: maxSeqLen || 64
        });
        return res.json(result);
    } catch (error) {
        return sendDlError(res, error);
    }
}

async function listModels(req, res) {
    try {
        const result = await dlService.listModels();
        return res.json(result);
    } catch (error) {
        return sendDlError(res, error);
    }
}

async function getModel(req, res) {
    try {
        const result = await dlService.getModel(req.params.modelId);
        return res.json(result);
    } catch (error) {
        return sendDlError(res, error);
    }
}

async function downloadModel(req, res) {
    try {
        const { filePath, filename } = dlService.getArtifactFileInfo(req.params.modelId);
        const safeFilename = filename.replace(/[\r\n"\\\/]/g, "_");
        return res.download(filePath, safeFilename);
    } catch (error) {
        return sendDlError(res, error);
    }
}

async function deleteModel(req, res) {
    try {
        const result = await dlService.deleteModel(req.params.modelId);
        if (!result.deleted) {
            return res.status(404).json({ success: false, error: "Deep Learning model not found." });
        }
        return res.json({ success: true, message: "Deep Learning model deleted." });
    } catch (error) {
        return sendDlError(res, error);
    }
}

module.exports = {
    trainModel,
    evaluateModel,
    predict,
    analyzeSentiment,
    extractFeatures,
    listModels,
    getModel,
    downloadModel,
    deleteModel
};
