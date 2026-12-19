const mlService = require("../services/mlService");

function sendMlError(res, error, fallbackStatus = 500) {
    const status = error.statusCode || fallbackStatus;
    return res.status(status).json({
        success: false,
        error: error.message || "Machine learning operation failed"
    });
}

async function preprocessPreview(req, res) {
    try {
        const { rows, datasetId, collectionName, filePath } = req.body || {};
        if ((!Array.isArray(rows) || rows.length === 0) && !datasetId && !collectionName && !filePath) {
            return res.status(400).json({
                success: false,
                error: "Provide dataset rows, datasetId, collectionName, or filePath."
            });
        }
        const result = await mlService.previewDataset({ rows, datasetId, collectionName, filePath });
        return res.json(result);
    } catch (error) {
        return sendMlError(res, error);
    }
}

async function trainModel(req, res) {
    try {
        const body = req.body || {};
        const { taskType, rows, datasetId, collectionName, filePath } = body;

        if (!taskType) {
            return res.status(400).json({ success: false, error: "taskType is required." });
        }
        if ((!Array.isArray(rows) || rows.length === 0) && !datasetId && !collectionName && !filePath) {
            return res.status(400).json({
                success: false,
                error: "Provide dataset rows, datasetId, collectionName, or filePath."
            });
        }

        const result = await mlService.trainModel(body);
        return res.json(result);
    } catch (error) {
        return sendMlError(res, error);
    }
}

async function predict(req, res) {
    try {
        const { modelId, records, record, topN } = req.body || {};
        if (!modelId) {
            return res.status(400).json({ success: false, error: "modelId is required." });
        }
        const inputRecords = Array.isArray(records) ? records : (record ? [record] : []);
        if (inputRecords.length === 0) {
            return res.status(400).json({ success: false, error: "Provide record or records array for prediction." });
        }
        const result = await mlService.predictWithModel({
            modelId,
            records: inputRecords,
            topN
        });
        return res.json(result);
    } catch (error) {
        return sendMlError(res, error);
    }
}

async function recommend(req, res) {
    try {
        const { modelId, record, itemIndex, topN } = req.body || {};
        if (!modelId) {
            return res.status(400).json({ success: false, error: "modelId is required." });
        }
        const result = await mlService.recommendWithModel({ modelId, record, itemIndex, topN });
        return res.json(result);
    } catch (error) {
        return sendMlError(res, error);
    }
}

async function listModels(req, res) {
    try {
        const result = await mlService.listModels();
        return res.json(result);
    } catch (error) {
        return sendMlError(res, error);
    }
}

async function getModel(req, res) {
    try {
        const result = await mlService.getModel(req.params.modelId);
        return res.json(result);
    } catch (error) {
        return sendMlError(res, error);
    }
}

async function downloadReport(req, res) {
    try {
        const result = await mlService.getModel(req.params.modelId);
        const report = result.model?.report;
        if (!report) {
            return res.status(404).json({ success: false, error: "ML report not found for this model." });
        }
        const format = String(req.query.format || "json").toLowerCase();
        const safeId = String(req.params.modelId).replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 80);

        if (format === "markdown" || format === "md") {
            res.setHeader("Content-Type", "text/markdown; charset=utf-8");
            res.setHeader("Content-Disposition", `attachment; filename="${safeId}_ml_report.md"`);
            return res.send(report.markdown || "");
        }

        res.setHeader("Content-Type", "application/json; charset=utf-8");
        res.setHeader("Content-Disposition", `attachment; filename="${safeId}_ml_report.json"`);
        return res.json({ success: true, report });
    } catch (error) {
        return sendMlError(res, error);
    }
}

async function deleteModel(req, res) {
    try {
        const result = await mlService.deleteModel(req.params.modelId);
        if (!result.deleted) {
            return res.status(404).json({ success: false, error: "Model not found." });
        }
        return res.json({ success: true, message: "Model deleted." });
    } catch (error) {
        return sendMlError(res, error);
    }
}

module.exports = {
    preprocessPreview,
    trainModel,
    predict,
    recommend,
    listModels,
    getModel,
    downloadReport,
    deleteModel
};
