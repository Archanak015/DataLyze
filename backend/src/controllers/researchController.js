const researchService = require("../services/researchService");

function sendError(res, error, fallbackStatus = 400) {
    const msg = String(error.message || "Research operation failed");
    const status = error.statusCode || (msg.includes("not found") ? 404 : fallbackStatus);
    return res.status(status).json({ success: false, error: msg });
}

async function explainModel(req, res) {
    try {
        return res.json(await researchService.explainModel(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function checkHallucination(req, res) {
    try {
        const body = req.body || {};
        if (!body.answer || !String(body.answer).trim()) {
            return res.status(400).json({ success: false, error: "answer is required." });
        }
        return res.json(await researchService.checkHallucination(body));
    } catch (err) {
        return sendError(res, err);
    }
}

async function evaluateRag(req, res) {
    try {
        return res.json(await researchService.evaluateRag(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function auditSafety(req, res) {
    try {
        const body = req.body || {};
        if (!body.text || !String(body.text).trim()) {
            return res.status(400).json({ success: false, error: "text is required." });
        }
        return res.json(await researchService.auditSafety(body));
    } catch (err) {
        return sendError(res, err);
    }
}

async function processMultilingual(req, res) {
    try {
        const body = req.body || {};
        if (!body.query || !String(body.query).trim()) {
            return res.status(400).json({ success: false, error: "query is required." });
        }
        return res.json(await researchService.processMultilingual(body));
    } catch (err) {
        return sendError(res, err);
    }
}

async function runBenchmarks(req, res) {
    try {
        return res.json(await researchService.runBenchmarks(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function runEfficientInference(req, res) {
    try {
        return res.json(await researchService.runEfficientInference(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function listExperiments(req, res) {
    try {
        return res.json(await researchService.listExperiments({
            runType: req.query.runType,
            experimentName: req.query.experimentName
        }));
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function logExperiment(req, res) {
    try {
        return res.json(await researchService.logExperiment(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function compareExperiments(req, res) {
    try {
        return res.json(await researchService.compareExperiments(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function deleteExperiment(req, res) {
    try {
        const result = await researchService.deleteExperiment(req.params.id);
        if (!result.deleted) {
            return res.status(404).json({ success: false, error: "Experiment run not found." });
        }
        return res.json(result);
    } catch (err) {
        return sendError(res, err);
    }
}

module.exports = {
    explainModel,
    checkHallucination,
    evaluateRag,
    auditSafety,
    processMultilingual,
    runBenchmarks,
    runEfficientInference,
    listExperiments,
    logExperiment,
    compareExperiments,
    deleteExperiment
};
