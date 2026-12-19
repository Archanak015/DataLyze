const llmService = require("../services/llmService");

function sendLlmError(res, error, fallbackStatus = 500) {
    const status = error.statusCode || fallbackStatus;
    return res.status(status).json({
        success: false,
        error: error.message || "LLM operation failed"
    });
}

function hasDatasetSource(body = {}) {
    return Boolean(
        (Array.isArray(body.rows) && body.rows.length > 0) ||
        body.datasetId ||
        body.collectionName ||
        body.filePath
    );
}

async function chat(req, res) {
    try {
        const body = req.body || {};
        if (!body.question || !String(body.question).trim()) {
            return res.status(400).json({ success: false, error: "question is required." });
        }
        const result = await llmService.chat(body);
        return res.json(result);
    } catch (error) {
        return sendLlmError(res, error);
    }
}

function chatStream(req, res) {
    const body = req.body || {};
    if (!body.question || !String(body.question).trim()) {
        return res.status(400).json({ success: false, error: "question is required." });
    }

    res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");
    res.flushHeaders?.();

    const child = llmService.streamChat(
        body,
        (evt) => {
            res.write(`data: ${JSON.stringify(evt)}\n\n`);
        },
        () => {
            res.end();
        },
        (err) => {
            res.write(`data: ${JSON.stringify({ type: "error", error: err.message })}\n\n`);
            res.end();
        }
    );

    res.on("close", () => {
        if (!res.writableEnded) {
            try {
                child.kill();
            } catch (e) {}
        }
    });
}

async function summarize(req, res) {
    try {
        const body = req.body || {};
        if (!hasDatasetSource(body)) {
            return res.status(400).json({ success: false, error: "Provide dataset rows, datasetId, collectionName, or filePath." });
        }
        return res.json(await llmService.summarize(body));
    } catch (error) {
        return sendLlmError(res, error);
    }
}

async function explainChart(req, res) {
    try {
        const body = req.body || {};
        if (!hasDatasetSource(body)) {
            return res.status(400).json({ success: false, error: "Provide dataset rows, datasetId, collectionName, or filePath." });
        }
        return res.json(await llmService.explainChart(body));
    } catch (error) {
        return sendLlmError(res, error);
    }
}

async function generateReport(req, res) {
    try {
        const body = req.body || {};
        if (!hasDatasetSource(body)) {
            return res.status(400).json({ success: false, error: "Provide dataset rows, datasetId, collectionName, or filePath." });
        }
        return res.json(await llmService.generateReport(body));
    } catch (error) {
        return sendLlmError(res, error);
    }
}

async function analyzeTrends(req, res) {
    try {
        const body = req.body || {};
        if (!hasDatasetSource(body)) {
            return res.status(400).json({ success: false, error: "Provide dataset rows, datasetId, collectionName, or filePath." });
        }
        return res.json(await llmService.analyzeTrends(body));
    } catch (error) {
        return sendLlmError(res, error);
    }
}

async function generateRecommendations(req, res) {
    try {
        const body = req.body || {};
        if (!hasDatasetSource(body)) {
            return res.status(400).json({ success: false, error: "Provide dataset rows, datasetId, collectionName, or filePath." });
        }
        return res.json(await llmService.generateRecommendations(body));
    } catch (error) {
        return sendLlmError(res, error);
    }
}

async function listConversations(req, res) {
    try {
        return res.json(await llmService.listConversations());
    } catch (error) {
        return sendLlmError(res, error);
    }
}

async function getConversation(req, res) {
    try {
        return res.json(await llmService.getConversation(req.params.sessionId));
    } catch (error) {
        return sendLlmError(res, error);
    }
}

async function deleteConversation(req, res) {
    try {
        const result = await llmService.deleteConversation(req.params.sessionId);
        if (!result.deleted) {
            return res.status(404).json({ success: false, error: "Conversation not found." });
        }
        return res.json({ success: true, deleted: true, message: "Conversation deleted." });
    } catch (error) {
        return sendLlmError(res, error);
    }
}

async function getProviders(req, res) {
    try {
        return res.json(await llmService.getProviders());
    } catch (error) {
        return sendLlmError(res, error);
    }
}

async function updateConfig(req, res) {
    try {
        return res.json(await llmService.updateConfig(req.body || {}));
    } catch (error) {
        return sendLlmError(res, error);
    }
}

async function listPrompts(req, res) {
    try {
        return res.json(await llmService.listPrompts());
    } catch (error) {
        return sendLlmError(res, error);
    }
}

async function getObservability(req, res) {
    try {
        return res.json(await llmService.getObservability());
    } catch (error) {
        return sendLlmError(res, error);
    }
}

module.exports = {
    chat,
    chatStream,
    summarize,
    explainChart,
    generateReport,
    analyzeTrends,
    generateRecommendations,
    listConversations,
    getConversation,
    deleteConversation,
    getProviders,
    updateConfig,
    listPrompts,
    getObservability
};
