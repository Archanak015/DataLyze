const multiAgentService = require("../services/multiAgentService");

function sendError(res, error, fallbackStatus = 400) {
    const msg = String(error.message || "Multi-agent operation failed");
    const status = error.statusCode || (msg.includes("not found") ? 404 : fallbackStatus);
    return res.status(status).json({ success: false, error: msg });
}

async function getRegistry(_req, res) {
    try {
        return res.json(await multiAgentService.getRegistry());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function getFramework(_req, res) {
    try {
        return res.json(await multiAgentService.getFramework());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function setFramework(req, res) {
    try {
        return res.json(await multiAgentService.setFramework((req.body || {}).framework));
    } catch (err) {
        return sendError(res, err);
    }
}

async function createWorkflow(req, res) {
    try {
        return res.json(await multiAgentService.createWorkflow(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function runWorkflow(req, res) {
    try {
        const body = req.body || {};
        const workflowId = req.params.id || body.workflowId;
        return res.json(await multiAgentService.runWorkflow({ ...body, workflowId }));
    } catch (err) {
        return sendError(res, err);
    }
}

async function pauseWorkflow(req, res) {
    try {
        return res.json(await multiAgentService.pauseWorkflow(req.params.id));
    } catch (err) {
        return sendError(res, err);
    }
}

async function resumeWorkflow(req, res) {
    try {
        return res.json(await multiAgentService.resumeWorkflow(req.params.id, (req.body || {}).overrides));
    } catch (err) {
        return sendError(res, err);
    }
}

async function cancelWorkflow(req, res) {
    try {
        return res.json(await multiAgentService.cancelWorkflow(req.params.id));
    } catch (err) {
        return sendError(res, err);
    }
}

async function approveWorkflow(req, res) {
    try {
        return res.json(await multiAgentService.approveWorkflow(req.params.id, req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function getWorkflowStatus(req, res) {
    try {
        return res.json(await multiAgentService.getWorkflowStatus(req.params.id));
    } catch (err) {
        return sendError(res, err);
    }
}

async function getWorkflowHistory(_req, res) {
    try {
        return res.json(await multiAgentService.getWorkflowHistory());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function getAgentLogs(req, res) {
    try {
        return res.json(await multiAgentService.getAgentLogs(req.params.id));
    } catch (err) {
        return sendError(res, err);
    }
}

async function getExecutionTrace(req, res) {
    try {
        return res.json(await multiAgentService.getExecutionTrace(req.params.id));
    } catch (err) {
        return sendError(res, err);
    }
}

async function getArtifacts(req, res) {
    try {
        return res.json(await multiAgentService.getArtifacts(req.params.id));
    } catch (err) {
        return sendError(res, err);
    }
}

async function getMemory(req, res) {
    try {
        return res.json(await multiAgentService.getMemory(req.params.id || req.query.workflowId || null));
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function getObservability(_req, res) {
    try {
        return res.json(await multiAgentService.getObservability());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

module.exports = {
    getRegistry,
    getFramework,
    setFramework,
    createWorkflow,
    runWorkflow,
    pauseWorkflow,
    resumeWorkflow,
    cancelWorkflow,
    approveWorkflow,
    getWorkflowStatus,
    getWorkflowHistory,
    getAgentLogs,
    getExecutionTrace,
    getArtifacts,
    getMemory,
    getObservability
};
