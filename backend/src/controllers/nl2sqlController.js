const nl2sqlService = require("../services/nl2sqlService");

function sendError(res, error, fallbackStatus = 400) {
    const status = error.statusCode || (String(error.message || "").includes("not found") ? 404 : fallbackStatus);
    return res.status(status).json({
        success: false,
        error: error.message || "NL2SQL operation failed"
    });
}

async function ask(req, res) {
    try {
        const body = req.body || {};
        if (!body.question || !String(body.question).trim()) {
            return res.status(400).json({ success: false, error: "question is required." });
        }
        return res.json(await nl2sqlService.ask(body));
    } catch (err) {
        return sendError(res, err);
    }
}

async function generate(req, res) {
    try {
        const body = req.body || {};
        if (!body.question || !String(body.question).trim()) {
            return res.status(400).json({ success: false, error: "question is required." });
        }
        return res.json(await nl2sqlService.generate(body));
    } catch (err) {
        return sendError(res, err);
    }
}

async function validate(req, res) {
    try {
        const body = req.body || {};
        if (!body.sql || !String(body.sql).trim()) {
            return res.status(400).json({ success: false, error: "sql is required." });
        }
        return res.json(await nl2sqlService.validate(body));
    } catch (err) {
        return sendError(res, err);
    }
}

async function execute(req, res) {
    try {
        const body = req.body || {};
        if (!body.sql || !String(body.sql).trim()) {
            return res.status(400).json({ success: false, error: "sql is required." });
        }
        return res.json(await nl2sqlService.execute(body));
    } catch (err) {
        return sendError(res, err);
    }
}

async function explain(req, res) {
    try {
        const body = req.body || {};
        if (!body.sql || !String(body.sql).trim()) {
            return res.status(400).json({ success: false, error: "sql is required." });
        }
        return res.json(await nl2sqlService.explain(body));
    } catch (err) {
        return sendError(res, err);
    }
}

async function optimize(req, res) {
    try {
        const body = req.body || {};
        if (!body.sql || !String(body.sql).trim()) {
            return res.status(400).json({ success: false, error: "sql is required." });
        }
        return res.json(await nl2sqlService.optimize(body));
    } catch (err) {
        return sendError(res, err);
    }
}

async function visualize(req, res) {
    try {
        return res.json(await nl2sqlService.visualize(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function inspectSchema(req, res) {
    try {
        return res.json(await nl2sqlService.inspectSchema(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function listConnections(req, res) {
    try {
        return res.json(await nl2sqlService.listConnections());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function saveConnection(req, res) {
    try {
        return res.json(await nl2sqlService.saveConnection(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function testConnection(req, res) {
    try {
        return res.json(await nl2sqlService.testConnection(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function deleteConnection(req, res) {
    try {
        const result = await nl2sqlService.deleteConnection(req.params.id);
        if (!result.deleted) {
            return res.status(404).json({ success: false, error: "Connection not found or built-in." });
        }
        return res.json(result);
    } catch (err) {
        return sendError(res, err);
    }
}

async function listHistory(req, res) {
    try {
        return res.json(await nl2sqlService.listHistory());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function clearHistory(req, res) {
    try {
        return res.json(await nl2sqlService.clearHistory());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function listSaved(req, res) {
    try {
        return res.json(await nl2sqlService.listSaved());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function saveQuery(req, res) {
    try {
        return res.json(await nl2sqlService.saveQuery(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function deleteSaved(req, res) {
    try {
        const result = await nl2sqlService.deleteSaved(req.params.id);
        if (!result.deleted) {
            return res.status(404).json({ success: false, error: "Saved query not found." });
        }
        return res.json(result);
    } catch (err) {
        return sendError(res, err);
    }
}

async function getObservability(req, res) {
    try {
        return res.json(await nl2sqlService.getObservability());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

module.exports = {
    ask,
    generate,
    validate,
    execute,
    explain,
    optimize,
    visualize,
    inspectSchema,
    listConnections,
    saveConnection,
    testConnection,
    deleteConnection,
    listHistory,
    clearHistory,
    listSaved,
    saveQuery,
    deleteSaved,
    getObservability
};
