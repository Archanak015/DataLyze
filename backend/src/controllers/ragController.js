const fs = require("fs");
const path = require("path");
const ragService = require("../services/ragService");

function sendError(res, error, fallbackStatus = 400) {
    const msg = String(error.message || "RAG operation failed");
    const status = error.statusCode || (msg.includes("not found") ? 404 : fallbackStatus);
    return res.status(status).json({
        success: false,
        error: msg
    });
}

async function uploadAndIndex(req, res) {
    try {
        const files = req.files || [];
        if (!files.length) {
            return res.status(400).json({ success: false, error: "Select at least one supported document to upload." });
        }

        const body = req.body || {};
        let relativePaths = [];
        try {
            if (body.relativePaths) relativePaths = JSON.parse(body.relativePaths);
        } catch {}

        const fileItems = files.map((f, idx) => ({
            filePath: f.path,
            originalName: f.originalname,
            relativePath: relativePaths[idx] || f.originalname
        }));

        const payload = {
            files: fileItems,
            collection: body.collection || "default",
            category: body.category || "general",
            tags: body.tags || "",
            visibility: body.visibility || "shared",
            ownerId: body.ownerId || "local_user",
            vectorBackend: body.vectorBackend || undefined,
            embeddingProvider: body.embeddingProvider || undefined,
            embeddingModel: body.embeddingModel || undefined,
            chunkSize: body.chunkSize ? Number(body.chunkSize) : undefined,
            chunkOverlap: body.chunkOverlap ? Number(body.chunkOverlap) : undefined
        };

        if (String(body.background || "false").toLowerCase() === "true") {
            const job = ragService.createBackgroundIndexJob(payload);
            return res.status(202).json({ success: true, background: true, job });
        }

        const result = await ragService.indexBatch(payload);
        if (result.indexed_count === 0 && result.failed && result.failed.length > 0) {
            return res.status(400).json({
                success: false,
                error: result.failed[0].error || "Document indexing failed validation.",
                failed: result.failed
            });
        }
        return res.json(result);
    } catch (err) {
        return sendError(res, err);
    }
}

async function indexExisting(req, res) {
    try {
        const body = req.body || {};
        if (!body.filePath) {
            return res.status(400).json({ success: false, error: "filePath is required." });
        }
        return res.json(await ragService.indexDocument(body));
    } catch (err) {
        return sendError(res, err);
    }
}

function getJobStatus(req, res) {
    const job = ragService.getJob(req.params.jobId);
    if (!job) {
        return res.status(404).json({ success: false, error: "Indexing job not found." });
    }
    return res.json({ success: true, job });
}

async function listDocuments(req, res) {
    try {
        return res.json(await ragService.listDocuments({
            collection: req.query.collection,
            category: req.query.category,
            tag: req.query.tag,
            favoriteOnly: req.query.favoriteOnly === "true",
            userRole: req.query.userRole || "viewer",
            userId: req.query.userId || ""
        }));
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function getDocument(req, res) {
    try {
        return res.json(await ragService.getDocument(req.params.docId));
    } catch (err) {
        return sendError(res, err);
    }
}

async function previewDocument(req, res) {
    try {
        const docRes = await ragService.getDocument(req.params.docId);
        const doc = docRes.document;
        if (!doc || !doc.file_path || !fs.existsSync(doc.file_path)) {
            return res.status(404).json({ success: false, error: "Source document file not found." });
        }
        const safePath = ragService.validatePathInsideUploads(doc.file_path, "documentFile");
        const ext = path.extname(doc.doc_name || safePath).toLowerCase();
        if (ext === ".pdf") res.setHeader("Content-Type", "application/pdf");
        else if (ext === ".html" || ext === ".htm") res.setHeader("Content-Type", "text/html; charset=utf-8");
        else if (ext === ".json") res.setHeader("Content-Type", "application/json; charset=utf-8");
        else res.setHeader("Content-Type", "text/plain; charset=utf-8");
        return res.sendFile(safePath);
    } catch (err) {
        return sendError(res, err);
    }
}

async function updateDocument(req, res) {
    try {
        return res.json(await ragService.updateDocument({
            docId: req.params.docId,
            ...(req.body || {})
        }));
    } catch (err) {
        return sendError(res, err);
    }
}

async function toggleFavorite(req, res) {
    try {
        return res.json(await ragService.toggleFavorite(req.params.docId));
    } catch (err) {
        return sendError(res, err);
    }
}

async function deleteDocument(req, res) {
    try {
        const result = await ragService.deleteDocument(req.params.docId);
        if (!result.deleted) {
            return res.status(404).json({ success: false, error: "Document not found." });
        }
        return res.json(result);
    } catch (err) {
        return sendError(res, err);
    }
}

async function findSimilar(req, res) {
    try {
        return res.json(await ragService.findSimilar(req.params.docId, {
            collection: req.query.collection,
            topK: req.query.topK ? Number(req.query.topK) : 4
        }));
    } catch (err) {
        return sendError(res, err);
    }
}

async function analyzeIntelligence(req, res) {
    try {
        return res.json(await ragService.intelligence({
            docId: req.params.docId,
            ...(req.body || {})
        }));
    } catch (err) {
        return sendError(res, err);
    }
}

async function searchDocuments(req, res) {
    try {
        const body = req.body || {};
        if (!body.query || !String(body.query).trim()) {
            return res.status(400).json({ success: false, error: "query is required." });
        }
        return res.json(await ragService.search(body));
    } catch (err) {
        return sendError(res, err);
    }
}

async function chatDocuments(req, res) {
    try {
        const body = req.body || {};
        if (!body.question || !String(body.question).trim()) {
            return res.status(400).json({ success: false, error: "question is required." });
        }
        return res.json(await ragService.chat(body));
    } catch (err) {
        return sendError(res, err);
    }
}

async function compareDocuments(req, res) {
    try {
        const body = req.body || {};
        if (!Array.isArray(body.docIds) || body.docIds.length < 2) {
            return res.status(400).json({ success: false, error: "Provide at least 2 docIds to compare." });
        }
        return res.json(await ragService.compare(body));
    } catch (err) {
        return sendError(res, err);
    }
}

async function listCollections(_req, res) {
    try {
        return res.json(await ragService.listCollections());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function createCollection(req, res) {
    try {
        return res.json(await ragService.createCollection(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function deleteCollection(req, res) {
    try {
        return res.json(await ragService.deleteCollection(req.params.id));
    } catch (err) {
        return sendError(res, err);
    }
}

async function getEmbeddingsCatalog(_req, res) {
    try {
        return res.json(await ragService.getEmbeddingsCatalog());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function updateEmbeddingsConfig(req, res) {
    try {
        return res.json(await ragService.updateEmbeddingsConfig(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function listVectorDbs(_req, res) {
    try {
        return res.json(await ragService.listVectorDbs());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function reindexVectorDb(req, res) {
    try {
        return res.json(await ragService.reindexVectorDb(req.body || {}));
    } catch (err) {
        return sendError(res, err);
    }
}

async function listSearchHistory(_req, res) {
    try {
        return res.json(await ragService.listSearchHistory());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

async function getObservability(_req, res) {
    try {
        return res.json(await ragService.getObservability());
    } catch (err) {
        return sendError(res, err, 500);
    }
}

module.exports = {
    uploadAndIndex,
    indexExisting,
    getJobStatus,
    listDocuments,
    getDocument,
    previewDocument,
    updateDocument,
    toggleFavorite,
    deleteDocument,
    findSimilar,
    analyzeIntelligence,
    searchDocuments,
    chatDocuments,
    compareDocuments,
    listCollections,
    createCollection,
    deleteCollection,
    getEmbeddingsCatalog,
    updateEmbeddingsConfig,
    listVectorDbs,
    reindexVectorDb,
    listSearchHistory,
    getObservability
};
