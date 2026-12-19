const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const multer = require("multer");
const {
    runPythonModuleAction,
    validatePathInsideUploads
} = require("../utils/pythonRunner");

const RAG_UPLOAD_DIR = path.resolve(__dirname, "../../../backend/uploads/rag");
fs.mkdirSync(RAG_UPLOAD_DIR, { recursive: true });

const ALLOWED_RAG_EXTENSIONS = new Set([
    ".pdf", ".docx", ".pptx", ".xlsx", ".xls", ".csv",
    ".txt", ".md", ".markdown", ".html", ".htm", ".json", ".xml"
]);

const ragStorage = multer.diskStorage({
    destination: (_req, _file, cb) => {
        fs.mkdirSync(RAG_UPLOAD_DIR, { recursive: true });
        cb(null, RAG_UPLOAD_DIR);
    },
    filename: (_req, file, cb) => {
        const base = path.basename(file.originalname || "document.txt").replace(/[^a-zA-Z0-9._-]/g, "_");
        cb(null, `${Date.now()}-${crypto.randomBytes(3).toString("hex")}-${base}`);
    }
});

const ragFileFilter = (_req, file, cb) => {
    const ext = path.extname(file.originalname || "").toLowerCase();
    if (ALLOWED_RAG_EXTENSIONS.has(ext)) {
        cb(null, true);
    } else {
        const err = new Error(`Unsupported document type \`${ext}\`.`);
        err.statusCode = 400;
        cb(err);
    }
};

const ragUpload = multer({
    storage: ragStorage,
    fileFilter: ragFileFilter,
    limits: {
        fileSize: 50 * 1024 * 1024,
        files: 50
    }
});

const backgroundJobs = new Map();

function createBackgroundIndexJob(batchPayload) {
    const jobId = `ragjob_${Date.now()}_${crypto.randomBytes(3).toString("hex")}`;
    const total = Array.isArray(batchPayload.files) ? batchPayload.files.length : 1;
    const job = {
        jobId,
        status: "indexing",
        totalFiles: total,
        indexedCount: 0,
        documents: [],
        errors: [],
        createdAt: new Date().toISOString(),
        finishedAt: null
    };
    backgroundJobs.set(jobId, job);

    setImmediate(async () => {
        try {
            const res = await runPythonModuleAction("rag.runner", "index_batch", batchPayload);
            job.status = "completed";
            job.indexedCount = res.indexed_count || (res.indexed ? res.indexed.length : 0);
            job.documents = res.indexed || [];
            job.errors = res.failed || [];
            job.finishedAt = new Date().toISOString();
        } catch (err) {
            job.status = "failed";
            job.errors = [{ error: err.message || "Background indexing failed" }];
            job.finishedAt = new Date().toISOString();
        }
    });

    return job;
}

function getJob(jobId) {
    return backgroundJobs.get(jobId) || null;
}

module.exports = {
    RAG_UPLOAD_DIR,
    ragUpload,
    createBackgroundIndexJob,
    getJob,
    validatePathInsideUploads,
    indexDocument: (payload) => runPythonModuleAction("rag.runner", "index", payload),
    indexBatch: (payload) => runPythonModuleAction("rag.runner", "index_batch", payload),
    listDocuments: (payload) => runPythonModuleAction("rag.runner", "documents_list", payload || {}),
    getDocument: (docId) => runPythonModuleAction("rag.runner", "document_get", { docId }),
    deleteDocument: (docId) => runPythonModuleAction("rag.runner", "document_delete", { docId }),
    updateDocument: (payload) => runPythonModuleAction("rag.runner", "document_update", payload),
    toggleFavorite: (docId) => runPythonModuleAction("rag.runner", "document_favorite", { docId }),
    findSimilar: (docId, payload = {}) => runPythonModuleAction("rag.runner", "similar", { ...payload, docId }),
    search: (payload) => runPythonModuleAction("rag.runner", "search", payload),
    chat: (payload) => runPythonModuleAction("rag.runner", "chat", payload),
    intelligence: (payload) => runPythonModuleAction("rag.runner", "intelligence", payload),
    compare: (payload) => runPythonModuleAction("rag.runner", "compare", payload),
    listCollections: () => runPythonModuleAction("rag.runner", "collections_list", {}),
    createCollection: (payload) => runPythonModuleAction("rag.runner", "collections_create", payload),
    deleteCollection: (collectionId) => runPythonModuleAction("rag.runner", "collections_delete", { collectionId }),
    getEmbeddingsCatalog: () => runPythonModuleAction("rag.runner", "embeddings_catalog", {}),
    updateEmbeddingsConfig: (payload) => runPythonModuleAction("rag.runner", "embeddings_config", payload),
    listVectorDbs: () => runPythonModuleAction("rag.runner", "vectordb_list", {}),
    reindexVectorDb: (payload) => runPythonModuleAction("rag.runner", "vectordb_reindex", payload),
    listSearchHistory: () => runPythonModuleAction("rag.runner", "search_history", {}),
    getObservability: () => runPythonModuleAction("rag.runner", "observability", {})
};
