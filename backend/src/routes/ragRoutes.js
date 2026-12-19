const express = require("express");
const ragController = require("../controllers/ragController");
const { ragUpload } = require("../services/ragService");
const { createRateLimiter } = require("../middleware/rateLimiter");

const router = express.Router();
const ragRateLimiter = createRateLimiter();

router.use(ragRateLimiter);

router.post("/upload", ragUpload.array("files", 50), ragController.uploadAndIndex);
router.post("/index", ragController.indexExisting);
router.get("/jobs/:jobId", ragController.getJobStatus);

router.get("/documents", ragController.listDocuments);
router.get("/documents/:docId", ragController.getDocument);
router.get("/documents/:docId/preview", ragController.previewDocument);
router.patch("/documents/:docId", ragController.updateDocument);
router.post("/documents/:docId/favorite", ragController.toggleFavorite);
router.delete("/documents/:docId", ragController.deleteDocument);
router.get("/documents/:docId/similar", ragController.findSimilar);
router.post("/documents/:docId/intelligence", ragController.analyzeIntelligence);

router.post("/search", ragController.searchDocuments);
router.post("/chat", ragController.chatDocuments);
router.post("/compare", ragController.compareDocuments);

router.get("/collections", ragController.listCollections);
router.post("/collections", ragController.createCollection);
router.delete("/collections/:id", ragController.deleteCollection);

router.get("/embeddings", ragController.getEmbeddingsCatalog);
router.post("/embeddings/config", ragController.updateEmbeddingsConfig);

router.get("/vectordb", ragController.listVectorDbs);
router.post("/vectordb/reindex", ragController.reindexVectorDb);

router.get("/history", ragController.listSearchHistory);
router.get("/observability", ragController.getObservability);

module.exports = router;
