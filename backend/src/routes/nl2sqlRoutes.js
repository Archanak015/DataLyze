const express = require("express");
const nl2sqlController = require("../controllers/nl2sqlController");
const { createRateLimiter } = require("../middleware/rateLimiter");

const router = express.Router();
const nl2sqlRateLimiter = createRateLimiter();

router.use(nl2sqlRateLimiter);

router.post("/ask", nl2sqlController.ask);
router.post("/generate", nl2sqlController.generate);
router.post("/validate", nl2sqlController.validate);
router.post("/execute", nl2sqlController.execute);
router.post("/explain", nl2sqlController.explain);
router.post("/optimize", nl2sqlController.optimize);
router.post("/visualize", nl2sqlController.visualize);
router.post("/schema", nl2sqlController.inspectSchema);

router.get("/connections", nl2sqlController.listConnections);
router.post("/connections", nl2sqlController.saveConnection);
router.post("/connections/test", nl2sqlController.testConnection);
router.delete("/connections/:id", nl2sqlController.deleteConnection);

router.get("/history", nl2sqlController.listHistory);
router.delete("/history", nl2sqlController.clearHistory);

router.get("/saved", nl2sqlController.listSaved);
router.post("/saved", nl2sqlController.saveQuery);
router.delete("/saved/:id", nl2sqlController.deleteSaved);

router.get("/observability", nl2sqlController.getObservability);

module.exports = router;
