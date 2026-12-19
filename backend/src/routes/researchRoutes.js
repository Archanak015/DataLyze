const express = require("express");
const ctrl = require("../controllers/researchController");
const { createRateLimiter } = require("../middleware/rateLimiter");

const router = express.Router();
router.use(createRateLimiter());

router.post("/xai/explain", ctrl.explainModel);
router.post("/hallucination", ctrl.checkHallucination);
router.post("/rag-eval", ctrl.evaluateRag);
router.post("/safety", ctrl.auditSafety);
router.post("/multilingual", ctrl.processMultilingual);
router.post("/benchmarks", ctrl.runBenchmarks);
router.post("/inference", ctrl.runEfficientInference);

router.get("/experiments", ctrl.listExperiments);
router.post("/experiments", ctrl.logExperiment);
router.post("/experiments/compare", ctrl.compareExperiments);
router.delete("/experiments/:id", ctrl.deleteExperiment);

module.exports = router;
