const express = require("express");
const ctrl = require("../controllers/multiAgentController");
const { createRateLimiter } = require("../middleware/rateLimiter");

const router = express.Router();
router.use(createRateLimiter());

router.get("/registry", ctrl.getRegistry);
router.get("/framework", ctrl.getFramework);
router.post("/framework", ctrl.setFramework);

router.get("/workflows", ctrl.getWorkflowHistory);
router.post("/workflows", ctrl.createWorkflow);
router.post("/workflows/run", ctrl.runWorkflow);
router.get("/workflows/:id", ctrl.getWorkflowStatus);
router.post("/workflows/:id/run", ctrl.runWorkflow);
router.post("/workflows/:id/pause", ctrl.pauseWorkflow);
router.post("/workflows/:id/resume", ctrl.resumeWorkflow);
router.post("/workflows/:id/cancel", ctrl.cancelWorkflow);
router.post("/workflows/:id/approve", ctrl.approveWorkflow);
router.get("/workflows/:id/logs", ctrl.getAgentLogs);
router.get("/workflows/:id/trace", ctrl.getExecutionTrace);
router.get("/workflows/:id/artifacts", ctrl.getArtifacts);
router.get("/workflows/:id/memory", ctrl.getMemory);

router.get("/memory", ctrl.getMemory);
router.get("/observability", ctrl.getObservability);

module.exports = router;
