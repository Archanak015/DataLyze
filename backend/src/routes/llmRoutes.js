const express = require("express");
const llmController = require("../controllers/llmController");
const { createRateLimiter } = require("../middleware/rateLimiter");

const router = express.Router();
const llmRateLimiter = createRateLimiter();

router.use(llmRateLimiter);

router.post("/chat", llmController.chat);
router.post("/chat/stream", llmController.chatStream);
router.post("/summarize", llmController.summarize);
router.post("/explain-chart", llmController.explainChart);
router.post("/report", llmController.generateReport);
router.post("/trends", llmController.analyzeTrends);
router.post("/recommendations", llmController.generateRecommendations);
router.get("/conversations", llmController.listConversations);
router.get("/conversations/:sessionId", llmController.getConversation);
router.delete("/conversations/:sessionId", llmController.deleteConversation);
router.get("/providers", llmController.getProviders);
router.post("/config", llmController.updateConfig);
router.get("/prompts", llmController.listPrompts);
router.get("/observability", llmController.getObservability);

module.exports = router;
