const express = require("express");
const dlController = require("../controllers/dlController");

const router = express.Router();

router.post("/train", dlController.trainModel);
router.post("/predict", dlController.predict);
router.post("/sentiment", dlController.analyzeSentiment);
router.post("/transformers/features", dlController.extractFeatures);
router.get("/models", dlController.listModels);
router.get("/models/:modelId", dlController.getModel);
router.get("/models/:modelId/evaluate", dlController.evaluateModel);
router.get("/models/:modelId/download", dlController.downloadModel);
router.delete("/models/:modelId", dlController.deleteModel);

module.exports = router;
