const express = require("express");
const mlController = require("../controllers/mlController");

const router = express.Router();

router.post("/preprocess-preview", mlController.preprocessPreview);
router.post("/train", mlController.trainModel);
router.post("/predict", mlController.predict);
router.post("/recommend", mlController.recommend);
router.get("/models", mlController.listModels);
router.get("/models/:modelId", mlController.getModel);
router.get("/models/:modelId/report", mlController.downloadReport);
router.delete("/models/:modelId", mlController.deleteModel);

module.exports = router;
