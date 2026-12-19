import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

MCP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MCP_ROOT))

from dl.registry import (  # noqa: E402
    delete_dl_model,
    get_dl_model_artifact_path,
    list_dl_models,
    load_dl_model_bundle,
)
from dl.tabular_nn import predict_tabular_nn, train_tabular_nn  # noqa: E402
from dl.text_nlp import predict_text_model, score_sentiment_batch, train_text_classifier  # noqa: E402
from dl.transformers_hub import (  # noqa: E402
    extract_transformer_features,
    predict_transformer_model,
    train_transformer_classifier,
)
from dl.vision_cnn import predict_image_model, train_image_classifier  # noqa: E402


class TestPhase3DeepLearning(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.prev_dir = os.environ.get("DATALYZE_DL_MODELS_DIR")
        os.environ["DATALYZE_DL_MODELS_DIR"] = self.tmp_dir.name

        rng = np.random.default_rng(7)
        n = 36
        spend = rng.uniform(1000, 9000, size=n)
        visits = spend * 0.04 + rng.normal(0, 10, size=n)
        region = rng.choice(["North", "South", "East", "West"], size=n)
        revenue = 2.8 * spend + 40.0 * visits + rng.normal(0, 250, size=n)
        tier = np.where(revenue > np.median(revenue), "Enterprise", "Standard")

        self.tabular_df = pd.DataFrame({
            "region": region,
            "spend": np.round(spend, 2),
            "visits": np.round(visits, 1),
            "revenue": np.round(revenue, 2),
            "tier": tier,
        })

        self.nlp_df = pd.DataFrame([
            {"text": "Excellent analytics and fast charts!", "category": "Praise", "sentiment": "Positive"},
            {"text": "Great performance and helpful support", "category": "Praise", "sentiment": "Positive"},
            {"text": "Amazing product love this dashboard", "category": "Praise", "sentiment": "Positive"},
            {"text": "Reliable predictions and super clean UI", "category": "Praise", "sentiment": "Positive"},
            {"text": "Best software for team reporting", "category": "Praise", "sentiment": "Positive"},
            {"text": "Terrible crash and broken file upload", "category": "Bug", "sentiment": "Negative"},
            {"text": "Awful error when exporting report", "category": "Bug", "sentiment": "Negative"},
            {"text": "Slow loading and buggy dashboard", "category": "Bug", "sentiment": "Negative"},
            {"text": "Worst crash every time I open SQL", "category": "Bug", "sentiment": "Negative"},
            {"text": "Broken login button and horrible errors", "category": "Bug", "sentiment": "Negative"},
            {"text": "Standard daily check of quarterly CSV", "category": "General", "sentiment": "Neutral"},
            {"text": "Basic export worked as expected today", "category": "General", "sentiment": "Neutral"},
            {"text": "Neutral layout update for table view", "category": "General", "sentiment": "Neutral"},
            {"text": "Regular data sync finished on schedule", "category": "General", "sentiment": "Neutral"},
            {"text": "Acceptable speed on medium files", "category": "General", "sentiment": "Neutral"},
        ])

    def tearDown(self):
        if self.prev_dir is None:
            os.environ.pop("DATALYZE_DL_MODELS_DIR", None)
        else:
            os.environ["DATALYZE_DL_MODELS_DIR"] = self.prev_dir
        self.tmp_dir.cleanup()

    def test_tabular_nn_regression_and_versioning(self):
        res1 = train_tabular_nn(
            self.tabular_df,
            task_type="regression",
            target_column="revenue",
            dataset_name="sales_dl",
            hidden_layers=[32, 16],
            activation="gelu",
            epochs=18,
            patience=5,
        )
        self.assertTrue(res1["success"])
        self.assertEqual(res1["version"], "v1")
        self.assertIn("rmse", res1["metrics"])
        self.assertTrue(res1["visualizations"]["training_curves"])

        bundle = load_dl_model_bundle(res1["model_id"])
        pred = predict_tabular_nn(bundle, [{"region": "North", "spend": 5000, "visits": 200, "tier": "Enterprise"}])
        self.assertTrue(pred["success"])
        self.assertIsInstance(pred["predictions"][0]["prediction"], float)

        # Second training on same family increments version to v2
        res2 = train_tabular_nn(
            self.tabular_df,
            task_type="regression",
            target_column="revenue",
            dataset_name="sales_dl",
            epochs=10,
        )
        self.assertEqual(res2["version"], "v2")
        self.assertTrue(get_dl_model_artifact_path(res2["model_id"]).exists())
        self.assertEqual(len(list_dl_models()), 2)
        self.assertTrue(delete_dl_model(res1["model_id"]))
        self.assertEqual(len(list_dl_models()), 1)

    def test_tabular_nn_classification_curves(self):
        res = train_tabular_nn(
            self.tabular_df.drop(columns=["revenue"]),
            task_type="classification",
            target_column="tier",
            dataset_name="tier_dl",
            hidden_layers=[32, 16],
            epochs=20,
        )
        self.assertTrue(res["success"])
        self.assertIn("accuracy", res["metrics"])
        self.assertIn("confusion_matrix", res["visualizations"])
        self.assertTrue(res["visualizations"]["roc_curves"])
        self.assertTrue(res["visualizations"]["pr_curves"])

        bundle = load_dl_model_bundle(res["model_id"])
        pred = predict_tabular_nn(bundle, [{"region": "East", "spend": 8500, "visits": 340}])
        self.assertIn(pred["predictions"][0]["prediction"], ["Enterprise", "Standard"])
        self.assertIn("confidence", pred["predictions"][0])

    def test_text_classification_and_sentiment(self):
        res = train_text_classifier(
            self.nlp_df,
            text_column="text",
            target_column="category",
            dataset_name="reviews",
            epochs=10,
            batch_size=4,
        )
        self.assertTrue(res["success"])
        self.assertEqual(len(res["class_labels"]), 3)
        self.assertTrue(res["visualizations"]["confusion_matrix"])

        bundle = load_dl_model_bundle(res["model_id"])
        pred = predict_text_model(bundle, ["Excellent fast dashboard", "Broken crash error"])
        self.assertEqual(len(pred["predictions"]), 2)

        bin_sent = score_sentiment_batch(["Amazing product!", "Terrible broken crash"], mode="binary")
        self.assertEqual(bin_sent["predictions"][0]["sentiment"], "Positive")
        self.assertEqual(bin_sent["predictions"][1]["sentiment"], "Negative")

        multi_sent = score_sentiment_batch(["Standard quarterly table check"], mode="multiclass")
        self.assertIn(multi_sent["predictions"][0]["sentiment"], ["Positive", "Neutral", "Negative"])

    def test_vision_cnn_and_transfer_learning(self):
        cnn_res = train_image_classifier(
            architecture="simple_cnn",
            augment=True,
            image_size=48,
            epochs=3,
            batch_size=8,
        )
        self.assertTrue(cnn_res["success"])
        self.assertEqual(len(cnn_res["class_labels"]), 3)
        self.assertTrue(cnn_res["sample_image_base64"])

        bundle = load_dl_model_bundle(cnn_res["model_id"])
        pred = predict_image_model(bundle, image_base64=cnn_res["sample_image_base64"])
        self.assertTrue(pred["success"])
        self.assertIn(pred["predictions"][0]["prediction"], cnn_res["class_labels"])

        resnet_res = train_image_classifier(
            architecture="resnet18",
            pretrained=False,
            freeze_backbone=True,
            image_size=48,
            epochs=2,
            batch_size=8,
        )
        self.assertTrue(resnet_res["success"])
        self.assertTrue(resnet_res["training_summary"]["transfer_learning"])

    def test_transformers_finetune_and_feature_extraction(self):
        feats = extract_transformer_features(
            ["Fast analytics engine", "Slow broken database"],
            model_name="local-distilbert",
        )
        self.assertTrue(feats["success"])
        self.assertEqual(feats["embedding_dim"], 64)
        self.assertEqual(len(feats["cosine_similarity_matrix"]), 2)

        tr_res = train_transformer_classifier(
            self.nlp_df,
            text_column="text",
            target_column="sentiment",
            dataset_name="hf_sent",
            model_name="local-distilbert",
            epochs=4,
            batch_size=4,
        )
        self.assertTrue(tr_res["success"])
        self.assertIn("accuracy", tr_res["metrics"])

        bundle = load_dl_model_bundle(tr_res["model_id"])
        pred = predict_transformer_model(bundle, ["Love the clean interface!"])
        self.assertTrue(pred["success"])
        self.assertIn("confidence", pred["predictions"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
