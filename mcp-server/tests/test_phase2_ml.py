import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

MCP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MCP_ROOT))

from ml.pipelines import (  # noqa: E402
    train_anomaly_detection,
    train_classification,
    train_clustering,
    train_forecasting,
    train_recommendation,
    train_regression,
)
from ml.preprocessing import FeatureEngineeringTransformer, analyze_ml_dataset  # noqa: E402
from ml.registry import (  # noqa: E402
    delete_saved_model,
    list_saved_models,
    load_saved_model_artifact,
    predict_with_model,
    recommend_from_bundle,
)


class TestPhase2MachineLearning(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.prev_models_dir = os.environ.get("DATALYZE_MODELS_DIR")
        os.environ["DATALYZE_MODELS_DIR"] = self.tmp_dir.name

        rng = np.random.default_rng(42)
        n = 40
        spend = rng.uniform(1000, 10000, size=n)
        visits = spend * 0.04 + rng.normal(0, 15, size=n)
        region = rng.choice(["North", "South", "East", "West"], size=n)
        revenue = 3.2 * spend + 45.0 * visits + rng.normal(0, 500, size=n)
        tier = np.where(revenue > np.median(revenue), "Enterprise", "Standard")
        dates = pd.date_range("2026-01-01", periods=n, freq="W").strftime("%Y-%m-%d")

        self.df = pd.DataFrame({
            "order_id": [f"ORD-{100 + i}" for i in range(n)],
            "date": dates,
            "region": region,
            "spend": np.round(spend, 2),
            "visits": np.round(visits, 1),
            "revenue": np.round(revenue, 2),
            "tier": tier,
        })
        # Inject one missing cell to test imputation + missing indicator
        self.df.loc[3, "visits"] = np.nan

    def tearDown(self):
        if self.prev_models_dir is None:
            os.environ.pop("DATALYZE_MODELS_DIR", None)
        else:
            os.environ["DATALYZE_MODELS_DIR"] = self.prev_models_dir
        self.tmp_dir.cleanup()

    def test_preprocessing_and_feature_engineering(self):
        profile = analyze_ml_dataset(self.df)
        self.assertIn("revenue", profile["numeric_columns"])
        self.assertIn("order_id", profile["id_columns"])
        self.assertIn("date", profile["date_columns"])
        self.assertIn("regression", profile["recommended_tasks"])
        self.assertIn("classification", profile["recommended_tasks"])

        fe = FeatureEngineeringTransformer(enable_feature_engineering=True)
        train_df = self.df.iloc[:30][["date", "region", "spend", "visits"]]
        test_df = self.df.iloc[30:][["date", "region", "spend", "visits"]]
        tr_out = fe.fit_transform(train_df)
        te_out = fe.transform(test_df)
        self.assertEqual(list(tr_out.columns), list(te_out.columns))
        self.assertIn("date__year", tr_out.columns)
        self.assertIn("visits__is_missing", tr_out.columns)

    def test_regression_train_persist_predict_and_report(self):
        res = train_regression(
            self.df,
            target_column="revenue",
            dataset_name="sales_test",
            cv_folds=3,
            enable_tuning=True,
            enable_feature_selection=True,
        )
        self.assertTrue(res["success"])
        self.assertGreater(res["metrics"]["r2"], 0.7)
        self.assertTrue(res["report"]["markdown"])
        self.assertEqual(len(list_saved_models()), 1)

        pred = predict_with_model(
            res["model_id"],
            [{"date": "2026-05-01", "region": "North", "spend": 5000, "visits": 200, "tier": "Enterprise"}],
        )
        self.assertTrue(pred["success"])
        self.assertEqual(len(pred["predictions"]), 1)
        self.assertIsInstance(pred["predictions"][0]["prediction"], float)

        self.assertTrue(delete_saved_model(res["model_id"]))
        self.assertEqual(len(list_saved_models()), 0)

    def test_classification_train_and_predict(self):
        res = train_classification(
            self.df.drop(columns=["revenue"]),
            target_column="tier",
            dataset_name="tier_clf",
            cv_folds=3,
            enable_tuning=True,
        )
        self.assertTrue(res["success"])
        self.assertGreaterEqual(res["metrics"]["accuracy"], 0.65)
        self.assertIn("confusion_matrix", res["visualizations"])

        pred = predict_with_model(
            res["model_id"],
            [{"date": "2026-05-01", "region": "East", "spend": 9000, "visits": 360}],
        )
        self.assertTrue(pred["success"])
        self.assertIn(pred["predictions"][0]["prediction"], ["Enterprise", "Standard"])
        self.assertIn("probabilities", pred["predictions"][0])

    def test_clustering_segmentation(self):
        res = train_clustering(self.df, dataset_name="segments", n_clusters=3)
        self.assertTrue(res["success"])
        self.assertEqual(res["metrics"]["n_clusters"], 3)
        self.assertEqual(len(res["cluster_profiles"]), 3)
        self.assertTrue(res["visualizations"]["pca_scatter"])

        pred = predict_with_model(
            res["model_id"],
            [{"date": "2026-05-01", "region": "West", "spend": 4500, "visits": 180, "revenue": 19000, "tier": "Standard"}],
        )
        self.assertTrue(pred["success"])
        self.assertIn("segment_label", pred["predictions"][0])

    def test_recommendation_engine(self):
        res = train_recommendation(self.df, dataset_name="rec_catalog", id_column="order_id", top_n=4)
        self.assertTrue(res["success"])
        self.assertEqual(len(res["sample_recommendations"]), 4)
        bundle = load_saved_model_artifact(res["model_id"])
        rec = recommend_from_bundle(bundle, item_index=2, top_n=3)
        self.assertEqual(len(rec["recommendations"]), 3)
        self.assertNotEqual(rec["recommendations"][0]["item_index"], 2)

    def test_time_series_forecasting(self):
        res = train_forecasting(
            self.df,
            date_column="date",
            target_column="revenue",
            dataset_name="ts_revenue",
            horizon=5,
        )
        self.assertTrue(res["success"])
        self.assertEqual(len(res["visualizations"]["forecast"]), 5)
        pred = predict_with_model(res["model_id"], [{"horizon": 4}], top_n=4)
        self.assertEqual(len(pred["forecasts"]), 4)

    def test_anomaly_detection(self):
        anom_df = self.df.copy()
        anom_df.loc[len(anom_df) - 1, "spend"] = 250000.0
        anom_df.loc[len(anom_df) - 1, "revenue"] = 990000.0
        res = train_anomaly_detection(anom_df, dataset_name="anom_scan", contamination=0.1)
        self.assertTrue(res["success"])
        self.assertGreaterEqual(res["metrics"]["anomaly_count"], 1)

        pred = predict_with_model(
            res["model_id"],
            [{"date": "2026-06-01", "region": "North", "spend": 250000, "visits": 200, "revenue": 990000, "tier": "Enterprise"}],
        )
        self.assertTrue(pred["success"])
        self.assertTrue(pred["predictions"][0]["is_anomaly"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
