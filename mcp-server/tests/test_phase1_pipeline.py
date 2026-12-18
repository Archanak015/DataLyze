import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

MCP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MCP_ROOT))

import server  # noqa: E402
from agents.ingestion_pipeline import clean_and_normalize_dataframe  # noqa: E402
from utils.sql_runner import list_sqlite_tables, query_sqlite  # noqa: E402


class TestPhase1Pipeline(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"id": 1, "department": "Cardiology", "revenue": 12000.0, "visits": 10},
            {"id": 2, "department": "Neurology", "revenue": 15000.0, "visits": 12},
            {"id": 3, "department": "Orthopedics", "revenue": 8000.0, "visits": 8},
            {"id": 4, "department": "Cardiology", "revenue": 14000.0, "visits": 11},
            {"id": 5, "department": "Emergency", "revenue": 95000.0, "visits": 60},
        ]
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w", encoding="utf-8") as f:
            pd.DataFrame(self.rows).to_csv(f, index=False)
            self.csv_path = f.name

    def tearDown(self):
        if os.path.exists(self.csv_path):
            os.remove(self.csv_path)

    def test_profile_and_stats_tools(self):
        prof = server.profile_dataset(self.csv_path)
        self.assertTrue(prof["success"])
        self.assertEqual(prof["rows"], 5)
        self.assertEqual(prof["columns"], 4)
        self.assertIn("revenue", prof["numeric_columns"])
        self.assertIn("department", prof["categorical_columns"])

        stats = server.statistical_analysis(self.csv_path)
        self.assertTrue(stats["success"])
        self.assertIn("revenue", stats["statistics"])

        corr = server.correlation_analysis(self.csv_path)
        self.assertTrue(corr["success"])
        self.assertGreater(corr["correlation_matrix"]["revenue"]["visits"], 0.9)

        anom = server.anomaly_detection(self.csv_path)
        self.assertTrue(anom["success"])
        self.assertGreaterEqual(anom["total_anomalies"], 1)

        viz = server.visualization_data(self.csv_path)
        self.assertTrue(viz["success"])
        self.assertEqual(viz["chart_type"], "scatter")

    def test_load_json_nested_payload(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w", encoding="utf-8") as jf:
            json.dump({"records": self.rows}, jf)
            json_path = jf.name
        try:
            df = server.load_dataset(json_path)
            self.assertEqual(len(df), 5)
            self.assertIn("department", df.columns)
        finally:
            if os.path.exists(json_path):
                os.remove(json_path)

    def test_ingestion_pipeline_cleaning(self):
        dirty_df = pd.DataFrame([
            {"user.name": " Alice ", "amount": "1200", "status": "N/A"},
            {"user.name": " Alice ", "amount": "1200", "status": "null"},
            {"user.name": "Bob", "amount": "2500", "status": "active"},
        ])
        cleaned = clean_and_normalize_dataframe(dirty_df)
        meta = cleaned["metadata"]
        self.assertEqual(meta["total_rows_original"], 3)
        self.assertEqual(meta["duplicates_removed"], 1)
        self.assertEqual(meta["total_rows_cleaned"], 2)
        self.assertIn("user_name", meta["column_names"])
        self.assertIn("amount", meta["numeric_columns"])

    def test_sqlite_runner_with_limit(self):
        tables = list_sqlite_tables("sample")
        self.assertTrue(tables["success"])
        self.assertIn("sales_orders", tables["tables"])

        res = query_sqlite("sample", "SELECT * FROM sales_orders ORDER BY order_id", limit=2)
        self.assertTrue(res["success"])
        self.assertEqual(res["rowCount"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
