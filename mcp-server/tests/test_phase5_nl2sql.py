import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

MCP_SERVER_DIR = Path(__file__).resolve().parent.parent
if str(MCP_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(MCP_SERVER_DIR))

from nl2sql.agent import DataLyzeSQLDatabase, SQLAgent, SQLDatabaseToolkit, ask_nl2sql  # noqa: E402
from nl2sql.connections import (  # noqa: E402
    delete_connection,
    list_connections,
    save_connection,
    translate_sql_to_mongo_pipeline,
)
from nl2sql.explainer import explain_sql_query  # noqa: E402
from nl2sql.observability import get_nl2sql_observability  # noqa: E402
from nl2sql.optimizer import analyze_query_performance  # noqa: E402
from nl2sql.schema_intel import inspect_database_schema, retrieve_relevant_tables  # noqa: E402
from nl2sql.security import get_audit_logs, validate_sql_query  # noqa: E402
from nl2sql.storage import (  # noqa: E402
    clear_query_history,
    delete_saved_query,
    list_query_history,
    list_saved_queries,
    save_query,
)
from nl2sql.visualizer import recommend_visualizations  # noqa: E402


class Phase5NL2SQLSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        base = Path(self.tmp_dir.name)
        self.env_keys = [
            "DATALYZE_NL2SQL_AUDIT_PATH",
            "DATALYZE_NL2SQL_CONN_PATH",
            "DATALYZE_NL2SQL_HISTORY_PATH",
            "DATALYZE_NL2SQL_SAVED_PATH",
            "DATALYZE_NL2SQL_MEMORY_DIR",
            "DATALYZE_NL2SQL_OBS_PATH",
            "DATALYZE_LLM_OBS_PATH",
            "DATALYZE_LLM_CONFIG_PATH",
            "LLM_DEFAULT_PROVIDER",
        ]
        self.old_env = {k: os.environ.get(k) for k in self.env_keys}

        os.environ["DATALYZE_NL2SQL_AUDIT_PATH"] = str(base / "audit.json")
        os.environ["DATALYZE_NL2SQL_CONN_PATH"] = str(base / "conns.json")
        os.environ["DATALYZE_NL2SQL_HISTORY_PATH"] = str(base / "history.json")
        os.environ["DATALYZE_NL2SQL_SAVED_PATH"] = str(base / "saved.json")
        os.environ["DATALYZE_NL2SQL_MEMORY_DIR"] = str(base / "memory")
        os.environ["DATALYZE_NL2SQL_OBS_PATH"] = str(base / "obs.json")
        os.environ["DATALYZE_LLM_OBS_PATH"] = str(base / "llm_obs.json")
        os.environ["DATALYZE_LLM_CONFIG_PATH"] = str(base / "llm_cfg.json")
        os.environ["LLM_DEFAULT_PROVIDER"] = "grounded_analyst"

        # Temp writable SQLite DB to test explicit FK detection & write RBAC
        self.custom_db_path = str(base / "custom_fk.db")
        conn = sqlite3.connect(self.custom_db_path)
        conn.executescript(
            """
            CREATE TABLE departments (dept_id INTEGER PRIMARY KEY, dept_name TEXT);
            CREATE TABLE employees (
                emp_id INTEGER PRIMARY KEY,
                full_name TEXT,
                dept_id INTEGER,
                salary REAL,
                FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
            );
            INSERT INTO departments VALUES (1, 'Engineering'), (2, 'Sales');
            INSERT INTO employees VALUES (10, 'Alice', 1, 140000), (11, 'Bob', 2, 95000);
            """
        )
        conn.commit()
        conn.close()

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp_dir.cleanup()

    def test_sql_validation_injection_blocks_and_rbac_writes(self) -> None:
        ok = validate_sql_query("SELECT category, SUM(revenue) FROM sales_orders GROUP BY category;")
        self.assertTrue(ok["valid"])
        self.assertEqual(ok["operation"], "read")

        for unsafe_sql in (
            "DROP TABLE sales_orders;",
            "SELECT * FROM customers; DROP TABLE customers;",
            "SELECT * FROM customers WHERE name = 'x' OR 1=1;",
            "SELECT * FROM customers WHERE SLEEP(5) = 0;",
            "INSERT INTO customers VALUES (99, 'X', 'Y', 'Z', 0);",
        ):
            res = validate_sql_query(unsafe_sql)
            self.assertFalse(res["valid"], f"Expected invalid for: {unsafe_sql}")

        # Write query denied for viewer, allowed when explicit write permission + admin role set
        viewer_write = validate_sql_query("UPDATE employees SET salary = 150000 WHERE emp_id = 10;", allow_write=True, user_role="viewer")
        self.assertFalse(viewer_write["valid"])

        admin_write = validate_sql_query("UPDATE employees SET salary = 150000 WHERE emp_id = 10;", allow_write=True, user_role="admin")
        self.assertTrue(admin_write["valid"])
        self.assertEqual(admin_write["operation"], "write")

    def test_schema_intelligence_fks_inferred_joins_and_embeddings(self) -> None:
        # Built-in sample ecommerce inferred joins
        sample_schema = inspect_database_schema("sample_ecommerce")
        self.assertTrue(sample_schema["success"])
        self.assertEqual(sample_schema["table_count"], 3)
        self.assertGreater(len(sample_schema["relationships"]), 0)
        self.assertGreater(sample_schema["schema_embedding_index"]["vocab_dimensions"], 0)

        relevant = retrieve_relevant_tables("revenue by customer loyalty segment", sample_schema)
        names = [r["table"] for r in relevant]
        self.assertIn("sales_orders", names)

        # Declared FK detection on custom SQLite DB
        fk_schema = inspect_database_schema(inline_config={"id": "fk_db", "type": "sqlite", "path": self.custom_db_path})
        self.assertTrue(any(r["type"] == "declared_fk" and r["from_table"] == "employees" for r in fk_schema["relationships"]))

    def test_langchain_database_toolkit_and_sql_agent_complex_queries(self) -> None:
        db = DataLyzeSQLDatabase("sample_ecommerce")
        toolkit = SQLDatabaseToolkit(db)
        tool_names = [t.name for t in toolkit.get_tools()]
        self.assertIn("sql_db_list_tables", tool_names)
        self.assertIn("sql_db_schema", tool_names)
        self.assertIn("sql_db_query_checker", tool_names)
        self.assertIn("sql_db_query", tool_names)
        self.assertIn("sql_db_explain", tool_names)

        # Multi-table join + GROUP BY + HAVING + sorting + pagination
        res1 = ask_nl2sql(
            "Show total revenue by category sorted highest top 3",
            connection_id="sample_ecommerce",
            session_id="sess_nl2sql",
            provider="grounded_analyst",
        )
        self.assertTrue(res1["success"])
        self.assertGreater(res1["row_count"], 0)
        self.assertLessEqual(res1["row_count"], 3)
        self.assertIn("GROUP BY", res1["sql"].upper())
        self.assertTrue(res1["explanation"]["plain_english"])
        self.assertGreaterEqual(res1["optimization"]["efficiency_score"], 10)
        self.assertIn(res1["visualization"]["recommended_chart"], {"bar", "pie", "line", "table"})

        # Window function
        res_win = ask_nl2sql(
            "Rank sales orders by revenue top 5",
            connection_id="sample_ecommerce",
            session_id="sess_nl2sql",
            provider="grounded_analyst",
        )
        self.assertIn("OVER (", res_win["sql"].upper())
        self.assertEqual(res_win["row_count"], 5)

        # Nested subquery / CTE (`above average`)
        res_cte = ask_nl2sql(
            "Show orders with revenue above average",
            connection_id="sample_ecommerce",
            session_id="sess_nl2sql",
            provider="grounded_analyst",
        )
        self.assertIn("WITH", res_cte["sql"].upper())
        self.assertGreater(res_cte["row_count"], 0)

        # Multi-table JOIN with customers segment
        res_join = ask_nl2sql(
            "Show total revenue by customer segment",
            connection_id="sample_ecommerce",
            session_id="sess_nl2sql",
            provider="grounded_analyst",
        )
        self.assertIn("JOIN customers", res_join["sql"])
        self.assertGreater(res_join["row_count"], 0)

        # Date filter
        res_date = ask_nl2sql(
            "Show monthly revenue between 2025-01 and 2025-04",
            connection_id="sample_ecommerce",
            session_id="sess_nl2sql",
            provider="grounded_analyst",
        )
        self.assertIn("BETWEEN '2025-01' AND '2025-04'", res_date["sql"])
        self.assertGreater(res_date["row_count"], 0)

    def test_optimizer_explainer_visualizer_and_mongo_translation(self) -> None:
        opt = analyze_query_performance("SELECT * FROM sales_orders WHERE city LIKE '%bai';", connection_id="sample_ecommerce")
        self.assertLess(opt["efficiency_score"], 90)
        self.assertTrue(len(opt["warnings"]) >= 2)
        self.assertTrue(len(opt["suggestions"]) >= 2)

        exp = explain_sql_query(
            "SELECT category, SUM(revenue) AS rev FROM sales_orders GROUP BY category ORDER BY rev DESC;",
            question="Revenue by category",
            result_columns=["category", "rev"],
            provider="grounded_analyst",
        )
        self.assertTrue(exp["plain_english"])
        self.assertTrue(exp["aggregation_explanation"])

        col, pipeline = translate_sql_to_mongo_pipeline(
            "SELECT region, SUM(revenue) AS total_rev FROM orders WHERE status = 'paid' GROUP BY region ORDER BY total_rev DESC LIMIT 10"
        )
        self.assertEqual(col, "orders")
        stages = [list(s.keys())[0] for s in pipeline]
        self.assertEqual(stages, ["$match", "$group", "$project", "$sort", "$limit"])

        # Visualization recommendation checks across chart types
        kpi_v = recommend_visualizations([{"total_revenue": 12000, "order_count": 20}])
        self.assertEqual(kpi_v["recommended_chart"], "kpi")

        line_v = recommend_visualizations(
            [{"order_month": "2025-01", "revenue": 1000}, {"order_month": "2025-02", "revenue": 1400}, {"order_month": "2025-03", "revenue": 1800}],
            question="monthly revenue trend",
        )
        self.assertEqual(line_v["recommended_chart"], "line")

        heat_v = recommend_visualizations(
            [
                {"region": "North", "category": "Software", "revenue": 500},
                {"region": "North", "category": "Hardware", "revenue": 200},
                {"region": "South", "category": "Software", "revenue": 300},
                {"region": "South", "category": "Hardware", "revenue": 150},
            ],
            question="heatmap matrix of region by category",
        )
        self.assertEqual(heat_v["recommended_chart"], "heatmap")
        self.assertGreater(len(heat_v["heatmap"]["cells"]), 0)

    def test_connections_storage_observability_and_audit(self) -> None:
        saved_conn = save_connection({"name": "Custom FK DB", "type": "sqlite", "path": self.custom_db_path})
        self.assertEqual(saved_conn["id"], "custom_fk_db")
        self.assertTrue(any(c["id"] == "custom_fk_db" for c in list_connections()))

        ask_nl2sql("Show salary by dept_name", connection_id="custom_fk_db", provider="grounded_analyst")

        sq = save_query(title="Department Salaries", sql="SELECT dept_id, SUM(salary) FROM employees GROUP BY dept_id;")
        self.assertEqual(len(list_saved_queries()), 1)
        self.assertTrue(delete_saved_query(sq["id"]))

        self.assertGreaterEqual(len(list_query_history()), 1)
        clear_query_history()
        self.assertEqual(len(list_query_history()), 0)

        obs = get_nl2sql_observability()
        self.assertGreaterEqual(obs["totals"]["queries"], 1)
        self.assertGreaterEqual(len(get_audit_logs()), 1)
        self.assertTrue(delete_connection("custom_fk_db"))


if __name__ == "__main__":
    unittest.main()
