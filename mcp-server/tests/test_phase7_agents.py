import os
import sys
import tempfile
import unittest
from pathlib import Path

MCP_SERVER_DIR = Path(__file__).resolve().parent.parent
if str(MCP_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(MCP_SERVER_DIR))

from multi_agent.agents import get_agent_registry  # noqa: E402
from multi_agent.runner import execute_multi_agent_action  # noqa: E402
from multi_agent.security import authorize_tool_call, check_execution_limits  # noqa: E402


class Phase7AgentsSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        base = Path(self.tmp_dir.name)
        self.env_keys = [
            "DATALYZE_AGENT_WORKFLOWS_DIR",
            "DATALYZE_AGENT_LTM_PATH",
            "DATALYZE_AGENT_AUDIT_PATH",
            "DATALYZE_AGENT_OBS_PATH",
            "DATALYZE_AGENT_CONFIG_PATH",
            "DATALYZE_ML_MODELS_DIR",
            "DATALYZE_LLM_OBS_PATH",
            "DATALYZE_LLM_CONFIG_PATH",
            "LLM_DEFAULT_PROVIDER",
            "AGENT_FRAMEWORK",
        ]
        self.old_env = {k: os.environ.get(k) for k in self.env_keys}

        os.environ["DATALYZE_AGENT_WORKFLOWS_DIR"] = str(base / "workflows")
        os.environ["DATALYZE_AGENT_LTM_PATH"] = str(base / "ltm.json")
        os.environ["DATALYZE_AGENT_AUDIT_PATH"] = str(base / "audit.json")
        os.environ["DATALYZE_AGENT_OBS_PATH"] = str(base / "obs.json")
        os.environ["DATALYZE_AGENT_CONFIG_PATH"] = str(base / "fw.json")
        os.environ["DATALYZE_ML_MODELS_DIR"] = str(base / "ml_models")
        os.environ["DATALYZE_LLM_OBS_PATH"] = str(base / "llm_obs.json")
        os.environ["DATALYZE_LLM_CONFIG_PATH"] = str(base / "llm_cfg.json")
        os.environ["LLM_DEFAULT_PROVIDER"] = "grounded_analyst"

    def tearDown(self) -> None:
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp_dir.cleanup()

    def test_16_agents_registry_and_security_authorization(self) -> None:
        agents = get_agent_registry()
        self.assertGreaterEqual(len(agents), 16)
        required_ids = {
            "orchestrator", "planning", "data_ingestion", "data_cleaning",
            "feature_engineering", "machine_learning", "deep_learning",
            "sql", "rag", "visualization", "business_analyst",
            "executive_report", "validation", "critic", "security", "monitoring",
        }
        self.assertTrue(required_ids.issubset({a["agent_id"] for a in agents}))
        for a in agents:
            self.assertIn("role", a)
            self.assertIn("goals", a)
            self.assertIn("tools", a)
            self.assertIn("memory", a)
            self.assertIn("reasoning", a)
            self.assertIn("status", a)
            self.assertIn("execution_logs", a)

        self.assertTrue(authorize_tool_call("machine_learning", "ml_auto_train", "analyst")["authorized"])
        self.assertFalse(authorize_tool_call("data_cleaning", "ml_auto_train", "analyst")["authorized"])
        self.assertFalse(authorize_tool_call("machine_learning", "ml_auto_train", "viewer")["authorized"])

        with self.assertRaises(RuntimeError):
            check_execution_limits(step_count=99, elapsed_seconds=1.0)

    def test_autonomous_workflow_langgraph_and_retries(self) -> None:
        res = execute_multi_agent_action("run", {
            "goal": "Analyze this sales dataset.",
            "framework": "langgraph",
            "simulateFailTaskId": "t_clean",
        })
        self.assertTrue(res["success"])
        wf = res["workflow"]
        self.assertEqual(wf["status"], "completed")
        self.assertEqual(wf["framework"], "langgraph")
        self.assertGreaterEqual(wf["metrics"]["total_retries"], 1)

        artifacts = wf["shared_workspace"]["artifacts"]
        self.assertIn("data_ingestion", artifacts)
        self.assertIn("data_cleaning", artifacts)
        self.assertIn("feature_engineering", artifacts)
        self.assertIn("machine_learning", artifacts)
        self.assertIn("visualization", artifacts)
        self.assertIn("executive_report", artifacts)

        trace = execute_multi_agent_action("trace", {"workflowId": wf["workflow_id"]})
        self.assertTrue(len(trace["events"]) >= 5)
        self.assertTrue(len(trace["messages"]) >= 5)

    def test_interchangeable_frameworks_crewai_autogen_and_custom_dag(self) -> None:
        for fw in ("crewai", "autogen"):
            cfg = execute_multi_agent_action("framework_set", {"framework": fw})
            self.assertEqual(cfg["active_framework"], fw)

            custom_tasks = [
                {"task_id": "s1", "agent_id": "data_ingestion", "title": "Ingest", "depends_on": []},
                {"task_id": "s2", "agent_id": "data_cleaning", "title": "Clean", "depends_on": ["s1"]},
                {"task_id": "s3", "agent_id": "visualization", "title": "Visualize", "depends_on": ["s2"]},
                {"task_id": "s4", "agent_id": "executive_report", "title": "Executive Summary", "depends_on": ["s3"]},
            ]
            run_res = execute_multi_agent_action("run", {
                "goal": "Custom compact analytics workflow",
                "framework": fw,
                "customTasks": custom_tasks,
            })
            self.assertEqual(run_res["workflow"]["status"], "completed")
            self.assertEqual(run_res["workflow"]["framework"], fw)

    def test_human_in_the_loop_checkpoint_approval_override_pause_cancel(self) -> None:
        created = execute_multi_agent_action("create", {
            "goal": "Analyze sales dataset with human checkpoint",
            "framework": "langgraph",
            "requireApproval": True,
            "autoRun": True,
        })
        wf = created["workflow"]
        wf_id = wf["workflow_id"]
        self.assertEqual(wf["status"], "waiting_approval")
        self.assertIsNotNone(wf["pending_approval"])

        approved_res = execute_multi_agent_action("approve", {
            "workflowId": wf_id,
            "approved": True,
            "comment": "Looks great, proceed to business report",
            "overrides": {"approvedByLead": True},
            "autoResume": True,
        })
        self.assertEqual(approved_res["workflow"]["status"], "completed")
        self.assertTrue(approved_res["workflow"]["manual_overrides"]["approvedByLead"])

        # Pause & cancel lifecycle
        c2 = execute_multi_agent_action("create", {"goal": "Draft workflow", "autoRun": False})
        wf2_id = c2["workflow"]["workflow_id"]
        paused = execute_multi_agent_action("pause", {"workflowId": wf2_id})
        self.assertEqual(paused["workflow"]["status"], "paused")
        cancelled = execute_multi_agent_action("cancel", {"workflowId": wf2_id})
        self.assertEqual(cancelled["workflow"]["status"], "cancelled")

        mem = execute_multi_agent_action("memory", {"workflowId": wf_id})
        self.assertGreaterEqual(len(mem["long_term_memory"]), 1)
        obs = execute_multi_agent_action("observability", {})
        self.assertGreaterEqual(obs["totals"]["workflows"], 1)


if __name__ == "__main__":
    unittest.main()
