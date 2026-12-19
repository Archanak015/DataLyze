import test from "node:test";
import assert from "node:assert/strict";
import {
  approveAgentWorkflow,
  buildSequentialDag,
  cancelAgentWorkflow,
  createAgentWorkflow,
  getAgentArtifacts,
  getAgentExecutionTrace,
  getAgentFramework,
  getAgentLogs,
  getAgentMemory,
  getAgentObservability,
  getAgentRegistry,
  getAgentWorkflowStatus,
  listAgentWorkflowHistory,
  pauseAgentWorkflow,
  resumeAgentWorkflow,
  runAgentWorkflow,
  setAgentFramework,
} from "../src/components/agents/agentApi.js";

test("agentApi exposes all Phase 7 endpoints and builds chained DAG dependencies", () => {
  const fns = [
    getAgentRegistry,
    getAgentFramework,
    setAgentFramework,
    createAgentWorkflow,
    runAgentWorkflow,
    pauseAgentWorkflow,
    resumeAgentWorkflow,
    cancelAgentWorkflow,
    approveAgentWorkflow,
    getAgentWorkflowStatus,
    listAgentWorkflowHistory,
    getAgentLogs,
    getAgentExecutionTrace,
    getAgentArtifacts,
    getAgentMemory,
    getAgentObservability,
  ];
  for (const fn of fns) {
    assert.equal(typeof fn, "function");
  }

  const dag = buildSequentialDag([
    { task_id: "s1", agent_id: "data_ingestion", title: "Ingest" },
    { task_id: "s2", agent_id: "data_cleaning", title: "Clean", checkpoint: true },
    { task_id: "s3", agent_id: "executive_report", title: "Report" },
  ]);
  assert.deepEqual(dag[0].depends_on, []);
  assert.deepEqual(dag[1].depends_on, ["s1"]);
  assert.equal(dag[1].checkpoint, true);
  assert.deepEqual(dag[2].depends_on, ["s2"]);
});
