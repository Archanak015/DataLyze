import test from "node:test";
import assert from "node:assert/strict";
import {
  auditAiSafety,
  checkHallucination,
  compareExperiments,
  deleteExperiment,
  evaluateRagPipeline,
  explainModelXai,
  listExperiments,
  logExperiment,
  processMultilingualQuery,
  runAiBenchmarks,
  runEfficientInference,
} from "../src/components/research/researchApi.js";

test("researchApi exposes all Phase 8 Research Studio endpoints", () => {
  const fns = [
    explainModelXai,
    checkHallucination,
    evaluateRagPipeline,
    auditAiSafety,
    processMultilingualQuery,
    runAiBenchmarks,
    runEfficientInference,
    listExperiments,
    logExperiment,
    compareExperiments,
    deleteExperiment,
  ];
  for (const fn of fns) {
    assert.equal(typeof fn, "function");
  }
});
