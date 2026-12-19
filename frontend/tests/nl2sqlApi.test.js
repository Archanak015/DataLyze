import test from "node:test";
import assert from "node:assert/strict";
import {
  askNl2Sql,
  clearSqlHistory,
  deleteSavedSqlQuery,
  deleteSqlConnection,
  executeSql,
  explainSql,
  generateSql,
  getNl2SqlObservability,
  inspectSqlSchema,
  listSavedSqlQueries,
  listSqlConnections,
  listSqlHistory,
  optimizeSql,
  saveSqlConnection,
  saveSqlQuery,
  testSqlConnection,
  tokenizeSqlForHighlight,
  validateSql,
  visualizeSql,
} from "../src/components/nl2sql/nl2sqlApi.js";

test("nl2sqlApi exports all Phase 5 client methods", () => {
  const fns = [
    askNl2Sql,
    generateSql,
    validateSql,
    executeSql,
    explainSql,
    optimizeSql,
    visualizeSql,
    inspectSqlSchema,
    listSqlConnections,
    saveSqlConnection,
    testSqlConnection,
    deleteSqlConnection,
    listSqlHistory,
    clearSqlHistory,
    listSavedSqlQueries,
    saveSqlQuery,
    deleteSavedSqlQuery,
    getNl2SqlObservability,
  ];
  for (const fn of fns) {
    assert.equal(typeof fn, "function");
  }
});

test("tokenizeSqlForHighlight tags SQL keywords, functions, numbers, strings, and comments", () => {
  const tokens = tokenizeSqlForHighlight(
    "-- Monthly rollup\nSELECT category, SUM(revenue) FROM sales_orders WHERE city = 'Mumbai' LIMIT 5;"
  );
  assert.ok(tokens.some((t) => t.type === "comment" && t.value.includes("Monthly")));
  assert.ok(tokens.some((t) => t.type === "keyword" && t.value === "SELECT"));
  assert.ok(tokens.some((t) => t.type === "function" && t.value === "SUM"));
  assert.ok(tokens.some((t) => t.type === "string" && t.value === "'Mumbai'"));
  assert.ok(tokens.some((t) => t.type === "number" && t.value === "5"));
});
