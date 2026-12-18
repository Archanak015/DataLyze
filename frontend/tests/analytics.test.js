import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  calculateMean,
  calculateMedian,
  calculateVarianceStd,
  calculatePearsonCorrelation,
} from "../src/components/analytics/CombinedAnalyticsEngine.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const vizEngineCode = fs.readFileSync(
  path.join(__dirname, "..", "src", "components", "analytics", "VisualizationEngine.jsx"),
  "utf8"
);
const vizEngine = await import(
  `data:text/javascript;base64,${Buffer.from(vizEngineCode, "utf8").toString("base64")}`
);

test("CombinedAnalyticsEngine computes mean, median, std, and correlation accurately", () => {
  const values = [10, 20, 30, 40, 50];
  assert.equal(calculateMean(values), 30);
  assert.equal(calculateMedian(values), 30);
  assert.equal(calculateMedian([10, 20, 30, 40]), 25);

  const { variance, std } = calculateVarianceStd(values);
  assert.equal(variance, 250);
  assert.ok(Math.abs(std - Math.sqrt(250)) < 1e-9);

  const r = calculatePearsonCorrelation([1, 2, 3, 4], [2, 4, 6, 8]);
  assert.ok(Math.abs(r - 1) < 1e-9);
});

test("VisualizationEngine detects numeric, date, boolean, and categorical column types", () => {
  const sampleRows = [
    { order_date: "2026-01-01", region: "North", revenue: 1200, active: true },
    { order_date: "2026-01-02", region: "South", revenue: "1500", active: false },
    { order_date: "2026-01-03", region: "East", revenue: 900, active: true },
    { order_date: "2026-01-04", region: "West", revenue: 2100, active: true },
  ];

  const schema = vizEngine.analyzeDatasetSchema(sampleRows);
  assert.ok(schema.numericColumns.includes("revenue"));
  assert.ok(schema.categoricalColumns.includes("region"));
  assert.ok(schema.dateColumns.includes("order_date"));
  assert.ok(schema.booleanColumns.includes("active"));
});

test("VisualizationEngine resolves valid chart selections and descriptive labels", () => {
  const rows = [
    { category: "Hardware", revenue: 4500, profit: 1200 },
    { category: "Software", revenue: 8200, profit: 4100 },
  ];
  const schema = vizEngine.analyzeDatasetSchema(rows);

  const scatterSelection = vizEngine.resolveValidChartSelections({
    chartType: vizEngine.CHART_TYPES.SCATTER,
    currentX: "category",
    currentY: "category",
    schema,
  });
  assert.equal(scatterSelection.isCompatible, true);
  assert.equal(scatterSelection.resolvedX, "revenue");
  assert.equal(scatterSelection.resolvedY, "profit");

  const labels = vizEngine.getDescriptiveAxisLabels({
    chartType: vizEngine.CHART_TYPES.BAR,
    xColumn: "category",
    yColumn: "revenue",
    aggregation: "sum",
  });
  assert.equal(labels.x, "Category");
  assert.equal(labels.y, "Total Revenue");
});
