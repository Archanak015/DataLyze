import React from "react";
import {
  CHART_TYPES,
  DATA_TYPES,
  formatColumnTitle,
  getChartColumnRestrictions,
} from "./VisualizationEngine";

/**
 * Dynamic Column Selector Bar
 * Dynamically switches between X/Y selectors (Scatter, Bar, Line) and Category/Value selectors (Pie),
 * disables/restricts invalid columns, disables manual Y for Histogram, and resets to valid options.
 */
export default function DynamicChartAxisControls({
  chartType = "scatter",
  schema = {},
  xColumn = "",
  yColumn = "",
  categoryColumn = "",
  valueColumn = "",
  aggregation = "average",
  pieMetric = "count",
  onXChange = () => {},
  onYChange = () => {},
  onCategoryChange = () => {},
  onValueChange = () => {},
  onAggregationChange = () => {},
  onPieMetricChange = () => {},
  onResetToAi = () => {},
  hasCustomOverrides = false,
}) {
  const normType = (chartType || "scatter").toLowerCase();
  const restrictions = getChartColumnRestrictions(normType, schema);

  const {
    allColumns = [],
    columnTypes = {},
  } = schema;

  const getTypeBadge = (col) => {
    const t = columnTypes[col] || DATA_TYPES.CATEGORICAL;
    if (t === DATA_TYPES.NUMERIC) return "123";
    if (t === DATA_TYPES.DATE) return "Date";
    if (t === DATA_TYPES.BOOLEAN) return "T/F";
    return "ABC";
  };

  /* ========================================================
     1. PIE CHART CONTROLS (Category & Value)
     ======================================================== */
  if (normType === CHART_TYPES.PIE) {
    const validCategories = restrictions.validCategoryColumns || [];
    const validValues = restrictions.validValueColumns || [];

    return (
      <div
        className="dynamic-axis-controls pie-controls"
        style={{
          marginTop: "12px",
          padding: "10px 14px",
          background: "#f8fafc",
          border: "1px solid #e2e8f0",
          borderRadius: "8px",
          display: "flex",
          alignItems: "center",
          gap: "14px",
          flexWrap: "wrap",
        }}
      >
        {/* Category Selector */}
        <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
          <span style={{ fontSize: "11.5px", fontWeight: "700", color: "#475569", textTransform: "uppercase" }}>
            Category:
          </span>
          <select
            value={categoryColumn}
            onChange={(e) => onCategoryChange(e.target.value)}
            style={{
              fontSize: "12px",
              fontWeight: "600",
              color: "#1e293b",
              background: "#ffffff",
              border: "1px solid #cbd5e1",
              borderRadius: "6px",
              padding: "4px 8px",
              cursor: "pointer",
            }}
          >
            {allColumns.map((col) => {
              const isValid = validCategories.includes(col);
              const badge = getTypeBadge(col);
              return (
                <option key={col} value={col} disabled={!isValid}>
                  {isValid ? "✓" : "✗"} {formatColumnTitle(col)} [{badge}]
                </option>
              );
            })}
          </select>
        </div>

        {/* Value Selector */}
        <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
          <span style={{ fontSize: "11.5px", fontWeight: "700", color: "#475569", textTransform: "uppercase" }}>
            Value:
          </span>
          <select
            value={valueColumn}
            disabled={pieMetric === "count"}
            onChange={(e) => onValueChange(e.target.value)}
            style={{
              fontSize: "12px",
              fontWeight: "600",
              color: pieMetric === "count" ? "#94a3b8" : "#1e293b",
              background: pieMetric === "count" ? "#f1f5f9" : "#ffffff",
              border: "1px solid #cbd5e1",
              borderRadius: "6px",
              padding: "4px 8px",
              cursor: pieMetric === "count" ? "not-allowed" : "pointer",
            }}
          >
            {allColumns.map((col) => {
              const isValid = validValues.includes(col);
              const badge = getTypeBadge(col);
              return (
                <option key={col} value={col} disabled={!isValid}>
                  {isValid ? "✓" : "✗"} {formatColumnTitle(col)} [{badge}]
                </option>
              );
            })}
          </select>
        </div>

        {/* Pie Metric Calculation: Count vs Sum */}
        <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
          <span style={{ fontSize: "11.5px", fontWeight: "700", color: "#475569", textTransform: "uppercase" }}>
            Metric Mode:
          </span>
          <select
            value={pieMetric}
            onChange={(e) => onPieMetricChange(e.target.value)}
            style={{
              fontSize: "12px",
              fontWeight: "600",
              color: "#1e293b",
              background: "#ffffff",
              border: "1px solid #cbd5e1",
              borderRadius: "6px",
              padding: "4px 8px",
              cursor: "pointer",
            }}
          >
            <option value="count">Count (Frequency)</option>
            <option value="sum" disabled={validValues.length === 0}>
              Sum of Value Column
            </option>
          </select>
        </div>

        {hasCustomOverrides && (
          <button
            type="button"
            onClick={onResetToAi}
            style={{
              fontSize: "11px",
              fontWeight: "600",
              color: "#64748b",
              background: "transparent",
              border: "none",
              cursor: "pointer",
              textDecoration: "underline",
            }}
          >
            Reset to AI Selection
          </button>
        )}
      </div>
    );
  }

  /* ========================================================
     2. HISTOGRAM CONTROLS (X-Axis Numeric, Fixed Frequency Y)
     ======================================================== */
  if (normType === CHART_TYPES.HISTOGRAM) {
    const validX = restrictions.validXColumns || [];

    return (
      <div
        className="dynamic-axis-controls histogram-controls"
        style={{
          marginTop: "12px",
          padding: "10px 14px",
          background: "#f8fafc",
          border: "1px solid #e2e8f0",
          borderRadius: "8px",
          display: "flex",
          alignItems: "center",
          gap: "14px",
          flexWrap: "wrap",
        }}
      >
        {/* X-Axis Selector */}
        <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
          <span style={{ fontSize: "11.5px", fontWeight: "700", color: "#475569", textTransform: "uppercase" }}>
            X-Axis (Numeric):
          </span>
          <select
            value={xColumn}
            onChange={(e) => onXChange(e.target.value)}
            style={{
              fontSize: "12px",
              fontWeight: "600",
              color: "#1e293b",
              background: "#ffffff",
              border: "1px solid #cbd5e1",
              borderRadius: "6px",
              padding: "4px 8px",
              cursor: "pointer",
            }}
          >
            {allColumns.map((col) => {
              const isValid = validX.includes(col);
              const badge = getTypeBadge(col);
              return (
                <option key={col} value={col} disabled={!isValid}>
                  {isValid ? "✓" : "✗"} {formatColumnTitle(col)} [{badge}]
                </option>
              );
            })}
          </select>
        </div>

        {/* Locked Y-Axis Badge */}
        <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
          <span style={{ fontSize: "11.5px", fontWeight: "700", color: "#475569", textTransform: "uppercase" }}>
            Y-Axis:
          </span>
          <span
            style={{
              fontSize: "12px",
              fontWeight: "700",
              color: "#64748b",
              background: "#e2e8f0",
              padding: "4px 10px",
              borderRadius: "6px",
              border: "1px solid #cbd5e1",
            }}
          >
            Frequency (Auto-generated)
          </span>
        </div>

        {hasCustomOverrides && (
          <button
            type="button"
            onClick={onResetToAi}
            style={{
              fontSize: "11px",
              fontWeight: "600",
              color: "#64748b",
              background: "transparent",
              border: "none",
              cursor: "pointer",
              textDecoration: "underline",
            }}
          >
            Reset to AI Selection
          </button>
        )}
      </div>
    );
  }

  /* ========================================================
     3. SCATTER, BAR, LINE CONTROLS (X-Axis, Y-Axis, Aggregation)
     ======================================================== */
  const validX = restrictions.validXColumns || [];
  const validY = restrictions.validYColumns || [];

  return (
    <div
      className="dynamic-axis-controls standard-controls"
      style={{
        marginTop: "12px",
        padding: "10px 14px",
        background: "#f8fafc",
        border: "1px solid #e2e8f0",
        borderRadius: "8px",
        display: "flex",
        alignItems: "center",
        gap: "14px",
        flexWrap: "wrap",
      }}
    >
      {/* X Column Selector */}
      <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
        <span style={{ fontSize: "11.5px", fontWeight: "700", color: "#475569", textTransform: "uppercase" }}>
          X-Axis:
        </span>
        <select
          value={xColumn}
          onChange={(e) => onXChange(e.target.value)}
          style={{
            fontSize: "12px",
            fontWeight: "600",
            color: "#1e293b",
            background: "#ffffff",
            border: "1px solid #cbd5e1",
            borderRadius: "6px",
            padding: "4px 8px",
            cursor: "pointer",
          }}
        >
          {allColumns.map((col) => {
            const isValid = validX.includes(col);
            const badge = getTypeBadge(col);
            return (
              <option key={col} value={col} disabled={!isValid}>
                {isValid ? "✓" : "✗"} {formatColumnTitle(col)} [{badge}]
              </option>
            );
          })}
        </select>
      </div>

      {/* Y Column Selector */}
      <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
        <span style={{ fontSize: "11.5px", fontWeight: "700", color: "#475569", textTransform: "uppercase" }}>
          Y-Axis:
        </span>
        <select
          value={yColumn}
          onChange={(e) => onYChange(e.target.value)}
          style={{
            fontSize: "12px",
            fontWeight: "600",
            color: "#1e293b",
            background: "#ffffff",
            border: "1px solid #cbd5e1",
            borderRadius: "6px",
            padding: "4px 8px",
            cursor: "pointer",
          }}
        >
          {allColumns.map((col) => {
            const isValid = validY.includes(col);
            const badge = getTypeBadge(col);
            return (
              <option key={col} value={col} disabled={!isValid}>
                {isValid ? "✓" : "✗"} {formatColumnTitle(col)} [{badge}]
              </option>
            );
          })}
        </select>
      </div>

      {/* Aggregation Selector for Bar Chart */}
      {normType === CHART_TYPES.BAR && (
        <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
          <span style={{ fontSize: "11.5px", fontWeight: "700", color: "#475569", textTransform: "uppercase" }}>
            Aggregation:
          </span>
          <select
            value={aggregation}
            onChange={(e) => onAggregationChange(e.target.value)}
            style={{
              fontSize: "12px",
              fontWeight: "600",
              color: "#1e293b",
              background: "#ffffff",
              border: "1px solid #cbd5e1",
              borderRadius: "6px",
              padding: "4px 8px",
              cursor: "pointer",
            }}
          >
            <option value="average">Average</option>
            <option value="sum">Total (Sum)</option>
            <option value="count">Count of Records</option>
            <option value="min">Minimum</option>
            <option value="max">Maximum</option>
          </select>
        </div>
      )}

      {hasCustomOverrides && (
        <button
          type="button"
          onClick={onResetToAi}
          style={{
            fontSize: "11px",
            fontWeight: "600",
            color: "#64748b",
            background: "transparent",
            border: "none",
            cursor: "pointer",
            textDecoration: "underline",
          }}
        >
          Reset to AI Selection
        </button>
      )}
    </div>
  );
}
