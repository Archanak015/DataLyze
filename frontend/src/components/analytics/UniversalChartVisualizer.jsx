import React, { useState, useEffect, useRef, useMemo, memo } from "react";
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  BarChart,
  Bar,
  LineChart,
  Line,
  PieChart,
  Pie,
  Cell,
  Label,
} from "recharts";
import { AlertTriangle, BarChart3, RefreshCw, Loader2 } from "lucide-react";
import {
  CHART_TYPES,
  DATA_TYPES,
  formatColumnTitle,
  getDescriptiveAxisLabels,
} from "./VisualizationEngine";
import ChartErrorBoundary from "./ChartErrorBoundary";

const DEFAULT_CHART_COLORS = [
  "#4f46e5",
  "#06b6d4",
  "#10b981",
  "#f59e0b",
  "#ef4444",
  "#8b5cf6",
  "#ec4899",
  "#14b8a6",
];

/**
 * Universal Centralized Visualizer Component
 * Robustly renders Scatter, Bar, Line, Histogram, and Pie with automatic schema handling,
 * responsive scaling, fullscreen adaptability, interactive zoom/pan, dynamic labels, error boundaries,
 * debounced rendering, and large dataset sampling.
 */
function UniversalChartVisualizerContent({
  chartType = "scatter",
  data = [],
  schema = {},
  xColumn = "",
  yColumn = "",
  categoryColumn = "",
  valueColumn = "",
  aggregation = "average",
  pieMetric = "count",
  isCompatible = true,
  compatibilityError = null,
  inFullscreen = false,
  zoom = 1,
  panOffset = 0,
  hiddenSeries = [],
  onToggleSeries = () => {},
  onShowAllSeries = () => {},
  onColumnChange = () => {},
  onPieMetricChange = () => {},
  onPieDimensionChange = () => {},
  datasetName = "Dataset",
  renderCustomHistogram = null,
  tooltipComponent: TooltipComponent = null,
  legendComponent: LegendComponent = null,
}) {
  const normType = (chartType || "scatter").toLowerCase();
  const chartHeight = inFullscreen ? 680 : 500;

  // 1. Incompatibility or Error State Fallback
  if (!isCompatible || compatibilityError) {
    return (
      <div
        className="incompatible-chart-state"
        style={{
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          height: `${chartHeight}px`,
          padding: "32px",
          textAlign: "center",
          background: "#fffbeb",
          borderRadius: "12px",
          border: "1.5px dashed #f59e0b",
          color: "#92400e",
        }}
      >
        <AlertTriangle size={48} style={{ color: "#d97706", marginBottom: "16px" }} />
        <h4 style={{ fontSize: "16px", fontWeight: "700", marginBottom: "8px", color: "#b45309" }}>
          Incompatible Column Combination
        </h4>
        <p style={{ fontSize: "13.5px", maxWidth: "480px", lineHeight: "1.6", color: "#78350f", margin: 0 }}>
          {compatibilityError || "No compatible columns are available for this visualization."}
        </p>
      </div>
    );
  }

  // 2. Empty Data State Fallback
  if (!Array.isArray(data) || data.length === 0) {
    return (
      <div
        className="empty-chart"
        style={{
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          height: `${chartHeight}px`,
          color: "#64748b",
        }}
      >
        <BarChart3 size={48} style={{ color: "#94a3b8", marginBottom: "12px" }} />
        <p style={{ fontSize: "14px", fontWeight: "500", margin: 0 }}>
          No visualization data available for the active filters.
        </p>
      </div>
    );
  }

  // Axis labels computation (safely wrapped)
  const labels = useMemo(() => {
    try {
      return getDescriptiveAxisLabels({
        chartType: normType,
        xColumn,
        yColumn,
        categoryColumn: categoryColumn || xColumn,
        valueColumn: valueColumn || yColumn,
        aggregation,
      });
    } catch {
      return {
        x: formatColumnTitle(xColumn) || "X-Axis",
        y: formatColumnTitle(yColumn) || "Y-Axis",
      };
    }
  }, [normType, xColumn, yColumn, categoryColumn, valueColumn, aggregation]);

  // Helper for zoom window slicing
  const sliceForZoom = (items) => {
    if (!items || !items.length) return [];
    if (zoom <= 1) return items;
    const windowSize = Math.max(4, Math.floor(items.length / zoom));
    const maxOffset = Math.max(0, items.length - windowSize);
    const effectivePan = Math.min(Math.max(0, panOffset), maxOffset);
    return items.slice(effectivePan, effectivePan + windowSize);
  };

  try {
    /* ========================================================
       A. SCATTER CHART (Numeric vs Numeric)
       ======================================================== */
    if (normType === CHART_TYPES.SCATTER) {
      // For large datasets, sample efficiently to prevent SVG DOM exhaustion
      const MAX_SCATTER_POINTS = 1000;
      let eligibleRows = [];
      const len = data.length;
      const step = len > MAX_SCATTER_POINTS ? Math.ceil(len / MAX_SCATTER_POINTS) : 1;

      for (let i = 0; i < len; i += step) {
        const row = data[i];
        if (!row) continue;
        const xVal = Number(row[xColumn]);
        const yVal = Number(row[yColumn]);
        if (Number.isFinite(xVal) && Number.isFinite(yVal)) {
          eligibleRows.push({
            ...row,
            xValue: xVal,
            yValue: yVal,
            name: String(row[xColumn] || `Row ${i + 1}`),
          });
        }
      }

      if (eligibleRows.length === 0) {
        return (
          <div className="incompatible-chart-state" style={{ height: `${chartHeight}px`, display: "flex", alignItems: "center", justifyContent: "center" }}>
            <p>No valid numeric records found for {xColumn} vs {yColumn}.</p>
          </div>
        );
      }

      const scatterData = sliceForZoom(eligibleRows);

      return (
        <ChartErrorBoundary chartType="scatter" height={chartHeight} xColumn={xColumn} yColumn={yColumn}>
          <ResponsiveContainer width="100%" height={chartHeight}>
            <ScatterChart margin={{ top: 20, right: 35, left: 35, bottom: 65 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis
                type="number"
                dataKey="xValue"
                name={xColumn}
                domain={["auto", "auto"]}
                tick={{ fontSize: 12, fill: "#64748b" }}
              >
                <Label
                  value={labels.x}
                  position="insideBottom"
                  offset={-15}
                  style={{ textAnchor: "middle", fill: "#334155", fontSize: 13, fontWeight: "bold" }}
                />
              </XAxis>
              <YAxis
                type="number"
                dataKey="yValue"
                name={yColumn}
                domain={["auto", "auto"]}
                tick={{ fontSize: 12, fill: "#64748b" }}
              >
                <Label
                  value={labels.y}
                  angle={-90}
                  position="insideLeft"
                  offset={-15}
                  style={{ textAnchor: "middle", fill: "#334155", fontSize: 13, fontWeight: "bold" }}
                />
              </YAxis>
              {TooltipComponent ? (
                <Tooltip cursor={{ strokeDasharray: "3 3" }} content={<TooltipComponent xLabel={labels.x} yLabel={labels.y} />} />
              ) : (
                <Tooltip cursor={{ strokeDasharray: "3 3" }} />
              )}
              <Scatter
                name={`${labels.x} vs ${labels.y}`}
                data={scatterData}
                fill="#4f46e5"
                isAnimationActive={data.length <= 500}
                animationDuration={500}
                animationEasing="ease-out"
              />
            </ScatterChart>
          </ResponsiveContainer>
        </ChartErrorBoundary>
      );
    }

    /* ========================================================
       B. BAR CHART (Categorical/Numeric X vs Numeric Aggregated Y)
       ======================================================== */
    if (normType === CHART_TYPES.BAR) {
      const activeX = xColumn || schema.categoricalColumns?.[0] || schema.allColumns?.[0] || "Category";
      const activeY = yColumn || schema.numericColumns?.[0] || "Value";

      const grp = {};
      data.forEach((row) => {
        if (!row) return;
        const cat = String(row[activeX] ?? "Unknown").trim() || "Unknown";
        const val = Number(row[activeY]);
        if (Number.isFinite(val)) {
          if (!grp[cat]) grp[cat] = { sum: 0, count: 0, min: val, max: val };
          grp[cat].sum += val;
          grp[cat].count += 1;
          grp[cat].min = Math.min(grp[cat].min, val);
          grp[cat].max = Math.max(grp[cat].max, val);
        }
      });

      const entries = Object.entries(grp)
        .map(([name, stat]) => {
          let aggVal;
          if (aggregation === "sum") aggVal = Number(stat.sum.toFixed(2));
          else if (aggregation === "count") aggVal = stat.count;
          else if (aggregation === "min") aggVal = Number(stat.min.toFixed(2));
          else if (aggregation === "max") aggVal = Number(stat.max.toFixed(2));
          else aggVal = Number((stat.sum / stat.count).toFixed(2)); // default average

          return {
            name,
            value: Number.isFinite(aggVal) ? aggVal : 0,
            count: stat.count,
            [activeX]: name,
            [activeY]: Number.isFinite(aggVal) ? aggVal : 0,
          };
        })
        .slice(0, 30);

      const rawBarData = entries.length > 0 ? entries : data.slice(0, 25).map((row, idx) => ({
        ...row,
        name: String(row[activeX] || `Row ${idx + 1}`),
        value: Number(row[activeY]) || 0,
        [activeY]: Number(row[activeY]) || 0,
      }));

      const barData = sliceForZoom(rawBarData);

      return (
        <ChartErrorBoundary chartType="bar" height={chartHeight} xColumn={activeX} yColumn={activeY}>
          <ResponsiveContainer width="100%" height={chartHeight}>
            <BarChart data={barData} margin={{ top: 20, right: 35, left: 35, bottom: 65 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis
                type="category"
                dataKey="name"
                angle={-15}
                textAnchor="end"
                interval={0}
                height={50}
                tick={{ fontSize: 12, fill: "#64748b" }}
              >
                <Label
                  value={labels.x}
                  position="insideBottom"
                  offset={-15}
                  style={{ textAnchor: "middle", fill: "#334155", fontSize: 13, fontWeight: "bold" }}
                />
              </XAxis>
              <YAxis
                type="number"
                domain={["auto", "auto"]}
                tick={{ fontSize: 12, fill: "#64748b" }}
              >
                <Label
                  value={labels.y}
                  angle={-90}
                  position="insideLeft"
                  offset={-15}
                  style={{ textAnchor: "middle", fill: "#334155", fontSize: 13, fontWeight: "bold" }}
                />
              </YAxis>
              {TooltipComponent ? (
                <Tooltip content={<TooltipComponent yLabel={labels.y} />} />
              ) : (
                <Tooltip />
              )}
              <Bar
                dataKey={activeY}
                fill="#4f46e5"
                radius={[6, 6, 0, 0]}
                isAnimationActive={barData.length <= 100}
                animationDuration={500}
                animationEasing="ease-out"
              />
            </BarChart>
          </ResponsiveContainer>
        </ChartErrorBoundary>
      );
    }

    /* ========================================================
       C. LINE CHART (Numeric/Date/Category X vs Numeric Y)
       ======================================================== */
    if (normType === CHART_TYPES.LINE) {
      const activeX = xColumn || schema.dateColumns?.[0] || schema.numericColumns?.[0] || schema.allColumns?.[0] || "X";
      const activeY = yColumn || schema.numericColumns?.[0] || "Y";
      const isXNumeric = schema.columnTypes?.[activeX] === DATA_TYPES.NUMERIC;

      // Slice to max 120 points for smooth line rendering
      const maxLinePoints = 120;
      const step = data.length > maxLinePoints ? Math.ceil(data.length / maxLinePoints) : 1;
      const rawLineData = [];

      for (let i = 0; i < data.length; i += step) {
        const r = data[i];
        if (!r || r[activeX] === undefined) continue;
        const yVal = Number(r[activeY]);
        if (Number.isFinite(yVal)) {
          rawLineData.push({
            ...r,
            formattedX: String(r[activeX] ?? `Row ${i + 1}`),
            numX: isXNumeric ? Number(r[activeX]) : i,
            [activeY]: yVal,
          });
        }
      }

      const lineData = sliceForZoom(rawLineData);

      return (
        <ChartErrorBoundary chartType="line" height={chartHeight} xColumn={activeX} yColumn={activeY}>
          <ResponsiveContainer width="100%" height={chartHeight}>
            <LineChart data={lineData} margin={{ top: 20, right: 35, left: 35, bottom: 65 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis
                type="category"
                dataKey="formattedX"
                angle={-15}
                textAnchor="end"
                height={50}
                tick={{ fontSize: 12, fill: "#64748b" }}
              >
                <Label
                  value={labels.x}
                  position="insideBottom"
                  offset={-15}
                  style={{ textAnchor: "middle", fill: "#334155", fontSize: 13, fontWeight: "bold" }}
                />
              </XAxis>
              <YAxis
                type="number"
                domain={["auto", "auto"]}
                tick={{ fontSize: 12, fill: "#64748b" }}
              >
                <Label
                  value={labels.y}
                  angle={-90}
                  position="insideLeft"
                  offset={-15}
                  style={{ textAnchor: "middle", fill: "#334155", fontSize: 13, fontWeight: "bold" }}
                />
              </YAxis>
              {TooltipComponent ? (
                <Tooltip content={<TooltipComponent yLabel={labels.y} />} />
              ) : (
                <Tooltip />
              )}
              <Line
                type="monotone"
                dataKey={activeY}
                stroke="#4f46e5"
                strokeWidth={3}
                dot={lineData.length <= 60 ? { r: 4 } : false}
                activeDot={{ r: 6 }}
                isAnimationActive={lineData.length <= 100}
                animationDuration={500}
                animationEasing="ease-out"
              />
            </LineChart>
          </ResponsiveContainer>
        </ChartErrorBoundary>
      );
    }

    /* ========================================================
       D. HISTOGRAM (Numeric X vs Frequency Y)
       ======================================================== */
    if (normType === CHART_TYPES.HISTOGRAM) {
      if (typeof renderCustomHistogram === "function") {
        return (
          <ChartErrorBoundary chartType="histogram" height={chartHeight} xColumn={xColumn}>
            {renderCustomHistogram({
              data,
              xColumn,
              numericColumns: schema.numericColumns || [],
              onColumnChange,
              datasetName,
            })}
          </ChartErrorBoundary>
        );
      }

      // Built-in Histogram fallback
      const activeCol = xColumn || schema.numericColumns?.[0] || yColumn;
      const values = data
        .map((r) => Number(r[activeCol]))
        .filter((v) => Number.isFinite(v));

      if (values.length === 0) {
        return (
          <div className="incompatible-chart-state" style={{ height: `${chartHeight}px`, display: "flex", alignItems: "center", justifyContent: "center" }}>
            <p>No valid numeric data to compute frequency histogram for {activeCol}.</p>
          </div>
        );
      }

      const min = Math.min(...values);
      const max = Math.max(...values);
      const binCount = Math.min(8, Math.max(4, Math.ceil(Math.sqrt(values.length))));
      const binWidth = max === min ? 1 : (max - min) / binCount;

      const bins = Array.from({ length: binCount }, (_, i) => {
        const start = min + i * binWidth;
        const end = i === binCount - 1 ? max : start + binWidth;
        return {
          range: `${start.toFixed(1)} - ${end.toFixed(1)}`,
          count: 0,
        };
      });

      values.forEach((v) => {
        let idx = Math.floor((v - min) / binWidth);
        if (idx >= binCount) idx = binCount - 1;
        if (idx < 0) idx = 0;
        bins[idx].count++;
      });

      return (
        <ChartErrorBoundary chartType="histogram" height={chartHeight} xColumn={activeCol}>
          <ResponsiveContainer width="100%" height={chartHeight}>
            <BarChart data={bins} margin={{ top: 20, right: 35, left: 35, bottom: 65 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis dataKey="range" angle={-15} textAnchor="end" height={50} tick={{ fontSize: 12, fill: "#64748b" }}>
                <Label
                  value={labels.x}
                  position="insideBottom"
                  offset={-15}
                  style={{ textAnchor: "middle", fill: "#334155", fontSize: 13, fontWeight: "bold" }}
                />
              </XAxis>
              <YAxis tick={{ fontSize: 12, fill: "#64748b" }}>
                <Label
                  value="Frequency"
                  angle={-90}
                  position="insideLeft"
                  offset={-15}
                  style={{ textAnchor: "middle", fill: "#334155", fontSize: 13, fontWeight: "bold" }}
                />
              </YAxis>
              <Tooltip />
              <Bar dataKey="count" fill="#4f46e5" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </ChartErrorBoundary>
      );
    }

    /* ========================================================
       E. PIE CHART (Category vs Value Metadata + Slices)
       ======================================================== */
    if (normType === CHART_TYPES.PIE) {
      const activeCategory = categoryColumn || xColumn || schema.categoricalColumns?.[0] || schema.allColumns?.[0] || "Category";
      const activeValue = valueColumn || yColumn || schema.numericColumns?.[0] || "Value";

      const counts = {};
      data.forEach((row) => {
        if (!row) return;
        const rawCat = row[activeCategory];
        if (rawCat === undefined || rawCat === null) return;
        const key = String(rawCat).trim() || "Unknown";
        const val = Number(row[activeValue]);

        if (pieMetric === "sum" && Number.isFinite(val)) {
          counts[key] = (counts[key] || 0) + val;
        } else {
          counts[key] = (counts[key] || 0) + 1;
        }
      });

      const sorted = Object.entries(counts)
        .map(([name, value]) => ({
          name,
          value: Math.round(value * 100) / 100,
        }))
        .sort((a, b) => b.value - a.value);

      let finalSlices = sorted;
      if (sorted.length > 7) {
        const top6 = sorted.slice(0, 6);
        const otherVal = sorted.slice(6).reduce((acc, c) => acc + c.value, 0);
        top6.push({
          name: "Other",
          value: Math.round(otherVal * 100) / 100,
        });
        finalSlices = top6;
      }

      const total = finalSlices.reduce((acc, d) => acc + d.value, 0);
      const filteredSlices = finalSlices.filter((d) => !hiddenSeries.includes(d.name));
      const pieHeight = inFullscreen ? 620 : 460;

      const legendPayload = finalSlices.map((d, index) => ({
        value: d.name,
        color: DEFAULT_CHART_COLORS[index % DEFAULT_CHART_COLORS.length],
      }));

      return (
        <ChartErrorBoundary chartType="pie" height={pieHeight} categoryColumn={activeCategory} valueColumn={activeValue}>
          <div>
            {/* Pie Chart Metadata Banner (Category & Value) */}
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                background: "#f8fafc",
                border: "1px solid #e2e8f0",
                borderRadius: "10px",
                padding: "10px 16px",
                marginBottom: "14px",
                fontSize: "13px",
                color: "#334155",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "16px", flexWrap: "wrap" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                  <span style={{ color: "#64748b", fontWeight: "600" }}>Category:</span>
                  <span
                    style={{
                      fontWeight: "700",
                      color: "#4f46e5",
                      background: "#eef2ff",
                      padding: "3px 8px",
                      borderRadius: "6px",
                      border: "1px solid #c7d2fe",
                    }}
                  >
                    {formatColumnTitle(activeCategory)}
                  </span>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                  <span style={{ color: "#64748b", fontWeight: "600" }}>Value:</span>
                  <span
                    style={{
                      fontWeight: "700",
                      color: "#06b6d4",
                      background: "#ecfeff",
                      padding: "3px 8px",
                      borderRadius: "6px",
                      border: "1px solid #a5f3fc",
                    }}
                  >
                    {pieMetric === "sum" ? `Sum of ${formatColumnTitle(activeValue)}` : "Record Count (Frequency)"}
                  </span>
                </div>
              </div>
              <div style={{ fontSize: "12px", color: "#64748b", fontWeight: "600" }}>
                Total: <strong>{total.toLocaleString()}</strong> {pieMetric === "sum" ? "units" : "records"}
              </div>
            </div>

            <ResponsiveContainer width="100%" height={pieHeight}>
              <PieChart>
                <Pie
                  data={filteredSlices}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={inFullscreen ? 110 : 75}
                  outerRadius={inFullscreen ? 210 : 140}
                  paddingAngle={2}
                  label={({ name, percent }) => (percent >= 0.08 ? `${name} (${(percent * 100).toFixed(0)}%)` : null)}
                  labelLine={false}
                  isAnimationActive={filteredSlices.length <= 15}
                  animationDuration={500}
                  animationEasing="ease-out"
                >
                  {filteredSlices.map((d, index) => {
                    const origIdx = finalSlices.findIndex((o) => o.name === d.name);
                    const color = DEFAULT_CHART_COLORS[(origIdx >= 0 ? origIdx : index) % DEFAULT_CHART_COLORS.length];
                    return <Cell key={`cell-${index}`} fill={color} />;
                  })}
                </Pie>
                <Tooltip
                  formatter={(val, name, item) => [
                    `${Number(val).toLocaleString()} (${((item.payload.value / Math.max(total, 1)) * 100).toFixed(1)}%)`,
                    item.payload.name,
                  ]}
                />
              </PieChart>
            </ResponsiveContainer>

            {LegendComponent ? (
              <LegendComponent
                payload={legendPayload}
                hiddenSeries={hiddenSeries}
                onToggleSeries={onToggleSeries}
                onShowAll={onShowAllSeries}
              />
            ) : null}
          </div>
        </ChartErrorBoundary>
      );
    }

    return null;
  } catch (err) {
    console.error(`[UniversalChartVisualizer] Rendering error for ${normType}:`, err);
    return (
      <div
        className="chart-render-error"
        style={{
          height: `${chartHeight}px`,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          background: "#fffbeb",
          border: "1.5px dashed #f59e0b",
          borderRadius: "12px",
          color: "#92400e",
          padding: "24px",
        }}
      >
        <AlertTriangle size={36} color="#d97706" style={{ marginBottom: "12px" }} />
        <p style={{ fontWeight: "700", fontSize: "14px", margin: "0 0 6px", color: "#b45309" }}>
          This visualization could not be rendered.
        </p>
        <p style={{ fontSize: "12.5px", color: "#78350f", margin: 0 }}>
          Please choose different columns or chart settings.
        </p>
      </div>
    );
  }
}

/**
 * Memoized, Debounced Wrapper with Smooth Loading States
 * Cancels outdated render queues during rapid user clicking or chart switching.
 */
function UniversalChartVisualizer(props) {
  const [debouncedProps, setDebouncedProps] = useState(props);
  const [isDebouncing, setIsDebouncing] = useState(false);
  const [isSlowRender, setIsSlowRender] = useState(false);
  const timerRef = useRef(null);
  const slowTimerRef = useRef(null);

  // Debounce rapidly changing props (50ms) to ensure smooth 60fps responsiveness
  useEffect(() => {
    setIsDebouncing(true);
    setIsSlowRender(false);

    if (timerRef.current) clearTimeout(timerRef.current);
    if (slowTimerRef.current) clearTimeout(slowTimerRef.current);

    // If render takes > 2s, show progress indicator
    slowTimerRef.current = setTimeout(() => {
      setIsSlowRender(true);
    }, 2000);

    timerRef.current = setTimeout(() => {
      setDebouncedProps(props);
      setIsDebouncing(false);
      if (slowTimerRef.current) clearTimeout(slowTimerRef.current);
      setIsSlowRender(false);
    }, 60);

    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
      if (slowTimerRef.current) clearTimeout(slowTimerRef.current);
    };
  }, [
    props.chartType,
    props.xColumn,
    props.yColumn,
    props.categoryColumn,
    props.valueColumn,
    props.aggregation,
    props.pieMetric,
    props.zoom,
    props.panOffset,
    props.inFullscreen,
    props.data?.length,
  ]);

  const height = props.inFullscreen ? 680 : 500;

  return (
    <ChartErrorBoundary
      chartType={props.chartType}
      height={height}
      xColumn={props.xColumn}
      yColumn={props.yColumn}
      data={props.data}
    >
      <div style={{ position: "relative", minHeight: `${height}px`, width: "100%" }}>
        {isSlowRender && (
          <div
            style={{
              position: "absolute",
              top: 0,
              left: 0,
              right: 0,
              bottom: 0,
              background: "rgba(255, 255, 255, 0.85)",
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              zIndex: 10,
              borderRadius: "12px",
            }}
          >
            <Loader2 size={32} className="spinning-loader" style={{ color: "#4f46e5", animation: "spin 1s linear infinite", marginBottom: "8px" }} />
            <span style={{ fontSize: "13px", fontWeight: "600", color: "#334155" }}>
              Processing large dataset visualization...
            </span>
          </div>
        )}
        <UniversalChartVisualizerContent {...debouncedProps} />
      </div>
    </ChartErrorBoundary>
  );
}

export default memo(UniversalChartVisualizer);
