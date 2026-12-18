import React, { useMemo, useState } from "react";
import {
  BarChart,
  Bar,
  LineChart,
  Line,
  ScatterChart,
  Scatter,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Label,
  ReferenceLine
} from "recharts";
import {
  Sparkles,
  BarChart3,
  TrendingUp,
  Activity,
  Layers,
  Database,
  AlertTriangle,
  ArrowRight,
  Sliders,
  CheckCircle2,
  FileSpreadsheet,
  Zap,
  Info
} from "lucide-react";
import ChartErrorBoundary from "./ChartErrorBoundary";
import {
  calculateMean,
  calculateMedian,
  calculateBoxPlotStats,
  recommendComparativeChartType,
  extractCrossDatasetContext,
  computeComparativeCorrelations,
  synthesizeComparativeInsights
} from "./CombinedAnalyticsEngine";

const PALETTE = [
  "#4f46e5",
  "#06b6d4",
  "#10b981",
  "#f59e0b",
  "#8b5cf6",
  "#ec4899",
  "#3b82f6",
  "#14b8a6"
];

/**
 * CombinedComparativeDashboard
 * Dynamic comparative visualization supporting:
 * - Bar, Line, Scatter, Histogram, Pie, Box Plot, and Correlation Heatmap
 * - X-Axis / Y-Axis selection with Aggregations (Count, Sum, Average, Min, Max, Median)
 * - Dataset A vs Dataset B metrics, distributions, correlations, and business directives.
 */
export default function CombinedComparativeDashboard({
  uploadedDatasets,
  combinedStats,
  chartZoom = 1,
  chartPanOffset = 0,
  inFullscreen = false,
  sliceForZoom = (data) => data,
  chartColors = PALETTE
}) {
  // 1. Cross-Dataset Context Extraction
  const {
    datasets,
    mergedRecords,
    allNumericCols,
    allCategoricalCols,
    commonNumericCols,
    correlations,
    comparativeInsights
  } = useMemo(() => {
    if (!uploadedDatasets || !uploadedDatasets.length) {
      return {
        datasets: [],
        mergedRecords: [],
        allNumericCols: [],
        allCategoricalCols: [],
        commonNumericCols: [],
        correlations: { matrix: {}, topPairs: [] },
        comparativeInsights: { summary: "", statisticalDifferences: [], businessRecommendations: [], distributionObservations: [] }
      };
    }

    const ctx = extractCrossDatasetContext(uploadedDatasets);
    const corrs = computeComparativeCorrelations(ctx.mergedRecords, ctx.allNumericColumns);
    const insights = synthesizeComparativeInsights(ctx.datasets, corrs, ctx.commonNumericColumns);

    return {
      datasets: ctx.datasets,
      mergedRecords: ctx.mergedRecords,
      allNumericCols: ctx.allNumericColumns,
      allCategoricalCols: ctx.allCategoricalColumns,
      commonNumericCols: ctx.commonNumericColumns,
      correlations: corrs,
      comparativeInsights: insights
    };
  }, [uploadedDatasets]);

  // 2. Control State: Chart Type, Mode, Axes, and Aggregation
  // Mode: "cross_dataset" (Dataset A vs Dataset B metrics) or "variable_explorer" (Column vs Column across datasets)
  const [analysisMode, setAnalysisMode] = useState("cross_dataset");

  // Comparison metric in "cross_dataset" mode
  const [crossMetric, setCrossMetric] = useState("rows"); // rows, missing, duplicates, anomalies, sizeKb, avg_numeric, distribution

  // In "variable_explorer" mode
  const [selectedX, setSelectedX] = useState("");
  const [selectedY, setSelectedY] = useState("");
  const [aggregation, setAggregation] = useState("average"); // count, sum, average, min, max, median
  const [userChartType, setUserChartType] = useState("auto"); // auto, bar, line, scatter, histogram, pie, boxplot, heatmap

  // Auto-init axes once columns are available
  const activeX = selectedX || (allCategoricalCols[0] || (commonNumericCols[0] || allNumericCols[0] || ""));
  const activeY = selectedY || (commonNumericCols.find(c => c !== activeX) || allNumericCols.find(c => c !== activeX) || allNumericCols[0] || "");

  // AI Recommendation for Chart Type
  const aiRecommendation = useMemo(() => {
    return recommendComparativeChartType(activeX, activeY, {
      numericCols: allNumericCols,
      categoricalCols: allCategoricalCols
    });
  }, [activeX, activeY, allNumericCols, allCategoricalCols]);

  const effectiveChartType = userChartType === "auto" ? aiRecommendation.type : userChartType;

  // 3. Data Transformation Pipelines

  // Pipeline A: Dataset-level Comparison Data
  const datasetComparisonData = useMemo(() => {
    return datasets.map((ds, idx) => {
      let value = 0;
      if (crossMetric === "rows") value = ds.rows;
      else if (crossMetric === "columns") value = ds.columns;
      else if (crossMetric === "missing") value = ds.missing;
      else if (crossMetric === "duplicates") value = ds.duplicates;
      else if (crossMetric === "anomalies") value = ds.anomalies;
      else if (crossMetric === "sizeKb") value = ds.sizeKb;
      else if (crossMetric === "avg_numeric") {
        const primeCol = commonNumericCols[0] || allNumericCols[0];
        value = primeCol && ds.columnStats[primeCol] ? +(ds.columnStats[primeCol].mean.toFixed(2)) : 0;
      }

      return {
        id: ds.id,
        name: ds.name,
        fullName: ds.fullName,
        format: ds.format,
        value,
        rows: ds.rows,
        columns: ds.columns,
        missing: ds.missing,
        duplicates: ds.duplicates,
        anomalies: ds.anomalies,
        sizeKb: ds.sizeKb,
        fill: chartColors[idx % chartColors.length]
      };
    });
  }, [datasets, crossMetric, commonNumericCols, allNumericCols, chartColors]);

  // Pipeline B: Column-level Aggregation Data (Grouped by Dataset or X-Axis)
  const variableExplorerData = useMemo(() => {
    if (!mergedRecords.length || !activeX) return [];

    const isXNumeric = allNumericCols.includes(activeX);
    const isYNumeric = allNumericCols.includes(activeY);

    // If Scatter Plot: Raw points paired with dataset tag
    if (effectiveChartType === "scatter" && isXNumeric && isYNumeric) {
      const sampled = mergedRecords
        .map((r, i) => ({
          x: Number(r[activeX]),
          y: Number(r[activeY]),
          dataset: r.__datasetName,
          datasetIndex: r.__datasetIndex,
          id: i
        }))
        .filter(pt => Number.isFinite(pt.x) && Number.isFinite(pt.y));

      return sampled.slice(0, 1000); // Guard performance
    }

    // If Histogram: Continuous frequency distribution partitioned by dataset
    if (effectiveChartType === "histogram" && (isXNumeric || isYNumeric)) {
      const targetCol = isXNumeric ? activeX : activeY;
      const allVals = mergedRecords.map(r => Number(r[targetCol])).filter(Number.isFinite);
      if (!allVals.length) return [];

      const min = Math.min(...allVals);
      const max = Math.max(...allVals);
      const binCount = 6;
      const step = (max - min) / binCount || 1;

      const bins = [];
      for (let i = 0; i < binCount; i++) {
        const bStart = min + i * step;
        const bEnd = i === binCount - 1 ? max : bStart + step;
        const binObj = {
          range: `${bStart.toFixed(1)} - ${bEnd.toFixed(1)}`,
          total: 0
        };
        datasets.forEach(ds => {
          binObj[ds.name] = 0;
        });
        bins.push(binObj);
      }

      mergedRecords.forEach(r => {
        const val = Number(r[targetCol]);
        if (Number.isFinite(val)) {
          let bIdx = Math.floor((val - min) / step);
          if (bIdx >= binCount) bIdx = binCount - 1;
          bins[bIdx].total++;
          const dsName = r.__datasetName;
          if (bins[bIdx][dsName] !== undefined) {
            bins[bIdx][dsName]++;
          }
        }
      });

      return bins;
    }

    // Grouping by Categorical X-Axis
    const groups = {};
    mergedRecords.forEach(r => {
      const xKey = String(r[activeX] ?? "Unspecified");
      if (!groups[xKey]) {
        groups[xKey] = {
          name: xKey,
          datasets: {}
        };
        datasets.forEach(ds => {
          groups[xKey].datasets[ds.name] = [];
        });
      }
      const dsName = r.__datasetName;
      const yVal = activeY ? Number(r[activeY]) : 1;
      if (groups[xKey].datasets[dsName]) {
        groups[xKey].datasets[dsName].push(Number.isFinite(yVal) ? yVal : 0);
      }
    });

    const aggregateArr = (arr) => {
      if (!arr || !arr.length) return 0;
      if (aggregation === "count") return arr.length;
      if (aggregation === "sum") return arr.reduce((a, b) => a + b, 0);
      if (aggregation === "min") return Math.min(...arr);
      if (aggregation === "max") return Math.max(...arr);
      if (aggregation === "median") return calculateMedian(arr);
      // default average
      return calculateMean(arr);
    };

    return Object.keys(groups).slice(0, 20).map(xKey => {
      const row = { name: xKey };
      let combinedVals = [];
      datasets.forEach(ds => {
        const vals = groups[xKey].datasets[ds.name] || [];
        combinedVals = combinedVals.concat(vals);
        row[ds.name] = +aggregateArr(vals).toFixed(2);
      });
      row["Combined"] = +aggregateArr(combinedVals).toFixed(2);
      return row;
    });
  }, [mergedRecords, activeX, activeY, effectiveChartType, allNumericCols, datasets, aggregation]);

  const chartHeight = inFullscreen ? 620 : 470;

  // 4. Render Active Chart Graphic
  const renderComparativeGraphic = () => {
    // Mode A: Cross-Dataset Overview (Rows, Missing, Duplicates, Anomalies, Average)
    if (analysisMode === "cross_dataset") {
      const metricLabels = {
        rows: "Total Records (Rows)",
        columns: "Feature Count (Columns)",
        missing: "Missing / Null Cells",
        duplicates: "Duplicate Records",
        anomalies: "Statistical Outliers (IQR)",
        sizeKb: "Memory Footprint (KB)",
        avg_numeric: `Mean ${commonNumericCols[0] || allNumericCols[0] || "Value"}`
      };

      const metricLabel = metricLabels[crossMetric] || "Metric Value";
      const sliced = sliceForZoom(datasetComparisonData);

      if (effectiveChartType === "pie") {
        return (
          <ResponsiveContainer width="100%" height={chartHeight}>
            <PieChart>
              <Pie
                data={sliced}
                dataKey="value"
                nameKey="name"
                cx="50%"
                cy="50%"
                innerRadius={inFullscreen ? 110 : 80}
                outerRadius={inFullscreen ? 210 : 160}
                label={({ name, percent }) => `${name}: ${(percent * 100).toFixed(1)}%`}
                isAnimationActive={true}
              >
                {sliced.map((d, i) => (
                  <Cell key={d.id || i} fill={d.fill || chartColors[i % chartColors.length]} />
                ))}
              </Pie>
              <Tooltip
                formatter={(val, name, item) => [
                  `${Number(val).toLocaleString()} (${metricLabel})`,
                  item.payload.fullName
                ]}
              />
            </PieChart>
          </ResponsiveContainer>
        );
      }

      if (effectiveChartType === "line") {
        return (
          <ResponsiveContainer width="100%" height={chartHeight}>
            <LineChart data={sliced} margin={{ top: 20, right: 35, left: 35, bottom: 65 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis dataKey="name" angle={-20} textAnchor="end" height={50} tick={{ fontSize: 12, fill: "#64748b" }}>
                <Label value="Dataset" position="insideBottom" offset={-12} style={{ fontWeight: "bold", fill: "#334155" }} />
              </XAxis>
              <YAxis tick={{ fontSize: 12, fill: "#64748b" }}>
                <Label value={metricLabel} angle={-90} position="insideLeft" offset={-15} style={{ fontWeight: "bold", fill: "#334155" }} />
              </YAxis>
              <Tooltip formatter={(val) => [Number(val).toLocaleString(), metricLabel]} />
              <Line type="monotone" dataKey="value" stroke="#4f46e5" strokeWidth={3} dot={{ r: 6, fill: "#4f46e5" }} />
            </LineChart>
          </ResponsiveContainer>
        );
      }

      return (
        <ResponsiveContainer width="100%" height={chartHeight}>
          <BarChart data={sliced} margin={{ top: 20, right: 35, left: 35, bottom: 65 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
            <XAxis dataKey="name" angle={-20} textAnchor="end" height={50} tick={{ fontSize: 12, fill: "#64748b" }}>
              <Label value="Dataset" position="insideBottom" offset={-12} style={{ fontWeight: "bold", fill: "#334155" }} />
            </XAxis>
            <YAxis tick={{ fontSize: 12, fill: "#64748b" }}>
              <Label value={metricLabel} angle={-90} position="insideLeft" offset={-15} style={{ fontWeight: "bold", fill: "#334155" }} />
            </YAxis>
            <Tooltip
              formatter={(val, name, item) => [Number(val).toLocaleString(), metricLabel]}
              labelFormatter={(lbl) => {
                const item = datasetComparisonData.find(d => d.name === lbl);
                return item ? item.fullName : lbl;
              }}
            />
            <Bar dataKey="value" radius={[6, 6, 0, 0]} isAnimationActive={true}>
              {sliced.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={entry.fill || chartColors[index % chartColors.length]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      );
    }

    // Mode B: Variable Explorer (Columns across Datasets)
    if (effectiveChartType === "scatter") {
      return (
        <ResponsiveContainer width="100%" height={chartHeight}>
          <ScatterChart margin={{ top: 20, right: 35, left: 35, bottom: 65 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
            <XAxis type="number" dataKey="x" name={activeX} tick={{ fontSize: 12, fill: "#64748b" }}>
              <Label value={activeX} position="insideBottom" offset={-12} style={{ fontWeight: "bold", fill: "#334155" }} />
            </XAxis>
            <YAxis type="number" dataKey="y" name={activeY} tick={{ fontSize: 12, fill: "#64748b" }}>
              <Label value={activeY} angle={-90} position="insideLeft" offset={-15} style={{ fontWeight: "bold", fill: "#334155" }} />
            </YAxis>
            <Tooltip
              cursor={{ strokeDasharray: "3 3" }}
              content={({ payload }) => {
                if (!payload || !payload.length) return null;
                const d = payload[0].payload;
                return (
                  <div style={{ background: "white", padding: "10px 14px", borderRadius: "8px", border: "1px solid #cbd5e1", boxShadow: "0 4px 12px rgba(0,0,0,0.1)" }}>
                    <div style={{ fontWeight: "700", color: "#1e293b", fontSize: "12px", marginBottom: "4px" }}>Source: {d.dataset}</div>
                    <div style={{ fontSize: "12px", color: "#475569" }}>{activeX}: <strong>{d.x}</strong></div>
                    <div style={{ fontSize: "12px", color: "#475569" }}>{activeY}: <strong>{d.y}</strong></div>
                  </div>
                );
              }}
            />
            {datasets.map((ds, idx) => {
              const pts = variableExplorerData.filter(pt => pt.dataset === ds.name);
              return (
                <Scatter
                  key={ds.id}
                  name={ds.name}
                  data={pts}
                  fill={chartColors[idx % chartColors.length]}
                  isAnimationActive={true}
                />
              );
            })}
          </ScatterChart>
        </ResponsiveContainer>
      );
    }

    if (effectiveChartType === "histogram") {
      const histData = sliceForZoom(variableExplorerData);
      return (
        <ResponsiveContainer width="100%" height={chartHeight}>
          <BarChart data={histData} margin={{ top: 20, right: 35, left: 35, bottom: 65 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
            <XAxis dataKey="range" angle={-15} textAnchor="end" height={50} tick={{ fontSize: 12, fill: "#64748b" }}>
              <Label value={`${activeX || activeY} Value Range`} position="insideBottom" offset={-12} style={{ fontWeight: "bold", fill: "#334155" }} />
            </XAxis>
            <YAxis tick={{ fontSize: 12, fill: "#64748b" }}>
              <Label value="Frequency (Count)" angle={-90} position="insideLeft" offset={-15} style={{ fontWeight: "bold", fill: "#334155" }} />
            </YAxis>
            <Tooltip />
            {datasets.map((ds, idx) => (
              <Bar
                key={ds.id}
                dataKey={ds.name}
                fill={chartColors[idx % chartColors.length]}
                radius={[4, 4, 0, 0]}
              />
            ))}
          </BarChart>
        </ResponsiveContainer>
      );
    }

    if (effectiveChartType === "line") {
      const lineData = sliceForZoom(variableExplorerData);
      return (
        <ResponsiveContainer width="100%" height={chartHeight}>
          <LineChart data={lineData} margin={{ top: 20, right: 35, left: 35, bottom: 65 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
            <XAxis dataKey="name" angle={-20} textAnchor="end" height={50} tick={{ fontSize: 12, fill: "#64748b" }}>
              <Label value={activeX} position="insideBottom" offset={-12} style={{ fontWeight: "bold", fill: "#334155" }} />
            </XAxis>
            <YAxis tick={{ fontSize: 12, fill: "#64748b" }}>
              <Label value={`${aggregation.toUpperCase()}(${activeY})`} angle={-90} position="insideLeft" offset={-15} style={{ fontWeight: "bold", fill: "#334155" }} />
            </YAxis>
            <Tooltip />
            {datasets.map((ds, idx) => (
              <Line
                key={ds.id}
                type="monotone"
                dataKey={ds.name}
                stroke={chartColors[idx % chartColors.length]}
                strokeWidth={2.5}
                dot={{ r: 4 }}
              />
            ))}
            <Line
              type="monotone"
              dataKey="Combined"
              stroke="#0f172a"
              strokeWidth={3}
              strokeDasharray="4 4"
              dot={{ r: 5 }}
            />
          </LineChart>
        </ResponsiveContainer>
      );
    }

    if (effectiveChartType === "boxplot") {
      // Box plot distribution comparison between datasets for activeY
      const targetCol = activeY || (commonNumericCols[0] || allNumericCols[0]);
      const boxStats = datasets.map((ds, i) => {
        const stats = ds.columnStats[targetCol];
        return {
          name: ds.name,
          min: stats?.min || 0,
          q1: stats?.q1 || 0,
          median: stats?.median || 0,
          q3: stats?.q3 || 0,
          max: stats?.max || 0,
          outliers: stats?.outliers || 0,
          color: chartColors[i % chartColors.length]
        };
      });

      return (
        <div style={{ padding: "20px 10px" }}>
          <div style={{ fontSize: "13px", fontWeight: "600", color: "#475569", marginBottom: "16px" }}>
            Box Plot Distribution: Five-Number Summary for <strong>'{targetCol}'</strong> Across Datasets
          </div>
          <div style={{ display: "grid", gridTemplateColumns: `repeat(${Math.min(datasets.length, 3)}, 1fr)`, gap: "16px" }}>
            {boxStats.map((b) => (
              <div key={b.name} style={{ background: "#f8fafc", border: `1.5px solid ${b.color}`, borderRadius: "12px", padding: "16px" }}>
                <div style={{ fontWeight: "700", color: b.color, fontSize: "14px", marginBottom: "12px", display: "flex", justifyContent: "space-between" }}>
                  <span>{b.name}</span>
                  <span style={{ fontSize: "11px", background: "white", padding: "2px 8px", borderRadius: "12px", border: "1px solid #cbd5e1", color: "#475569" }}>
                    {b.outliers} Outliers
                  </span>
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: "6px", fontSize: "12px", color: "#334155" }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}><span>Maximum:</span> <strong>{b.max.toLocaleString()}</strong></div>
                  <div style={{ display: "flex", justifyContent: "space-between" }}><span>Q3 (75th):</span> <strong>{b.q3.toLocaleString()}</strong></div>
                  <div style={{ display: "flex", justifyContent: "space-between", color: "#4f46e5", fontWeight: "700" }}><span>Median:</span> <strong>{b.median.toLocaleString()}</strong></div>
                  <div style={{ display: "flex", justifyContent: "space-between" }}><span>Q1 (25th):</span> <strong>{b.q1.toLocaleString()}</strong></div>
                  <div style={{ display: "flex", justifyContent: "space-between" }}><span>Minimum:</span> <strong>{b.min.toLocaleString()}</strong></div>
                  <div style={{ display: "flex", justifyContent: "space-between", marginTop: "4px", paddingTop: "6px", borderTop: "1px dashed #cbd5e1" }}>
                    <span>IQR Spread:</span> <strong>{(b.q3 - b.q1).toFixed(2)}</strong>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      );
    }

    if (effectiveChartType === "heatmap") {
      // Correlation Heatmap Matrix
      const numCols = allNumericCols.slice(0, 6);
      const matrix = correlations.matrix;
      return (
        <div style={{ padding: "10px", overflowX: "auto" }}>
          <div style={{ fontSize: "13px", fontWeight: "600", color: "#475569", marginBottom: "14px" }}>
            Cross-Dataset Pearson Correlation Matrix ({mergedRecords.length.toLocaleString()} combined records)
          </div>
          <table style={{ width: "100%", borderCollapse: "collapse", textAlign: "center", fontSize: "12px" }}>
            <thead>
              <tr>
                <th style={{ padding: "8px", border: "1px solid #e2e8f0", background: "#f8fafc", textAlign: "left" }}>Feature</th>
                {numCols.map(c => (
                  <th key={c} style={{ padding: "8px", border: "1px solid #e2e8f0", background: "#f8fafc" }}>{c}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {numCols.map(rCol => (
                <tr key={rCol}>
                  <td style={{ padding: "8px", border: "1px solid #e2e8f0", fontWeight: "600", textAlign: "left", background: "#f8fafc" }}>{rCol}</td>
                  {numCols.map(cCol => {
                    const r = matrix[rCol]?.[cCol] ?? (rCol === cCol ? 1 : 0);
                    const isDiag = rCol === cCol;
                    const rAbs = Math.abs(r);
                    const bg = isDiag ? "#e2e8f0" : r > 0 ? `rgba(79, 70, 229, ${rAbs * 0.75})` : `rgba(239, 68, 68, ${rAbs * 0.75})`;
                    const color = (!isDiag && rAbs > 0.4) ? "#ffffff" : "#1e293b";
                    return (
                      <td key={cCol} style={{ padding: "8px", border: "1px solid #e2e8f0", background: bg, color, fontWeight: "600" }}>
                        {r.toFixed(2)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
    }

    // Default Bar Chart for Variable Explorer
    const barData = sliceForZoom(variableExplorerData);
    return (
      <ResponsiveContainer width="100%" height={chartHeight}>
        <BarChart data={barData} margin={{ top: 20, right: 35, left: 35, bottom: 65 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
          <XAxis dataKey="name" angle={-20} textAnchor="end" height={50} tick={{ fontSize: 12, fill: "#64748b" }}>
            <Label value={activeX} position="insideBottom" offset={-12} style={{ fontWeight: "bold", fill: "#334155" }} />
          </XAxis>
          <YAxis tick={{ fontSize: 12, fill: "#64748b" }}>
            <Label value={`${aggregation.toUpperCase()}(${activeY})`} angle={-90} position="insideLeft" offset={-15} style={{ fontWeight: "bold", fill: "#334155" }} />
          </YAxis>
          <Tooltip />
          {datasets.map((ds, idx) => (
            <Bar
              key={ds.id}
              dataKey={ds.name}
              fill={chartColors[idx % chartColors.length]}
              radius={[4, 4, 0, 0]}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    );
  };

  return (
    <div className="combined-comparative-dashboard">
      {/* 1. TOP EXECUTIVE SUMMARY BANNER */}
      <div style={{
        background: "linear-gradient(135deg, #eef2ff 0%, #faf5ff 100%)",
        border: "1px solid #c7d2fe",
        borderRadius: "14px",
        padding: "16px 20px",
        marginBottom: "20px",
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        flexWrap: "wrap",
        gap: "14px"
      }}>
        <div style={{ flex: 1, minWidth: "280px" }}>
          <div style={{ fontWeight: "800", color: "#3730a3", fontSize: "15px", display: "flex", alignItems: "center", gap: "8px" }}>
            <Sparkles size={18} style={{ color: "#4f46e5" }} />
            AI-Powered Multi-Dataset Comparative Studio
          </div>
          <div style={{ color: "#475569", fontSize: "13px", marginTop: "4px", lineHeight: "1.5" }}>
            {comparativeInsights.summary}
          </div>
        </div>
        <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
          <div style={{ background: "white", padding: "6px 14px", borderRadius: "8px", border: "1px solid #e2e8f0", textAlign: "center" }}>
            <div style={{ fontSize: "10px", color: "#64748b", fontWeight: "700" }}>DATASETS</div>
            <div style={{ fontSize: "15px", fontWeight: "800", color: "#4f46e5" }}>{datasets.length}</div>
          </div>
          <div style={{ background: "white", padding: "6px 14px", borderRadius: "8px", border: "1px solid #e2e8f0", textAlign: "center" }}>
            <div style={{ fontSize: "10px", color: "#64748b", fontWeight: "700" }}>TOTAL RECORDS</div>
            <div style={{ fontSize: "15px", fontWeight: "800", color: "#06b6d4" }}>{combinedStats.totalRows.toLocaleString()}</div>
          </div>
          <div style={{ background: "white", padding: "6px 14px", borderRadius: "8px", border: "1px solid #e2e8f0", textAlign: "center" }}>
            <div style={{ fontSize: "10px", color: "#64748b", fontWeight: "700" }}>SHARED METRICS</div>
            <div style={{ fontSize: "15px", fontWeight: "800", color: "#10b981" }}>{commonNumericCols.length}</div>
          </div>
        </div>
      </div>

      {/* 2. MODE SELECTOR & DYNAMIC COMPARATIVE CONTROLS */}
      <div style={{
        background: "white",
        border: "1px solid #e2e8f0",
        borderRadius: "12px",
        padding: "14px 18px",
        marginBottom: "18px",
        display: "flex",
        flexDirection: "column",
        gap: "12px"
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "10px" }}>
          <div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
            <span style={{ fontSize: "12px", fontWeight: "700", color: "#1e293b", textTransform: "uppercase", letterSpacing: "0.5px" }}>
              Analytics Scope:
            </span>
            <button
              type="button"
              className={`metric-pill-btn ${analysisMode === "cross_dataset" ? "active" : ""}`}
              onClick={() => setAnalysisMode("cross_dataset")}
            >
              📊 Cross-Dataset Benchmarking
            </button>
            <button
              type="button"
              className={`metric-pill-btn ${analysisMode === "variable_explorer" ? "active" : ""}`}
              onClick={() => setAnalysisMode("variable_explorer")}
            >
              🔍 Feature-Level Relationship Explorer
            </button>
          </div>

          {/* AI Recommended Badge */}
          <div style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "12px", background: "#f5f3ff", color: "#6d28d9", padding: "4px 10px", borderRadius: "8px", border: "1px solid #ddd6fe" }}>
            <Zap size={14} />
            <span>AI Recommends: <strong>{effectiveChartType.toUpperCase()}</strong></span>
          </div>
        </div>

        {/* Sub-Controls: Mode A: Metric Pills */}
        {analysisMode === "cross_dataset" && (
          <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", alignItems: "center", paddingTop: "4px" }}>
            <span style={{ fontSize: "12px", fontWeight: "600", color: "#64748b" }}>Compare Metric:</span>
            {[
              { id: "rows", label: "📊 Volume (Rows)" },
              { id: "columns", label: "📐 Features (Cols)" },
              { id: "missing", label: "❓ Missing Cells" },
              { id: "duplicates", label: "📄 Duplicates" },
              { id: "anomalies", label: "⚠️ IQR Anomalies" },
              { id: "sizeKb", label: "💾 Size (KB)" },
              { id: "avg_numeric", label: `📈 Mean ${commonNumericCols[0] || "Value"}` }
            ].map(m => (
              <button
                key={m.id}
                type="button"
                className={`metric-pill-btn ${crossMetric === m.id ? "active" : ""}`}
                onClick={() => setCrossMetric(m.id)}
              >
                {m.label}
              </button>
            ))}
          </div>
        )}

        {/* Sub-Controls: Mode B: Dynamic Axes & Aggregations */}
        {analysisMode === "variable_explorer" && (
          <div style={{ display: "flex", gap: "12px", flexWrap: "wrap", alignItems: "center", paddingTop: "6px", borderTop: "1px dashed #e2e8f0" }}>
            {/* X-Axis Selector */}
            <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
              <span style={{ fontSize: "12px", fontWeight: "600", color: "#475569" }}>X-Axis:</span>
              <select
                value={activeX}
                onChange={(e) => setSelectedX(e.target.value)}
                style={{ padding: "5px 10px", borderRadius: "6px", border: "1px solid #cbd5e1", fontSize: "12px", background: "#f8fafc", fontWeight: "600" }}
              >
                {allCategoricalCols.map(c => (
                  <option key={c} value={c}>[ABC] {c}</option>
                ))}
                {allNumericCols.map(c => (
                  <option key={c} value={c}>[123] {c}</option>
                ))}
              </select>
            </div>

            {/* Y-Axis Selector */}
            <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
              <span style={{ fontSize: "12px", fontWeight: "600", color: "#475569" }}>Y-Axis:</span>
              <select
                value={activeY}
                onChange={(e) => setSelectedY(e.target.value)}
                style={{ padding: "5px 10px", borderRadius: "6px", border: "1px solid #cbd5e1", fontSize: "12px", background: "#f8fafc", fontWeight: "600" }}
              >
                {allNumericCols.map(c => (
                  <option key={c} value={c}>[123] {c} {commonNumericCols.includes(c) ? "★ Shared" : ""}</option>
                ))}
              </select>
            </div>

            {/* Aggregation Selector */}
            <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
              <span style={{ fontSize: "12px", fontWeight: "600", color: "#475569" }}>Aggregation:</span>
              <select
                value={aggregation}
                onChange={(e) => setAggregation(e.target.value)}
                style={{ padding: "5px 10px", borderRadius: "6px", border: "1px solid #cbd5e1", fontSize: "12px", background: "#f8fafc", fontWeight: "600" }}
              >
                <option value="average">Average (Mean)</option>
                <option value="sum">Sum (Total)</option>
                <option value="count">Count (Frequency)</option>
                <option value="min">Minimum</option>
                <option value="max">Maximum</option>
                <option value="median">Median</option>
              </select>
            </div>
          </div>
        )}

        {/* Chart Type Overrides */}
        <div style={{ display: "flex", gap: "6px", flexWrap: "wrap", alignItems: "center", paddingTop: "4px" }}>
          <span style={{ fontSize: "12px", fontWeight: "600", color: "#64748b", marginRight: "4px" }}>Chart Type:</span>
          {[
            { id: "auto", label: "⚡ Auto (AI)" },
            { id: "bar", label: "Bar" },
            { id: "line", label: "Line" },
            { id: "scatter", label: "Scatter" },
            { id: "histogram", label: "Histogram" },
            { id: "pie", label: "Pie" },
            { id: "boxplot", label: "Box Plot" },
            { id: "heatmap", label: "Heatmap" }
          ].map(ct => (
            <button
              key={ct.id}
              type="button"
              className={`metric-pill-btn ${userChartType === ct.id ? "active" : ""}`}
              onClick={() => setUserChartType(ct.id)}
            >
              {ct.label}
            </button>
          ))}
        </div>
      </div>

      {/* 3. VISUALIZATION CARD */}
      <div style={{ background: "white", borderRadius: "14px", border: "1px solid #e2e8f0", padding: "16px", marginBottom: "24px" }}>
        {renderComparativeGraphic()}
      </div>

      {/* 4. SUMMARY COMPARISON CARDS (Total Records, Columns, Numeric, Categorical, Missing, Duplicates, Outliers, Memory) */}
      <div style={{ marginBottom: "24px" }}>
        <div style={{ fontSize: "14px", fontWeight: "700", color: "#1e293b", marginBottom: "12px", display: "flex", alignItems: "center", gap: "8px" }}>
          <Layers size={18} style={{ color: "#4f46e5" }} />
          Cross-Dataset Summary Comparison Cards
        </div>
        <div style={{ display: "grid", gridTemplateColumns: `repeat(${Math.min(datasets.length, 3)}, 1fr)`, gap: "16px" }}>
          {datasets.map((ds, idx) => (
            <div
              key={ds.id}
              style={{
                background: "white",
                border: "1px solid #e2e8f0",
                borderTop: `4px solid ${chartColors[idx % chartColors.length]}`,
                borderRadius: "12px",
                padding: "16px",
                boxShadow: "0 2px 8px rgba(0,0,0,0.03)"
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: "10px" }}>
                <div>
                  <h4 style={{ margin: 0, fontSize: "14px", fontWeight: "700", color: "#1e293b" }}>{ds.fullName}</h4>
                  <span style={{ fontSize: "11px", color: "#64748b" }}>Format: {ds.format}</span>
                </div>
                <span style={{ fontSize: "11px", fontWeight: "700", background: "#f1f5f9", padding: "2px 8px", borderRadius: "6px" }}>
                  Dataset {idx + 1}
                </span>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "8px", fontSize: "12px", color: "#475569" }}>
                <div>Records: <strong style={{ color: "#1e293b" }}>{ds.rows.toLocaleString()}</strong></div>
                <div>Columns: <strong style={{ color: "#1e293b" }}>{ds.columns}</strong></div>
                <div>Numeric: <strong style={{ color: "#4f46e5" }}>{ds.numericColumns.length}</strong></div>
                <div>Categorical: <strong style={{ color: "#06b6d4" }}>{ds.categoricalColumns.length}</strong></div>
                <div>Missing: <strong style={{ color: ds.missing > 0 ? "#ef4444" : "#10b981" }}>{ds.missing}</strong></div>
                <div>Duplicates: <strong style={{ color: ds.duplicates > 0 ? "#f59e0b" : "#10b981" }}>{ds.duplicates}</strong></div>
                <div>Outliers: <strong style={{ color: ds.anomalies > 0 ? "#ea580c" : "#10b981" }}>{ds.anomalies}</strong></div>
                <div>Size: <strong>{ds.sizeKb} KB</strong></div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* 5. STATISTICAL DIFFERENCES & CORE DISTRIBUTION OBSERVATIONS */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "20px", marginBottom: "24px" }}>
        {/* Statistical Contrasts */}
        <div style={{ background: "white", border: "1px solid #e2e8f0", borderRadius: "14px", padding: "18px" }}>
          <div style={{ fontSize: "14px", fontWeight: "700", color: "#1e293b", marginBottom: "12px", display: "flex", alignItems: "center", gap: "8px" }}>
            <Activity size={18} style={{ color: "#06b6d4" }} />
            Core Distribution Observations (Dataset A vs Dataset B)
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
            {comparativeInsights.statisticalDifferences.map((item, idx) => (
              <div key={idx} style={{ background: "#f8fafc", padding: "10px 14px", borderRadius: "8px", border: "1px solid #e2e8f0", fontSize: "12.5px", color: "#334155" }}>
                <div style={{ fontWeight: "700", color: "#0e7490", marginBottom: "4px" }}>Feature: {item.column}</div>
                <div>{item.text}</div>
              </div>
            ))}
            {comparativeInsights.distributionObservations.map((obs, idx) => (
              <div key={`obs-${idx}`} style={{ background: "#f0fdf4", padding: "10px 14px", borderRadius: "8px", border: "1px solid #bbf7d0", fontSize: "12.5px", color: "#166534" }}>
                <strong>Variance & Dispersion:</strong> {obs.text}
              </div>
            ))}
          </div>
        </div>

        {/* Correlation Highlights */}
        <div style={{ background: "white", border: "1px solid #e2e8f0", borderRadius: "14px", padding: "18px" }}>
          <div style={{ fontSize: "14px", fontWeight: "700", color: "#1e293b", marginBottom: "12px", display: "flex", alignItems: "center", gap: "8px" }}>
            <TrendingUp size={18} style={{ color: "#8b5cf6" }} />
            Cross-Dataset Correlation Analysis
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
            {correlations.strongestPositive && (
              <div style={{ background: "#f5f3ff", border: "1px solid #ddd6fe", padding: "12px 14px", borderRadius: "8px" }}>
                <div style={{ fontSize: "11px", fontWeight: "700", color: "#6d28d9", textTransform: "uppercase" }}>Strongest Positive Correlation</div>
                <div style={{ fontSize: "14px", fontWeight: "800", color: "#4c1d95", marginTop: "2px" }}>
                  '{correlations.strongestPositive.col1}' ↔ '{correlations.strongestPositive.col2}'
                </div>
                <div style={{ fontSize: "12px", color: "#5b21b6", marginTop: "4px" }}>
                  Pearson r = <strong>+{correlations.strongestPositive.correlation.toFixed(2)}</strong> (Direct proportional driver)
                </div>
              </div>
            )}

            {correlations.strongestNegative && (
              <div style={{ background: "#fff1f2", border: "1px solid #fecdd3", padding: "12px 14px", borderRadius: "8px" }}>
                <div style={{ fontSize: "11px", fontWeight: "700", color: "#be123c", textTransform: "uppercase" }}>Strongest Inverse Correlation</div>
                <div style={{ fontSize: "14px", fontWeight: "800", color: "#881337", marginTop: "2px" }}>
                  '{correlations.strongestNegative.col1}' ↔ '{correlations.strongestNegative.col2}'
                </div>
                <div style={{ fontSize: "12px", color: "#9f1239", marginTop: "4px" }}>
                  Pearson r = <strong>{correlations.strongestNegative.correlation.toFixed(2)}</strong> (Inverse relationship)
                </div>
              </div>
            )}

            <div style={{ fontSize: "12px", color: "#64748b", marginTop: "4px" }}>
              Identified {correlations.topPairs.length} statistically significant feature pairs across combined observations.
            </div>
          </div>
        </div>
      </div>

      {/* 6. BUSINESS INTERPRETATION & DIRECTIVES (EVIDENCE FROM BOTH DATASETS) */}
      <div style={{ background: "white", border: "1px solid #e2e8f0", borderRadius: "14px", padding: "20px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "16px", flexWrap: "wrap", gap: "10px" }}>
          <div>
            <div style={{ fontSize: "15px", fontWeight: "800", color: "#1e293b", display: "flex", alignItems: "center", gap: "8px" }}>
              <Zap size={18} style={{ color: "#eab308" }} />
              Autonomous Business Recommendations (Synthesized from Both Datasets)
            </div>
            <div style={{ fontSize: "12px", color: "#64748b", marginTop: "2px" }}>
              Data-driven strategic directives and expected business impacts formulated from cross-dataset intelligence.
            </div>
          </div>
          <span style={{ fontSize: "11px", fontWeight: "700", background: "#fef3c7", color: "#92400e", padding: "4px 10px", borderRadius: "8px", border: "1px solid #fde68a" }}>
            {comparativeInsights.businessRecommendations.length} Strategic Directives
          </span>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: "16px" }}>
          {comparativeInsights.businessRecommendations.map((rec) => (
            <div
              key={rec.id}
              style={{
                background: "#fafaf9",
                border: "1px solid #e7e5e4",
                borderLeft: "4px solid #4f46e5",
                borderRadius: "10px",
                padding: "16px",
                display: "flex",
                flexDirection: "column",
                gap: "8px"
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
                <span style={{ fontSize: "11px", fontWeight: "700", color: "#4f46e5", textTransform: "uppercase" }}>{rec.category}</span>
                <span style={{ fontSize: "10px", fontWeight: "700", background: rec.priority === "HIGH IMPACT" ? "#fee2e2" : "#f1f5f9", color: rec.priority === "HIGH IMPACT" ? "#b91c1c" : "#475569", padding: "2px 8px", borderRadius: "4px" }}>
                  {rec.priority}
                </span>
              </div>
              <h5 style={{ margin: "2px 0 0", fontSize: "13.5px", fontWeight: "700", color: "#1c1917" }}>{rec.title}</h5>
              <p style={{ margin: 0, fontSize: "12.5px", color: "#44403c", lineHeight: "1.4" }}>{rec.action}</p>
              <div style={{ background: "#f0fdf4", border: "1px solid #bbf7d0", padding: "8px 10px", borderRadius: "6px", fontSize: "12px", color: "#15803d", fontWeight: "600" }}>
                🚀 {rec.impact}
              </div>
              <div style={{ fontSize: "11px", color: "#78716c", borderTop: "1px dashed #d6d3d1", paddingTop: "6px" }}>
                📊 <strong>Evidence:</strong> {rec.evidence}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
