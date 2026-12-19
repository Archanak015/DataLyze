import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const COLORS = ["#4f46e5", "#0891b2", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#ec4899", "#14b8a6"];

const ALL_TYPES = [
  { id: "bar", label: "Bar Chart" },
  { id: "line", label: "Line Chart" },
  { id: "pie", label: "Pie Chart" },
  { id: "scatter", label: "Scatter Plot" },
  { id: "histogram", label: "Histogram" },
  { id: "box", label: "Box Plot" },
  { id: "heatmap", label: "Heatmap" },
  { id: "kpi", label: "KPI Cards" },
  { id: "table", label: "Data Table" },
];

export default function SQLVisualizer({ rows = [], columns = [], visualization }) {
  const [chartType, setChartType] = useState(visualization?.recommended_chart || "table");
  const [xCol, setXCol] = useState(visualization?.config?.x_column || columns[0] || "");
  const [yCol, setYCol] = useState(visualization?.config?.y_column || columns[1] || columns[0] || "");

  useEffect(() => {
    if (visualization?.recommended_chart) setChartType(visualization.recommended_chart);
    if (visualization?.config?.x_column) setXCol(visualization.config.x_column);
    if (visualization?.config?.y_column) setYCol(visualization.config.y_column);
  }, [visualization]);

  if (!rows || rows.length === 0) {
    return (
      <div style={{ padding: 18, textAlign: "center", color: "#64748b", border: "1px dashed #cbd5e1", borderRadius: 10 }}>
        No result rows to visualize yet. Run a query or ask AI Copilot above.
      </div>
    );
  }

  const numericData = rows.slice(0, 120).map((r, idx) => ({
    ...r,
    __xLabel: r[xCol] !== undefined && r[xCol] !== null ? String(r[xCol]) : String(idx + 1),
    __yVal: Number(r[yCol]),
    __xVal: Number(r[xCol]),
  }));

  const kpiCards = visualization?.kpi_cards || [];
  const histBins = visualization?.histogram_bins || [];
  const boxStats = visualization?.box_stats || [];
  const heatmap = visualization?.heatmap || { x_labels: [], y_labels: [], cells: [], min: 0, max: 0 };

  const renderChartBody = () => {
    if (chartType === "kpi") {
      return (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))", gap: 12 }}>
          {(kpiCards.length > 0 ? kpiCards : [{ label: "Rows", value: rows.length }]).map((card, i) => (
            <div key={i} className="nl2sql-kpi-card">
              <div className="nl2sql-kpi-title">{card.label}</div>
              <div className="nl2sql-kpi-val">{Number(card.value).toLocaleString()}</div>
              {card.average !== undefined && (
                <div style={{ fontSize: 11.5, color: "#64748b", marginTop: 4 }}>
                  Avg: {Number(card.average).toLocaleString()} · Max: {Number(card.max).toLocaleString()}
                </div>
              )}
            </div>
          ))}
        </div>
      );
    }

    if (chartType === "bar") {
      return (
        <div style={{ width: "100%", height: 320 }}>
          <ResponsiveContainer>
            <BarChart data={numericData} margin={{ top: 12, right: 16, bottom: 24, left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="__xLabel" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend />
              <Bar dataKey="__yVal" name={yCol || "Value"} fill="#4f46e5" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      );
    }

    if (chartType === "line") {
      return (
        <div style={{ width: "100%", height: 320 }}>
          <ResponsiveContainer>
            <LineChart data={numericData} margin={{ top: 12, right: 16, bottom: 24, left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="__xLabel" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="__yVal" name={yCol || "Metric"} stroke="#0891b2" strokeWidth={2.5} dot={{ r: 3.5 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      );
    }

    if (chartType === "pie") {
      const pieSlice = numericData.filter((d) => !Number.isNaN(d.__yVal) && d.__yVal > 0).slice(0, 10);
      return (
        <div style={{ width: "100%", height: 320 }}>
          <ResponsiveContainer>
            <PieChart>
              <Pie data={pieSlice} dataKey="__yVal" nameKey="__xLabel" cx="50%" cy="50%" outerRadius={110} label>
                {pieSlice.map((_, i) => (
                  <Cell key={i} fill={COLORS[i % COLORS.length]} />
                ))}
              </Pie>
              <Tooltip />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        </div>
      );
    }

    if (chartType === "scatter") {
      const scatterPts = numericData.filter((d) => !Number.isNaN(d.__xVal) && !Number.isNaN(d.__yVal));
      return (
        <div style={{ width: "100%", height: 320 }}>
          <ResponsiveContainer>
            <ScatterChart margin={{ top: 12, right: 16, bottom: 20, left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis type="number" dataKey="__xVal" name={xCol} tick={{ fontSize: 11 }} />
              <YAxis type="number" dataKey="__yVal" name={yCol} tick={{ fontSize: 11 }} />
              <Tooltip cursor={{ strokeDasharray: "3 3" }} />
              <Scatter name={`${xCol} vs ${yCol}`} data={scatterPts} fill="#8b5cf6" />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      );
    }

    if (chartType === "histogram") {
      return (
        <div style={{ width: "100%", height: 320 }}>
          <ResponsiveContainer>
            <BarChart data={histBins} margin={{ top: 12, right: 16, bottom: 24, left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="bin" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Bar dataKey="count" name={`${yCol || "Metric"} Frequency`} fill="#10b981" radius={[5, 5, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      );
    }

    if (chartType === "box") {
      return (
        <div>
          <div style={{ width: "100%", height: 260 }}>
            <ResponsiveContainer>
              <BarChart data={boxStats} margin={{ top: 10, right: 16, bottom: 16, left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="group" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="q1" name="Q1 (25%)" fill="#94a3b8" />
                <Bar dataKey="median" name="Median" fill="#4f46e5" />
                <Bar dataKey="q3" name="Q3 (75%)" fill="#0891b2" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div style={{ overflowX: "auto", marginTop: 10 }}>
            <table className="nl2sql-table">
              <thead>
                <tr>
                  <th>Group</th><th>Min</th><th>Q1</th><th>Median</th><th>Q3</th><th>Max</th><th>IQR</th>
                </tr>
              </thead>
              <tbody>
                {boxStats.map((b, i) => (
                  <tr key={i}>
                    <td><strong>{b.group}</strong></td><td>{b.min}</td><td>{b.q1}</td><td>{b.median}</td><td>{b.q3}</td><td>{b.max}</td><td>{b.iqr}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      );
    }

    if (chartType === "heatmap") {
      if (!heatmap.cells || heatmap.cells.length === 0) {
        return (
          <div style={{ padding: 14, color: "#64748b", fontSize: 13 }}>
            Heatmap requires at least two dimensions plus a numeric metric. Try another chart type or include two grouped dimensions.
          </div>
        );
      }
      const span = Math.max((heatmap.max || 1) - (heatmap.min || 0), 1);
      const cellMap = new Map(heatmap.cells.map((c) => [`${c.x}|||${c.y}`, c.value]));
      return (
        <div style={{ overflowX: "auto" }}>
          <table className="nl2sql-table">
            <thead>
              <tr>
                <th>Dimension</th>
                {heatmap.x_labels.map((xl) => <th key={xl}>{xl}</th>)}
              </tr>
            </thead>
            <tbody>
              {heatmap.y_labels.map((yl) => (
                <tr key={yl}>
                  <td><strong>{yl}</strong></td>
                  {heatmap.x_labels.map((xl) => {
                    const v = cellMap.get(`${xl}|||${yl}`) ?? 0;
                    const ratio = Math.max(0.08, Math.min(0.9, (v - (heatmap.min || 0)) / span));
                    return (
                      <td
                        key={xl}
                        style={{
                          background: `rgba(79, 70, 229, ${ratio.toFixed(2)})`,
                          color: ratio > 0.48 ? "#ffffff" : "#0f172a",
                          fontWeight: 600,
                          textAlign: "center",
                        }}
                      >
                        {Number(v).toLocaleString()}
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

    // Default: Data Table
    return (
      <div style={{ overflowX: "auto", maxHeight: 360 }}>
        <table className="nl2sql-table">
          <thead>
            <tr>
              {columns.map((c) => <th key={c}>{c}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.slice(0, 200).map((row, idx) => (
              <tr key={idx}>
                {columns.map((c) => (
                  <td key={c}>{row[c] === null || row[c] === undefined ? "NULL" : String(row[c])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  };

  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 12 }}>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {ALL_TYPES.map((t) => (
            <button
              key={t.id}
              type="button"
              className={`nl2sql-chip ${chartType === t.id ? "active" : ""}`}
              onClick={() => setChartType(t.id)}
            >
              {t.label}
              {visualization?.recommended_chart === t.id ? " ★" : ""}
            </button>
          ))}
        </div>

        {chartType !== "table" && chartType !== "kpi" && columns.length > 0 && (
          <div style={{ display: "flex", gap: 8, alignItems: "center", fontSize: 12 }}>
            <label>
              X:{" "}
              <select value={xCol} onChange={(e) => setXCol(e.target.value)} style={{ padding: "4px 6px", borderRadius: 6, border: "1px solid #cbd5e1" }}>
                {columns.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </label>
            <label>
              Y:{" "}
              <select value={yCol} onChange={(e) => setYCol(e.target.value)} style={{ padding: "4px 6px", borderRadius: 6, border: "1px solid #cbd5e1" }}>
                {columns.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </label>
          </div>
        )}
      </div>

      {visualization?.reason && (
        <div style={{ fontSize: 12, color: "#4338ca", background: "#eef2ff", padding: "6px 10px", borderRadius: 7, marginBottom: 10 }}>
          <strong>Auto-Visualization Insight:</strong> {visualization.reason}
        </div>
      )}

      {renderChartBody()}
    </div>
  );
}
