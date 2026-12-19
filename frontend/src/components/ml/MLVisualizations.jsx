import React from "react";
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
  ComposedChart,
  Area,
  Cell,
  Legend,
  ReferenceLine,
} from "recharts";
import ChartErrorBoundary from "../analytics/ChartErrorBoundary";

const CLUSTER_COLORS = [
  "#4f46e5",
  "#0ea5e9",
  "#10b981",
  "#f59e0b",
  "#ec4899",
  "#8b5cf6",
  "#14b8a6",
  "#f97316",
];

export default function MLVisualizations({ result }) {
  if (!result) return null;

  const task = result.task_type;
  const viz = result.visualizations || {};
  const featureImportance = result.feature_importance || viz.feature_importance || [];

  return (
    <div className="ml-viz-grid">
      {task === "regression" && Array.isArray(viz.actual_vs_predicted) && viz.actual_vs_predicted.length > 0 && (
        <>
          <div className="ml-card">
            <h4 className="ml-card-title">Actual vs. Predicted Values</h4>
            <p className="ml-card-sub">Holdout test predictions plotted against ground-truth target values.</p>
            <ChartErrorBoundary chartType="scatter" height={280}>
              <div style={{ width: "100%", height: 280 }}>
                <ResponsiveContainer>
                  <ScatterChart margin={{ top: 12, right: 16, bottom: 16, left: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" dataKey="actual" name="Actual" tick={{ fontSize: 11 }} />
                    <YAxis type="number" dataKey="predicted" name="Predicted" tick={{ fontSize: 11 }} />
                    <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                    <Scatter name="Test Samples" data={viz.actual_vs_predicted} fill="#4f46e5" />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </ChartErrorBoundary>
          </div>

          <div className="ml-card">
            <h4 className="ml-card-title">Prediction Residuals (Actual − Predicted)</h4>
            <p className="ml-card-sub">Residuals centered near zero indicate unbiased regression fit.</p>
            <ChartErrorBoundary chartType="bar" height={280}>
              <div style={{ width: "100%", height: 280 }}>
                <ResponsiveContainer>
                  <BarChart data={viz.actual_vs_predicted.slice(0, 40)} margin={{ top: 12, right: 16, bottom: 16, left: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="index" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <ReferenceLine y={0} stroke="#64748b" />
                    <Bar dataKey="residual" name="Residual" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartErrorBoundary>
          </div>
        </>
      )}

      {task === "classification" && viz.confusion_matrix && (
        <div className="ml-card">
          <h4 className="ml-card-title">Confusion Matrix (Holdout Test Set)</h4>
          <p className="ml-card-sub">Rows represent true classes; columns represent predicted classes.</p>
          <div className="ml-table-scroll">
            <table className="ml-cm-table">
              <thead>
                <tr>
                  <th>True \ Pred</th>
                  {viz.confusion_matrix.labels.map((lbl) => (
                    <th key={lbl}>{lbl}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {viz.confusion_matrix.matrix.map((row, rIdx) => (
                  <tr key={viz.confusion_matrix.labels[rIdx] || rIdx}>
                    <th>{viz.confusion_matrix.labels[rIdx]}</th>
                    {row.map((val, cIdx) => (
                      <td
                        key={cIdx}
                        className={rIdx === cIdx ? "ml-cm-diag" : ""}
                      >
                        {val}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {task === "clustering" && Array.isArray(viz.pca_scatter) && viz.pca_scatter.length > 0 && (
        <>
          <div className="ml-card">
            <h4 className="ml-card-title">Customer Segmentation (2D PCA Projection)</h4>
            <p className="ml-card-sub">
              Variance explained: PC1 {viz.explained_variance_pct?.[0] ?? 0}% | PC2 {viz.explained_variance_pct?.[1] ?? 0}%
            </p>
            <ChartErrorBoundary chartType="scatter" height={290}>
              <div style={{ width: "100%", height: 290 }}>
                <ResponsiveContainer>
                  <ScatterChart margin={{ top: 12, right: 16, bottom: 16, left: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" dataKey="pc1" name="PC1" tick={{ fontSize: 11 }} />
                    <YAxis type="number" dataKey="pc2" name="PC2" tick={{ fontSize: 11 }} />
                    <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                    <Legend />
                    {Array.from(new Set(viz.pca_scatter.map((p) => p.cluster))).map((clusterId) => (
                      <Scatter
                        key={clusterId}
                        name={`Segment ${clusterId + 1}`}
                        data={viz.pca_scatter.filter((p) => p.cluster === clusterId)}
                        fill={CLUSTER_COLORS[clusterId % CLUSTER_COLORS.length]}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </ChartErrorBoundary>
          </div>

          {Array.isArray(viz.k_silhouette_curve) && viz.k_silhouette_curve.length > 1 && (
            <div className="ml-card">
              <h4 className="ml-card-title">Silhouette Score vs. Cluster Count (k)</h4>
              <p className="ml-card-sub">Higher silhouette score indicates cleaner cluster separation.</p>
              <ChartErrorBoundary chartType="line" height={290}>
                <div style={{ width: "100%", height: 290 }}>
                  <ResponsiveContainer>
                    <LineChart data={viz.k_silhouette_curve} margin={{ top: 12, right: 16, bottom: 16, left: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="k" tick={{ fontSize: 11 }} />
                      <YAxis domain={[-0.2, 1]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="silhouette_score" name="Silhouette Score" stroke="#4f46e5" strokeWidth={2.5} dot={{ r: 4 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </ChartErrorBoundary>
            </div>
          )}
        </>
      )}

      {task === "forecasting" && (
        <div className="ml-card ml-card-full">
          <h4 className="ml-card-title">Historical Fit & Future Forecast (95% Confidence Interval)</h4>
          <p className="ml-card-sub">
            Chronological actuals, holdout test predictions, and autoregressive future horizon for {result.target_column}.
          </p>
          <ChartErrorBoundary chartType="line" height={320}>
            <div style={{ width: "100%", height: 320 }}>
              <ResponsiveContainer>
                <ComposedChart
                  data={[
                    ...(viz.historical || []).map((h) => ({
                      date: h.date,
                      actual: h.actual,
                      predicted: h.predicted,
                    })),
                    ...(viz.forecast || []).map((f) => ({
                      date: f.date,
                      forecast: f.predicted,
                      lower_95: f.lower_95,
                      upper_95: f.upper_95,
                    })),
                  ]}
                  margin={{ top: 12, right: 16, bottom: 16, left: 8 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="date" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Area type="monotone" dataKey="upper_95" name="Upper 95%" stroke="none" fill="#c7d2fe" fillOpacity={0.35} />
                  <Area type="monotone" dataKey="lower_95" name="Lower 95%" stroke="none" fill="#ffffff" fillOpacity={0.6} />
                  <Line type="monotone" dataKey="actual" name="Actual" stroke="#0f172a" strokeWidth={2} dot={{ r: 2 }} />
                  <Line type="monotone" dataKey="predicted" name="Holdout Predicted" stroke="#0ea5e9" strokeWidth={2} strokeDasharray="4 4" />
                  <Line type="monotone" dataKey="forecast" name="Future Forecast" stroke="#4f46e5" strokeWidth={2.5} dot={{ r: 3 }} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </ChartErrorBoundary>
        </div>
      )}

      {task === "anomaly_detection" && Array.isArray(viz.pca_scatter) && viz.pca_scatter.length > 0 && (
        <div className="ml-card">
          <h4 className="ml-card-title">Anomaly Detection Scatter (2D PCA Projection)</h4>
          <p className="ml-card-sub">Isolation Forest outliers highlighted against normal observations.</p>
          <ChartErrorBoundary chartType="scatter" height={290}>
            <div style={{ width: "100%", height: 290 }}>
              <ResponsiveContainer>
                <ScatterChart margin={{ top: 12, right: 16, bottom: 16, left: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" dataKey="pc1" name="PC1" tick={{ fontSize: 11 }} />
                  <YAxis type="number" dataKey="pc2" name="PC2" tick={{ fontSize: 11 }} />
                  <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                  <Legend />
                  <Scatter
                    name="Normal"
                    data={viz.pca_scatter.filter((p) => !p.is_anomaly)}
                    fill="#10b981"
                  />
                  <Scatter
                    name="Anomaly"
                    data={viz.pca_scatter.filter((p) => p.is_anomaly)}
                    fill="#ef4444"
                  />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </ChartErrorBoundary>
        </div>
      )}

      {Array.isArray(featureImportance) && featureImportance.length > 0 && (
        <div className="ml-card">
          <h4 className="ml-card-title">Top Feature Importance Drivers</h4>
          <p className="ml-card-sub">Normalized contribution of top transformed features in {result.best_model}.</p>
          <ChartErrorBoundary chartType="bar" height={290}>
            <div style={{ width: "100%", height: 290 }}>
              <ResponsiveContainer>
                <BarChart
                  data={featureImportance.slice(0, 10)}
                  layout="vertical"
                  margin={{ top: 8, right: 20, bottom: 8, left: 30 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={{ fontSize: 11 }} />
                  <YAxis type="category" dataKey="feature" width={120} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="importance" name="Importance" fill="#6366f1" radius={[0, 4, 4, 0]}>
                    {featureImportance.slice(0, 10).map((_, idx) => (
                      <Cell key={idx} fill={CLUSTER_COLORS[idx % CLUSTER_COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </ChartErrorBoundary>
        </div>
      )}
    </div>
  );
}
