import React from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";
import ChartErrorBoundary from "../analytics/ChartErrorBoundary";

const CURVE_COLORS = ["#4f46e5", "#0ea5e9", "#10b981", "#f59e0b", "#ec4899", "#8b5cf6"];

export default function DLVisualizations({ result }) {
  if (!result) return null;

  const viz = result.visualizations || {};
  const history = viz.training_curves || result.history || [];
  const hasAccuracy = history.some((h) => h.val_accuracy !== null && h.val_accuracy !== undefined);
  const cm = viz.confusion_matrix;
  const rocCurves = viz.roc_curves || [];
  const prCurves = viz.pr_curves || [];
  const actualVsPred = viz.actual_vs_predicted || [];

  return (
    <div className="dl-viz-grid">
      {history.length > 0 && (
        <div className="dl-card">
          <h4 className="dl-card-title">Training vs. Validation Loss</h4>
          <p className="dl-card-sub">Epoch-by-epoch convergence with Early Stopping and LR scheduling.</p>
          <ChartErrorBoundary chartType="line" height={270}>
            <div style={{ width: "100%", height: 270 }}>
              <ResponsiveContainer>
                <LineChart data={history} margin={{ top: 10, right: 16, bottom: 10, left: 6 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#4f46e5" strokeWidth={2.2} dot={{ r: 2.5 }} />
                  <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#f59e0b" strokeWidth={2.2} dot={{ r: 2.5 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </ChartErrorBoundary>
        </div>
      )}

      {hasAccuracy && (
        <div className="dl-card">
          <h4 className="dl-card-title">Training vs. Validation Accuracy</h4>
          <p className="dl-card-sub">Classification accuracy trajectory across epochs.</p>
          <ChartErrorBoundary chartType="line" height={270}>
            <div style={{ width: "100%", height: 270 }}>
              <ResponsiveContainer>
                <LineChart data={history} margin={{ top: 10, right: 16, bottom: 10, left: 6 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="train_accuracy" name="Train Acc" stroke="#10b981" strokeWidth={2.2} dot={{ r: 2.5 }} />
                  <Line type="monotone" dataKey="val_accuracy" name="Val Acc" stroke="#0ea5e9" strokeWidth={2.2} dot={{ r: 2.5 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </ChartErrorBoundary>
        </div>
      )}

      {actualVsPred.length > 0 && (
        <div className="dl-card">
          <h4 className="dl-card-title">Neural Network Actual vs. Predicted</h4>
          <p className="dl-card-sub">Holdout test predictions vs. ground-truth values.</p>
          <ChartErrorBoundary chartType="scatter" height={270}>
            <div style={{ width: "100%", height: 270 }}>
              <ResponsiveContainer>
                <ScatterChart margin={{ top: 10, right: 16, bottom: 10, left: 6 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" dataKey="actual" name="Actual" tick={{ fontSize: 11 }} />
                  <YAxis type="number" dataKey="predicted" name="Predicted" tick={{ fontSize: 11 }} />
                  <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                  <Scatter name="Test Samples" data={actualVsPred} fill="#6366f1" />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </ChartErrorBoundary>
        </div>
      )}

      {cm && Array.isArray(cm.matrix) && cm.matrix.length > 0 && (
        <div className="dl-card">
          <h4 className="dl-card-title">Confusion Matrix</h4>
          <p className="dl-card-sub">Test-set true classes (rows) vs. predicted classes (columns).</p>
          <div className="dl-table-scroll">
            <table className="dl-cm-table">
              <thead>
                <tr>
                  <th>True \ Pred</th>
                  {cm.labels.map((lbl) => (
                    <th key={lbl}>{lbl}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cm.matrix.map((row, rIdx) => (
                  <tr key={cm.labels[rIdx] || rIdx}>
                    <th>{cm.labels[rIdx]}</th>
                    {row.map((val, cIdx) => (
                      <td key={cIdx} className={rIdx === cIdx ? "dl-cm-diag" : ""}>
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

      {rocCurves.length > 0 && (
        <div className="dl-card">
          <h4 className="dl-card-title">ROC Curve (Receiver Operating Characteristic)</h4>
          <p className="dl-card-sub">
            {rocCurves.map((c) => `${c.label}: AUC=${c.auc ?? "N/A"}`).join(" · ")}
          </p>
          <ChartErrorBoundary chartType="line" height={270}>
            <div style={{ width: "100%", height: 270 }}>
              <ResponsiveContainer>
                <LineChart margin={{ top: 10, right: 16, bottom: 10, left: 6 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" dataKey="fpr" domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  {rocCurves.map((curve, idx) => (
                    <Line
                      key={curve.label}
                      data={curve.points}
                      type="monotone"
                      dataKey="tpr"
                      name={`${curve.label} (AUC ${curve.auc})`}
                      stroke={CURVE_COLORS[idx % CURVE_COLORS.length]}
                      strokeWidth={2}
                      dot={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </ChartErrorBoundary>
        </div>
      )}

      {prCurves.length > 0 && (
        <div className="dl-card">
          <h4 className="dl-card-title">Precision-Recall Curve</h4>
          <p className="dl-card-sub">
            {prCurves.map((c) => `${c.label}: AP=${c.ap ?? "N/A"}`).join(" · ")}
          </p>
          <ChartErrorBoundary chartType="line" height={270}>
            <div style={{ width: "100%", height: 270 }}>
              <ResponsiveContainer>
                <LineChart margin={{ top: 10, right: 16, bottom: 10, left: 6 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" dataKey="recall" domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <YAxis type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  {prCurves.map((curve, idx) => (
                    <Line
                      key={curve.label}
                      data={curve.points}
                      type="monotone"
                      dataKey="precision"
                      name={`${curve.label} (AP ${curve.ap})`}
                      stroke={CURVE_COLORS[idx % CURVE_COLORS.length]}
                      strokeWidth={2}
                      dot={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </ChartErrorBoundary>
        </div>
      )}
    </div>
  );
}
