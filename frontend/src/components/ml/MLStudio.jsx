import React, { useEffect, useMemo, useState } from "react";
import {
  Brain,
  Play,
  Sparkles,
  FileText,
  Download,
  Trash2,
  AlertTriangle,
  Loader2,
  Layers,
  Target,
  Activity,
} from "lucide-react";
import MLVisualizations from "./MLVisualizations";
import {
  preprocessPreview,
  trainMlModel,
  predictWithMlModel,
  recommendWithMlModel,
  listMlModels,
  getMlModel,
  deleteMlModel,
  getMlReportDownloadUrl,
} from "./mlApi";

const ML_TASKS = [
  { id: "regression", label: "Regression", desc: "Predict continuous numeric targets" },
  { id: "classification", label: "Classification", desc: "Predict categories & class probabilities" },
  { id: "clustering", label: "Customer Segmentation", desc: "K-Means clustering & PCA segments" },
  { id: "recommendation", label: "Recommendation Engine", desc: "Cosine similarity item matching" },
  { id: "forecasting", label: "Time-Series Forecasting", desc: "Chronological multi-step forecasting" },
  { id: "anomaly_detection", label: "Anomaly Detection", desc: "Isolation Forest & LOF outlier scan" },
];

const BUILTIN_SAMPLE_ROWS = [
  { date: "2026-01-01", segment: "Enterprise", region: "North", marketing_spend: 4200, visits: 185, conversions: 24, revenue: 18400, churn_risk: "Low" },
  { date: "2026-01-08", segment: "Consumer", region: "South", marketing_spend: 1800, visits: 110, conversions: 9, revenue: 5900, churn_risk: "High" },
  { date: "2026-01-15", segment: "Corporate", region: "East", marketing_spend: 3100, visits: 150, conversions: 17, revenue: 12900, churn_risk: "Medium" },
  { date: "2026-01-22", segment: "Enterprise", region: "West", marketing_spend: 5000, visits: 220, conversions: 31, revenue: 24200, churn_risk: "Low" },
  { date: "2026-01-29", segment: "Consumer", region: "North", marketing_spend: 1500, visits: 95, conversions: 7, revenue: 4800, churn_risk: "High" },
  { date: "2026-02-05", segment: "Corporate", region: "South", marketing_spend: 3400, visits: 162, conversions: 19, revenue: 14100, churn_risk: "Medium" },
  { date: "2026-02-12", segment: "Enterprise", region: "East", marketing_spend: 4600, visits: 205, conversions: 28, revenue: 21500, churn_risk: "Low" },
  { date: "2026-02-19", segment: "Consumer", region: "West", marketing_spend: 2100, visits: 125, conversions: 11, revenue: 7300, churn_risk: "Medium" },
  { date: "2026-02-26", segment: "Enterprise", region: "North", marketing_spend: 5400, visits: 240, conversions: 35, revenue: 27900, churn_risk: "Low" },
  { date: "2026-03-05", segment: "Consumer", region: "South", marketing_spend: 1200, visits: 80, conversions: 5, revenue: 3900, churn_risk: "High" },
  { date: "2026-03-12", segment: "Corporate", region: "East", marketing_spend: 3700, visits: 175, conversions: 21, revenue: 15800, churn_risk: "Low" },
  { date: "2026-03-19", segment: "Enterprise", region: "West", marketing_spend: 6100, visits: 268, conversions: 39, revenue: 31200, churn_risk: "Low" },
  { date: "2026-03-26", segment: "Consumer", region: "North", marketing_spend: 1950, visits: 115, conversions: 10, revenue: 6400, churn_risk: "High" },
  { date: "2026-04-02", segment: "Corporate", region: "South", marketing_spend: 3900, visits: 180, conversions: 22, revenue: 16900, churn_risk: "Medium" },
  { date: "2026-04-09", segment: "Enterprise", region: "East", marketing_spend: 12500, visits: 540, conversions: 72, revenue: 68500, churn_risk: "Low" },
];

export default function MLStudio({ activeDataset }) {
  const [taskType, setTaskType] = useState("regression");
  const [useSampleData, setUseSampleData] = useState(false);

  const [profile, setProfile] = useState(null);
  const [previewLoading, setPreviewLoading] = useState(false);

  const [targetColumn, setTargetColumn] = useState("");
  const [dateColumn, setDateColumn] = useState("");
  const [idColumn, setIdColumn] = useState("");
  const [scaling, setScaling] = useState("standard");
  const [cvFolds, setCvFolds] = useState(5);
  const [testSize, setTestSize] = useState(0.2);
  const [enableTuning, setEnableTuning] = useState(true);
  const [enableFeatureEngineering, setEnableFeatureEngineering] = useState(true);
  const [enableFeatureSelection, setEnableFeatureSelection] = useState(false);
  const [nClusters, setNClusters] = useState("");
  const [horizon, setHorizon] = useState(7);
  const [contamination, setContamination] = useState(0.1);

  const [training, setTraining] = useState(false);
  const [trainResult, setTrainResult] = useState(null);
  const [error, setError] = useState("");

  const [savedModels, setSavedModels] = useState([]);
  const [predictInputs, setPredictInputs] = useState({});
  const [predictResult, setPredictResult] = useState(null);
  const [predictLoading, setPredictLoading] = useState(false);
  const [selectedItemIndex, setSelectedItemIndex] = useState(0);

  const activeRows = useMemo(() => {
    if (useSampleData) return BUILTIN_SAMPLE_ROWS;
    const dsRows =
      activeDataset?.previewRows ||
      activeDataset?.data?.previewRows ||
      activeDataset?.data?.results?.visualization_data?.data ||
      [];
    return Array.isArray(dsRows) ? dsRows : [];
  }, [activeDataset, useSampleData]);

  const activeDatasetId = useSampleData ? null : (activeDataset?.datasetId || null);
  const activeDatasetName = useSampleData
    ? "sample_saas_revenue.csv"
    : (activeDataset?.displayName || activeDataset?.fileName || "active_dataset");

  const hasDataset = Boolean(activeDatasetId || activeRows.length > 0);

  const refreshSavedModels = async () => {
    try {
      const res = await listMlModels();
      setSavedModels(res.models || []);
    } catch {
      setSavedModels([]);
    }
  };

  useEffect(() => {
    refreshSavedModels();
  }, []);

  useEffect(() => {
    if (!hasDataset) {
      setProfile(null);
      return;
    }
    let cancelled = false;
    setPreviewLoading(true);
    setError("");

    const payload = activeDatasetId
      ? { datasetId: activeDatasetId, collectionName: activeDataset?.collectionName }
      : { rows: activeRows };

    preprocessPreview(payload)
      .then((res) => {
        if (cancelled) return;
        const prof = res.profile;
        setProfile(prof);
        const regTargets = prof?.recommended_targets?.regression || prof?.numeric_columns || [];
        const clfTargets = prof?.recommended_targets?.classification || prof?.categorical_columns || [];
        const dateCols = prof?.date_columns || [];
        const idCols = prof?.id_columns || [];

        if (taskType === "classification") {
          setTargetColumn(clfTargets[0] || regTargets[0] || "");
        } else {
          setTargetColumn(regTargets[0] || clfTargets[0] || "");
        }
        setDateColumn(dateCols[0] || "");
        setIdColumn(idCols[0] || "");
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setPreviewLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activeDatasetId, activeRows, hasDataset]);

  useEffect(() => {
    if (!profile) return;
    if (taskType === "classification") {
      const opts = profile.recommended_targets?.classification || profile.categorical_columns || [];
      if (opts.length && !opts.includes(targetColumn)) setTargetColumn(opts[0]);
    } else if (taskType === "regression" || taskType === "forecasting") {
      const opts = profile.recommended_targets?.regression || profile.numeric_columns || [];
      if (opts.length && !opts.includes(targetColumn)) setTargetColumn(opts[0]);
    }
  }, [taskType, profile]);

  useEffect(() => {
    if (!trainResult?.feature_schema) return;
    const defaults = {};
    trainResult.feature_schema.forEach((f) => {
      defaults[f.name] = f.default ?? "";
    });
    setPredictInputs(defaults);
    setPredictResult(null);
  }, [trainResult?.model_id]);

  const handleTrain = async () => {
    if (!hasDataset) {
      setError("Load a dataset or enable the built-in ML sample dataset first.");
      return;
    }
    setTraining(true);
    setError("");
    setPredictResult(null);

    try {
      const payload = {
        taskType,
        datasetName: activeDatasetName,
        ...(activeDatasetId
          ? { datasetId: activeDatasetId, collectionName: activeDataset?.collectionName }
          : { rows: activeRows }),
        targetColumn: targetColumn || undefined,
        dateColumn: dateColumn || undefined,
        idColumn: idColumn || undefined,
        scaling,
        cvFolds: Number(cvFolds),
        testSize: Number(testSize),
        enableTuning,
        enableFeatureEngineering,
        enableFeatureSelection,
        nClusters: nClusters ? Number(nClusters) : undefined,
        horizon: Number(horizon),
        contamination: Number(contamination),
      };

      const res = await trainMlModel(payload);
      setTrainResult(res);
      await refreshSavedModels();
    } catch (err) {
      setError(err.message || "Failed to train ML pipeline.");
    } finally {
      setTraining(false);
    }
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    if (!trainResult?.model_id) return;
    setPredictLoading(true);
    setError("");
    try {
      if (trainResult.task_type === "recommendation") {
        const res = await recommendWithMlModel({
          modelId: trainResult.model_id,
          itemIndex: Number(selectedItemIndex),
          topN: 5,
        });
        setPredictResult(res);
      } else {
        const formatted = {};
        (trainResult.feature_schema || []).forEach((f) => {
          const raw = predictInputs[f.name];
          formatted[f.name] = f.type === "numeric" && raw !== "" ? Number(raw) : raw;
        });
        const res = await predictWithMlModel({
          modelId: trainResult.model_id,
          records: [formatted],
          topN: Number(predictInputs.horizon || horizon || 7),
        });
        setPredictResult(res);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setPredictLoading(false);
    }
  };

  const handleLoadSavedModel = async (modelId) => {
    setError("");
    try {
      const res = await getMlModel(modelId);
      const m = res.model;
      setTrainResult({
        success: true,
        model_id: m.model_id,
        task_type: m.task_type,
        best_model: m.best_model,
        target_column: m.target_column,
        feature_columns: m.feature_columns,
        feature_schema: m.feature_schema,
        metrics: m.metrics,
        report: m.report,
        leaderboard: m.report?.leaderboard || [],
        feature_importance: m.report?.top_features || [],
        cross_validation: m.report?.cross_validation || {},
        hyperparameter_tuning: m.report?.hyperparameter_tuning || {},
        visualizations: {},
      });
      setTaskType(m.task_type);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleDeleteModel = async (modelId) => {
    try {
      await deleteMlModel(modelId);
      if (trainResult?.model_id === modelId) setTrainResult(null);
      await refreshSavedModels();
    } catch (err) {
      setError(err.message);
    }
  };

  const allColumns = profile?.column_names || [];
  const numericColumns = profile?.numeric_columns || [];
  const dateColumns = profile?.date_columns || [];

  return (
    <section className="source-panel ml-studio-root" id="ml-studio-panel">
      <style>{`
        .ml-studio-root { margin-top: 18px; }
        .ml-header-row { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }
        .ml-badge-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
        .ml-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #eef2ff; color: #4338ca; border: 1px solid #c7d2fe; }
        .ml-sample-btn { padding: 7px 13px; border-radius: 8px; border: 1px solid #cbd5e1; background: #ffffff; color: #1e293b; font-size: 12.5px; font-weight: 600; cursor: pointer; }
        .ml-sample-btn.active { background: #4f46e5; color: #ffffff; border-color: #4f46e5; }
        .ml-task-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin-bottom: 18px; }
        .ml-task-btn { text-align: left; padding: 12px; border-radius: 10px; border: 1px solid #e2e8f0; background: #f8fafc; cursor: pointer; transition: all 0.15s ease; }
        .ml-task-btn:hover { border-color: #a5b4fc; background: #eef2ff; }
        .ml-task-btn.active { border-color: #4f46e5; background: #eef2ff; box-shadow: 0 0 0 2px rgba(79,70,229,0.15); }
        .ml-task-name { font-size: 13px; font-weight: 700; color: #0f172a; margin-bottom: 3px; }
        .ml-task-desc { font-size: 11.5px; color: #64748b; }
        .ml-config-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; padding: 14px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; margin-bottom: 16px; }
        .ml-field label { display: block; font-size: 11.5px; font-weight: 700; color: #475569; margin-bottom: 5px; }
        .ml-field select, .ml-field input { width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid #cbd5e1; font-size: 13px; background: #ffffff; color: #0f172a; }
        .ml-toggles { display: flex; gap: 16px; flex-wrap: wrap; align-items: center; margin-bottom: 16px; }
        .ml-toggle { display: inline-flex; align-items: center; gap: 7px; font-size: 13px; font-weight: 600; color: #334155; cursor: pointer; }
        .ml-actions-bar { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 18px; }
        .ml-primary-btn { display: inline-flex; align-items: center; gap: 8px; padding: 10px 18px; border-radius: 10px; border: none; background: linear-gradient(135deg, #4f46e5, #6366f1); color: #ffffff; font-size: 13.5px; font-weight: 700; cursor: pointer; }
        .ml-primary-btn:disabled { opacity: 0.6; cursor: not-allowed; }
        .ml-metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 16px; }
        .ml-metric-box { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; }
        .ml-metric-label { font-size: 11px; font-weight: 700; text-transform: uppercase; color: #64748b; }
        .ml-metric-val { font-size: 18px; font-weight: 800; color: #0f172a; margin-top: 4px; }
        .ml-viz-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; margin-bottom: 18px; }
        .ml-card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px; }
        .ml-card-full { grid-column: 1 / -1; }
        .ml-card-title { margin: 0 0 4px; font-size: 14.5px; font-weight: 700; color: #0f172a; }
        .ml-card-sub { margin: 0 0 10px; font-size: 12px; color: #64748b; }
        .ml-table-scroll { overflow-x: auto; }
        .ml-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
        .ml-table th, .ml-table td { padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; white-space: nowrap; }
        .ml-table th { background: #f8fafc; font-weight: 700; color: #475569; }
        .ml-cm-table { border-collapse: collapse; font-size: 12px; width: 100%; }
        .ml-cm-table th, .ml-cm-table td { border: 1px solid #cbd5e1; padding: 8px 10px; text-align: center; }
        .ml-cm-diag { background: #dcfce7; font-weight: 700; color: #166534; }
        .ml-predict-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; margin-bottom: 12px; }
        .ml-alert-err { padding: 10px 14px; border-radius: 8px; background: #fef2f2; border: 1px solid #fecaca; color: #b91c1c; font-size: 13px; margin-bottom: 14px; display: flex; align-items: center; gap: 8px; }
        .ml-report-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; font-size: 13px; color: #1e293b; }
        .ml-saved-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 10px 12px; border: 1px solid #e2e8f0; border-radius: 8px; background: #ffffff; margin-bottom: 8px; flex-wrap: wrap; }
        @media (max-width: 640px) {
          .ml-viz-grid { grid-template-columns: 1fr; }
        }
      `}</style>

      <div className="ml-header-row">
        <div>
          <div className="source-panel-title">
            <Brain size={21} />
            ML Studio — Automated Machine Learning & Predictions
          </div>
          <div className="source-panel-description">
            Train, cross-validate, tune, persist, and run live predictions across Regression, Classification, Segmentation, Recommendations, Forecasting, and Anomaly Detection.
          </div>
        </div>
        <div className="ml-badge-row">
          <span className="ml-pill">
            <Layers size={13} />
            Source: {hasDataset ? activeDatasetName : "No Dataset Loaded"}
          </span>
          <button
            type="button"
            className={`ml-sample-btn ${useSampleData ? "active" : ""}`}
            onClick={() => setUseSampleData((prev) => !prev)}
          >
            {useSampleData ? "Using Built-In ML Dataset" : "Use Built-In ML Sample"}
          </button>
        </div>
      </div>

      {error && (
        <div className="ml-alert-err">
          <AlertTriangle size={16} />
          <span>{error}</span>
        </div>
      )}

      {/* Task Selector */}
      <div className="ml-task-grid">
        {ML_TASKS.map((t) => (
          <button
            key={t.id}
            type="button"
            className={`ml-task-btn ${taskType === t.id ? "active" : ""}`}
            onClick={() => setTaskType(t.id)}
          >
            <div className="ml-task-name">{t.label}</div>
            <div className="ml-task-desc">{t.desc}</div>
          </button>
        ))}
      </div>

      {/* Preprocessing & Hyperparameter Config */}
      <div className="ml-config-grid">
        {(taskType === "regression" || taskType === "classification" || taskType === "forecasting") && (
          <div className="ml-field">
            <label>Target Column</label>
            <select value={targetColumn} onChange={(e) => setTargetColumn(e.target.value)}>
              {allColumns.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>
        )}

        {taskType === "forecasting" && (
          <div className="ml-field">
            <label>Date / Time Column</label>
            <select value={dateColumn} onChange={(e) => setDateColumn(e.target.value)}>
              {(dateColumns.length ? dateColumns : allColumns).map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>
        )}

        {taskType === "recommendation" && (
          <div className="ml-field">
            <label>Item / Entity ID Column</label>
            <select value={idColumn} onChange={(e) => setIdColumn(e.target.value)}>
              <option value="">Auto (Row Index)</option>
              {allColumns.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>
        )}

        {taskType === "clustering" && (
          <div className="ml-field">
            <label>Clusters (blank = Auto Silhouette)</label>
            <input
              type="number"
              min="2"
              max="10"
              placeholder="Auto"
              value={nClusters}
              onChange={(e) => setNClusters(e.target.value)}
            />
          </div>
        )}

        {taskType === "forecasting" && (
          <div className="ml-field">
            <label>Forecast Horizon (Steps)</label>
            <input
              type="number"
              min="1"
              max="60"
              value={horizon}
              onChange={(e) => setHorizon(e.target.value)}
            />
          </div>
        )}

        {taskType === "anomaly_detection" && (
          <div className="ml-field">
            <label>Expected Contamination (0.01 - 0.35)</label>
            <input
              type="number"
              step="0.01"
              min="0.01"
              max="0.35"
              value={contamination}
              onChange={(e) => setContamination(e.target.value)}
            />
          </div>
        )}

        <div className="ml-field">
          <label>Feature Scaling</label>
          <select value={scaling} onChange={(e) => setScaling(e.target.value)}>
            <option value="standard">StandardScaler</option>
            <option value="robust">RobustScaler (Outlier Safe)</option>
          </select>
        </div>

        {(taskType === "regression" || taskType === "classification") && (
          <>
            <div className="ml-field">
              <label>Test Split Ratio</label>
              <select value={testSize} onChange={(e) => setTestSize(Number(e.target.value))}>
                <option value={0.15}>15% Holdout</option>
                <option value={0.2}>20% Holdout</option>
                <option value={0.25}>25% Holdout</option>
                <option value={0.3}>30% Holdout</option>
              </select>
            </div>
            <div className="ml-field">
              <label>Cross-Validation Folds</label>
              <select value={cvFolds} onChange={(e) => setCvFolds(Number(e.target.value))}>
                <option value={3}>3-Fold CV</option>
                <option value={5}>5-Fold CV</option>
              </select>
            </div>
          </>
        )}
      </div>

      <div className="ml-toggles">
        <label className="ml-toggle">
          <input
            type="checkbox"
            checked={enableFeatureEngineering}
            onChange={(e) => setEnableFeatureEngineering(e.target.checked)}
          />
          <span>Feature Engineering (Dates, Ratios, Missing Indicators)</span>
        </label>

        {(taskType === "regression" || taskType === "classification") && (
          <>
            <label className="ml-toggle">
              <input
                type="checkbox"
                checked={enableFeatureSelection}
                onChange={(e) => setEnableFeatureSelection(e.target.checked)}
              />
              <span>SelectKBest Feature Selection</span>
            </label>
            <label className="ml-toggle">
              <input
                type="checkbox"
                checked={enableTuning}
                onChange={(e) => setEnableTuning(e.target.checked)}
              />
              <span>Hyperparameter Tuning (RandomizedSearchCV)</span>
            </label>
          </>
        )}
      </div>

      <div className="ml-actions-bar">
        <button
          type="button"
          className="ml-primary-btn"
          onClick={handleTrain}
          disabled={training || previewLoading || !hasDataset}
        >
          {training ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
          <span>{training ? "Training & Evaluating Pipeline..." : "Train & Evaluate Model"}</span>
        </button>

        {profile && (
          <span style={{ fontSize: 12.5, color: "#475569" }}>
            {profile.rows} rows · {numericColumns.length} numeric · {profile.categorical_columns?.length || 0} categorical · {profile.total_missing} missing cells
          </span>
        )}
      </div>

      {/* Trained Model Results */}
      {trainResult && (
        <div>
          <div className="ml-metrics-grid">
            <div className="ml-metric-box">
              <div className="ml-metric-label">Best Model</div>
              <div className="ml-metric-val" style={{ fontSize: 14 }}>{trainResult.best_model}</div>
            </div>
            {Object.entries(trainResult.metrics || {}).map(([k, v]) => (
              <div className="ml-metric-box" key={k}>
                <div className="ml-metric-label">{k.replace(/_/g, " ")}</div>
                <div className="ml-metric-val">{v === null || v === undefined ? "N/A" : String(v)}</div>
              </div>
            ))}
            {trainResult.cross_validation?.enabled && (
              <div className="ml-metric-box">
                <div className="ml-metric-label">{trainResult.cross_validation.strategy} ({trainResult.cross_validation.metric})</div>
                <div className="ml-metric-val">
                  {trainResult.cross_validation.mean_score ?? "N/A"}
                  {trainResult.cross_validation.std_score !== null && trainResult.cross_validation.std_score !== undefined
                    ? ` ± ${trainResult.cross_validation.std_score}`
                    : ""}
                </div>
              </div>
            )}
          </div>

          <MLVisualizations result={trainResult} />

          {/* Customer Segmentation Profiles */}
          {Array.isArray(trainResult.cluster_profiles) && trainResult.cluster_profiles.length > 0 && (
            <div className="ml-card" style={{ marginBottom: 16 }}>
              <h4 className="ml-card-title">Customer Segment Profiles</h4>
              <div className="ml-table-scroll">
                <table className="ml-table">
                  <thead>
                    <tr>
                      <th>Segment</th>
                      <th>Size</th>
                      <th>Share</th>
                      <th>Feature Means</th>
                    </tr>
                  </thead>
                  <tbody>
                    {trainResult.cluster_profiles.map((seg) => (
                      <tr key={seg.cluster}>
                        <td><strong>{seg.segment}</strong></td>
                        <td>{seg.size}</td>
                        <td>{seg.share_pct}%</td>
                        <td>{Object.entries(seg.feature_means || {}).map(([k, v]) => `${k}: ${v}`).join(" | ")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Flagged Anomalies */}
          {Array.isArray(trainResult.flagged_records) && trainResult.flagged_records.length > 0 && (
            <div className="ml-card" style={{ marginBottom: 16 }}>
              <h4 className="ml-card-title">Flagged Anomalous Records ({trainResult.flagged_records.length})</h4>
              <div className="ml-table-scroll">
                <table className="ml-table">
                  <thead>
                    <tr>
                      <th>Row #</th>
                      <th>Score</th>
                      <th>LOF</th>
                      <th>Z-Score</th>
                      <th>Record Summary</th>
                    </tr>
                  </thead>
                  <tbody>
                    {trainResult.flagged_records.slice(0, 10).map((item) => (
                      <tr key={item.row_index}>
                        <td>{item.row_index}</td>
                        <td><strong>{item.anomaly_score}</strong></td>
                        <td>{item.lof_flagged ? "Flagged" : "OK"}</td>
                        <td>{item.zscore_flagged ? "Flagged" : "OK"}</td>
                        <td>{JSON.stringify(item.record).slice(0, 120)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Leaderboard */}
          {Array.isArray(trainResult.leaderboard) && trainResult.leaderboard.length > 0 && (
            <div className="ml-card" style={{ marginBottom: 16 }}>
              <h4 className="ml-card-title">Model Evaluation Leaderboard</h4>
              <div className="ml-table-scroll">
                <table className="ml-table">
                  <thead>
                    <tr>
                      {Object.keys(trainResult.leaderboard[0]).map((col) => (
                        <th key={col}>{col.replace(/_/g, " ")}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {trainResult.leaderboard.map((row, idx) => (
                      <tr key={idx}>
                        {Object.keys(trainResult.leaderboard[0]).map((col) => (
                          <td key={col}>{row[col] === null || row[col] === undefined ? "-" : String(row[col])}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Live Prediction / Recommendation Playground */}
          <div className="ml-card" style={{ marginBottom: 16 }}>
            <h4 className="ml-card-title">
              <Target size={15} style={{ verticalAlign: "middle", marginRight: 6 }} />
              Live Prediction & Inference API Playground
            </h4>
            <p className="ml-card-sub">
              Model ID: <code>{trainResult.model_id}</code> (persisted on disk for instant predictions)
            </p>

            <form onSubmit={handlePredict}>
              {trainResult.task_type === "recommendation" ? (
                <div className="ml-predict-grid">
                  <div className="ml-field">
                    <label>Select Seed Item for Recommendations</label>
                    <select
                      value={selectedItemIndex}
                      onChange={(e) => setSelectedItemIndex(Number(e.target.value))}
                    >
                      {(trainResult.catalog_preview || []).map((item) => (
                        <option key={item.item_index} value={item.item_index}>
                          #{item.item_index + 1}: {item.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              ) : (
                <div className="ml-predict-grid">
                  {(trainResult.feature_schema || []).map((feat) => (
                    <div className="ml-field" key={feat.name}>
                      <label>{feat.name}</label>
                      {feat.type === "categorical" && Array.isArray(feat.options) && feat.options.length > 0 ? (
                        <select
                          value={predictInputs[feat.name] ?? ""}
                          onChange={(e) =>
                            setPredictInputs((prev) => ({ ...prev, [feat.name]: e.target.value }))
                          }
                        >
                          {feat.options.map((opt) => (
                            <option key={opt} value={opt}>{opt}</option>
                          ))}
                        </select>
                      ) : (
                        <input
                          type={feat.type === "numeric" ? "number" : "text"}
                          step="any"
                          value={predictInputs[feat.name] ?? ""}
                          onChange={(e) =>
                            setPredictInputs((prev) => ({ ...prev, [feat.name]: e.target.value }))
                          }
                        />
                      )}
                    </div>
                  ))}
                </div>
              )}

              <button type="submit" className="ml-primary-btn" disabled={predictLoading}>
                <Sparkles size={15} />
                <span>{predictLoading ? "Predicting..." : "Run Live Inference"}</span>
              </button>
            </form>

            {predictResult && (
              <div className="ml-report-box" style={{ marginTop: 12 }}>
                <strong>Inference Output:</strong>
                <pre style={{ margin: "8px 0 0", whiteSpace: "pre-wrap", fontSize: 12.5 }}>
                  {JSON.stringify(
                    predictResult.predictions || predictResult.recommendations || predictResult.forecasts,
                    null,
                    2
                  )}
                </pre>
              </div>
            )}
          </div>

          {/* Automated ML Report */}
          {trainResult.report && (
            <div className="ml-card" style={{ marginBottom: 16 }}>
              <div className="ml-header-row" style={{ marginBottom: 8 }}>
                <h4 className="ml-card-title">
                  <FileText size={15} style={{ verticalAlign: "middle", marginRight: 6 }} />
                  Automated ML Report
                </h4>
                <div className="ml-badge-row">
                  <a
                    className="ml-sample-btn"
                    href={getMlReportDownloadUrl(trainResult.model_id, "markdown")}
                    target="_blank"
                    rel="noreferrer"
                    style={{ textDecoration: "none" }}
                  >
                    <Download size={13} style={{ verticalAlign: "middle", marginRight: 4 }} />
                    Export Markdown
                  </a>
                  <a
                    className="ml-sample-btn"
                    href={getMlReportDownloadUrl(trainResult.model_id, "json")}
                    target="_blank"
                    rel="noreferrer"
                    style={{ textDecoration: "none" }}
                  >
                    <Download size={13} style={{ verticalAlign: "middle", marginRight: 4 }} />
                    Export JSON
                  </a>
                </div>
              </div>
              <div className="ml-report-box">
                <p style={{ marginTop: 0 }}><strong>Executive Summary:</strong> {trainResult.report.executive_summary}</p>
                <ul style={{ marginBottom: 0, paddingLeft: 18 }}>
                  {(trainResult.report.recommendations || []).map((rec, i) => (
                    <li key={i}>{rec}</li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Persisted Model Registry */}
      {savedModels.length > 0 && (
        <div className="ml-card">
          <h4 className="ml-card-title">
            <Activity size={15} style={{ verticalAlign: "middle", marginRight: 6 }} />
            Saved ML Models Registry ({savedModels.length})
          </h4>
          {savedModels.slice(0, 8).map((m) => (
            <div className="ml-saved-row" key={m.model_id}>
              <div>
                <strong>{m.best_model}</strong> · <span>{m.task_type}</span> · <code>{m.model_id}</code>
                <div style={{ fontSize: 11.5, color: "#64748b" }}>
                  Dataset: {m.dataset_name} {m.target_column ? `| Target: ${m.target_column}` : ""}
                </div>
              </div>
              <div className="ml-badge-row">
                <button
                  type="button"
                  className="ml-sample-btn"
                  onClick={() => handleLoadSavedModel(m.model_id)}
                >
                  Load & Predict
                </button>
                <button
                  type="button"
                  className="ml-sample-btn"
                  onClick={() => handleDeleteModel(m.model_id)}
                  title="Delete saved model"
                >
                  <Trash2 size={13} />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
