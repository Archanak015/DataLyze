import React, { useEffect, useMemo, useState } from "react";
import {
  Cpu,
  Play,
  Sparkles,
  Download,
  Trash2,
  AlertTriangle,
  Loader2,
  Layers,
  Target,
  Activity,
  Image as ImageIcon,
  MessageSquare,
} from "lucide-react";
import DLVisualizations from "./DLVisualizations";
import {
  trainDlModel,
  predictDlModel,
  analyzeSentimentBatch,
  extractTransformerFeatures,
  listDlModels,
  getDlModel,
  deleteDlModel,
  getDlModelDownloadUrl,
} from "./dlApi";

const DL_TASKS = [
  { id: "nn_regression", label: "Neural Net Regression", desc: "PyTorch MLP for continuous targets" },
  { id: "nn_classification", label: "Neural Net Classification", desc: "PyTorch MLP for multi-class labels" },
  { id: "text_classification", label: "Text Classification", desc: "Tokenization + BiGRU Embeddings" },
  { id: "sentiment_analysis", label: "Sentiment Analysis", desc: "Binary / multi-class sentiment + batch" },
  { id: "image_classification", label: "Vision CNN / ResNet", desc: "TorchVision CNN & Transfer Learning" },
  { id: "transformer_classification", label: "Transformers (HF)", desc: "Fine-tuning & Feature Extraction" },
];

const SAMPLE_TABULAR_ROWS = [
  { region: "North", spend: 4200, visits: 185, conversions: 24, revenue: 18400, tier: "Enterprise" },
  { region: "South", spend: 1800, visits: 110, conversions: 9, revenue: 5900, tier: "Standard" },
  { region: "East", spend: 3100, visits: 150, conversions: 17, revenue: 12900, tier: "Growth" },
  { region: "West", spend: 5000, visits: 220, conversions: 31, revenue: 24200, tier: "Enterprise" },
  { region: "North", spend: 1500, visits: 95, conversions: 7, revenue: 4800, tier: "Standard" },
  { region: "South", spend: 3400, visits: 162, conversions: 19, revenue: 14100, tier: "Growth" },
  { region: "East", spend: 4600, visits: 205, conversions: 28, revenue: 21500, tier: "Enterprise" },
  { region: "West", spend: 2100, visits: 125, conversions: 11, revenue: 7300, tier: "Standard" },
  { region: "North", spend: 5400, visits: 240, conversions: 35, revenue: 27900, tier: "Enterprise" },
  { region: "South", spend: 1200, visits: 80, conversions: 5, revenue: 3900, tier: "Standard" },
  { region: "East", spend: 3700, visits: 175, conversions: 21, revenue: 15800, tier: "Growth" },
  { region: "West", spend: 6100, visits: 268, conversions: 39, revenue: 31200, tier: "Enterprise" },
  { region: "North", spend: 2750, visits: 140, conversions: 15, revenue: 10900, tier: "Growth" },
  { region: "South", spend: 3900, visits: 180, conversions: 22, revenue: 16900, tier: "Growth" },
  { region: "East", spend: 5800, visits: 255, conversions: 36, revenue: 29400, tier: "Enterprise" },
  { region: "West", spend: 1400, visits: 90, conversions: 6, revenue: 4400, tier: "Standard" },
];

const SAMPLE_NLP_ROWS = [
  { review: "Excellent product quality, fast shipping and reliable dashboard!", category: "Praise", sentiment: "Positive" },
  { review: "Terrible crash on startup, completely broken export module.", category: "Bug", sentiment: "Negative" },
  { review: "Amazing analytics speed and super clean charts!", category: "Praise", sentiment: "Positive" },
  { review: "Very slow loading and poor error handling during login.", category: "Performance", sentiment: "Negative" },
  { review: "Works as expected for basic daily CSV checks.", category: "General", sentiment: "Neutral" },
  { review: "Loved the new neural network predictions and helpful insights!", category: "Praise", sentiment: "Positive" },
  { review: "Worst customer support experience, refund still delayed.", category: "Billing", sentiment: "Negative" },
  { review: "Standard interface, acceptable performance on small files.", category: "General", sentiment: "Neutral" },
  { review: "Fantastic visualization studio, outstanding accuracy!", category: "Praise", sentiment: "Positive" },
  { review: "App keeps throwing errors when parsing large files, awful.", category: "Bug", sentiment: "Negative" },
  { review: "Neutral update with minor layout adjustments.", category: "General", sentiment: "Neutral" },
  { review: "Best BI tool our team has adopted this year, highly recommend!", category: "Praise", sentiment: "Positive" },
  { review: "Disappointed with slow SQL execution and frequent timeouts.", category: "Performance", sentiment: "Negative" },
  { review: "Documentation covers the endpoints adequately.", category: "General", sentiment: "Neutral" },
  { review: "Superb dark mode design and fast inference results.", category: "Praise", sentiment: "Positive" },
  { review: "Useless broken button in mobile view, very frustrating.", category: "Bug", sentiment: "Negative" },
];

export default function DLStudio({ activeDataset }) {
  const [taskType, setTaskType] = useState("nn_regression");
  const [useBuiltinSample, setUseBuiltinSample] = useState(true);

  const [targetColumn, setTargetColumn] = useState("revenue");
  const [textColumn, setTextColumn] = useState("review");

  // Neural Net & Training Hyperparameters
  const [hiddenLayersText, setHiddenLayersText] = useState("64,32");
  const [activation, setActivation] = useState("relu");
  const [dropout, setDropout] = useState(0.2);
  const [useBatchNorm, setUseBatchNorm] = useState(true);
  const [learningRate, setLearningRate] = useState(0.005);
  const [epochs, setEpochs] = useState(25);
  const [batchSize, setBatchSize] = useState(8);
  const [patience, setPatience] = useState(6);
  const [lrScheduler, setLrScheduler] = useState("reduce_on_plateau");

  // Vision & Transformer options
  const [visionArch, setVisionArch] = useState("simple_cnn");
  const [visionAugment, setVisionAugment] = useState(true);
  const [visionPretrained, setVisionPretrained] = useState(false);
  const [hfModelName, setHfModelName] = useState("local-distilbert");

  const [training, setTraining] = useState(false);
  const [trainResult, setTrainResult] = useState(null);
  const [error, setError] = useState("");

  // Saved Models Registry
  const [savedModels, setSavedModels] = useState([]);

  // Prediction & NLP tools state
  const [predictInputs, setPredictInputs] = useState({});
  const [predictImageB64, setPredictImageB64] = useState("");
  const [predictResult, setPredictResult] = useState(null);
  const [predictLoading, setPredictLoading] = useState(false);

  // Batch Sentiment & Transformer Feature Extraction
  const [batchTextInput, setBatchTextInput] = useState(
    "Excellent accuracy and super fast analytics!\nTerrible crash when uploading damaged files.\nThe report covers standard quarterly metrics."
  );
  const [sentimentMode, setSentimentMode] = useState("multiclass");
  const [nlpToolResult, setNlpToolResult] = useState(null);
  const [nlpToolLoading, setNlpToolLoading] = useState(false);

  const isNlpTask =
    taskType === "text_classification" ||
    taskType === "sentiment_analysis" ||
    taskType === "transformer_classification";

  const activeRows = useMemo(() => {
    if (useBuiltinSample) {
      return isNlpTask ? SAMPLE_NLP_ROWS : SAMPLE_TABULAR_ROWS;
    }
    const dsRows =
      activeDataset?.previewRows ||
      activeDataset?.data?.previewRows ||
      activeDataset?.data?.results?.visualization_data?.data ||
      [];
    return Array.isArray(dsRows) ? dsRows : [];
  }, [activeDataset, useBuiltinSample, isNlpTask]);

  const activeDatasetId = useBuiltinSample ? null : (activeDataset?.datasetId || null);
  const activeDatasetName = useBuiltinSample
    ? (isNlpTask ? "sample_nlp_reviews.csv" : "sample_tabular_dl.csv")
    : (activeDataset?.displayName || activeDataset?.fileName || "active_dataset");

  const columns = useMemo(() => {
    if (activeRows.length > 0) return Object.keys(activeRows[0]);
    return activeDataset?.metadata?.column_names || [];
  }, [activeRows, activeDataset]);

  useEffect(() => {
    if (columns.length === 0) return;
    if (taskType === "nn_regression") {
      setTargetColumn(columns.includes("revenue") ? "revenue" : columns[columns.length - 1]);
    } else if (taskType === "nn_classification") {
      setTargetColumn(columns.includes("tier") ? "tier" : columns[columns.length - 1]);
    } else if (taskType === "sentiment_analysis") {
      setTextColumn(columns.includes("review") ? "review" : columns[0]);
      setTargetColumn(columns.includes("sentiment") ? "sentiment" : columns[columns.length - 1]);
    } else if (taskType === "text_classification" || taskType === "transformer_classification") {
      setTextColumn(columns.includes("review") ? "review" : columns[0]);
      setTargetColumn(columns.includes("category") ? "category" : columns[columns.length - 1]);
    }
  }, [taskType, columns]);

  const refreshModels = async () => {
    try {
      const res = await listDlModels();
      setSavedModels(res.models || []);
    } catch {
      setSavedModels([]);
    }
  };

  useEffect(() => {
    refreshModels();
  }, []);

  useEffect(() => {
    if (!trainResult) return;
    const defaults = {};
    (trainResult.feature_schema || []).forEach((f) => {
      defaults[f.name] = f.default ?? "";
    });
    setPredictInputs(defaults);
    if (trainResult.sample_image_base64) {
      setPredictImageB64(`data:image/png;base64,${trainResult.sample_image_base64}`);
    }
    setPredictResult(null);
  }, [trainResult?.model_id]);

  const handleTrain = async () => {
    setTraining(true);
    setError("");
    setPredictResult(null);
    try {
      const hiddenLayers = hiddenLayersText
        .split(",")
        .map((n) => parseInt(n.trim(), 10))
        .filter((n) => !Number.isNaN(n) && n >= 4);

      const payload = {
        taskType,
        datasetName: taskType === "image_classification" ? "vision_shapes" : activeDatasetName,
        ...(taskType !== "image_classification"
          ? (activeDatasetId
              ? { datasetId: activeDatasetId, collectionName: activeDataset?.collectionName }
              : { rows: activeRows })
          : {}),
        targetColumn,
        textColumn,
        hiddenLayers: hiddenLayers.length ? hiddenLayers : [64, 32],
        activation,
        dropout: Number(dropout),
        useBatchNorm,
        learningRate: Number(learningRate),
        epochs: Number(epochs),
        batchSize: Number(batchSize),
        patience: Number(patience),
        lrScheduler,
        architecture: visionArch,
        augment: visionAugment,
        pretrained: visionPretrained,
        modelName: hfModelName,
      };

      const res = await trainDlModel(payload);
      setTrainResult(res);
      await refreshModels();
    } catch (err) {
      setError(err.message || "Deep Learning training failed.");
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
      if (trainResult.module === "vision_cnn") {
        const res = await predictDlModel({
          modelId: trainResult.model_id,
          imageBase64: predictImageB64,
        });
        setPredictResult(res);
      } else if (trainResult.module === "text_nlp" || trainResult.module === "transformers_hub") {
        const col = trainResult.text_column || "text";
        const val = predictInputs[col] || Object.values(predictInputs)[0] || "";
        const res = await predictDlModel({
          modelId: trainResult.model_id,
          texts: [String(val)],
        });
        setPredictResult(res);
      } else {
        const formatted = {};
        (trainResult.feature_schema || []).forEach((f) => {
          const raw = predictInputs[f.name];
          formatted[f.name] = f.type === "numeric" && raw !== "" ? Number(raw) : raw;
        });
        const res = await predictDlModel({
          modelId: trainResult.model_id,
          records: [formatted],
        });
        setPredictResult(res);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setPredictLoading(false);
    }
  };

  const handleImageFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") setPredictImageB64(reader.result);
    };
    reader.readAsDataURL(file);
  };

  const handleBatchSentiment = async () => {
    setNlpToolLoading(true);
    setError("");
    try {
      const texts = batchTextInput.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      const res = await analyzeSentimentBatch({ texts, mode: sentimentMode });
      setNlpToolResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setNlpToolLoading(false);
    }
  };

  const handleExtractFeatures = async () => {
    setNlpToolLoading(true);
    setError("");
    try {
      const texts = batchTextInput.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      const res = await extractTransformerFeatures({ texts, modelName: hfModelName });
      setNlpToolResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setNlpToolLoading(false);
    }
  };

  const handleLoadModel = async (modelId) => {
    setError("");
    try {
      const res = await getDlModel(modelId);
      const m = res.model;
      setTrainResult({
        success: true,
        model_id: m.model_id,
        version: m.version_label,
        module: m.module,
        task_type: m.task_type,
        architecture: m.architecture,
        text_column: m.text_column,
        target_column: m.target_column,
        feature_schema: m.feature_schema,
        metrics: m.metrics,
        training_summary: m.training_summary,
        history: m.history || [],
        visualizations: { training_curves: m.history || [] },
      });
    } catch (err) {
      setError(err.message);
    }
  };

  const handleDeleteModel = async (modelId) => {
    try {
      await deleteDlModel(modelId);
      if (trainResult?.model_id === modelId) setTrainResult(null);
      await refreshModels();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <section className="source-panel dl-studio-root" id="dl-studio-panel">
      <style>{`
        .dl-studio-root { margin-top: 18px; }
        .dl-header-row { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }
        .dl-badge-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
        .dl-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #ecfeff; color: #0e7490; border: 1px solid #a5f3fc; }
        .dl-btn-sec { padding: 7px 13px; border-radius: 8px; border: 1px solid #cbd5e1; background: #ffffff; color: #1e293b; font-size: 12.5px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
        .dl-btn-sec.active { background: #0f766e; color: #ffffff; border-color: #0f766e; }
        .dl-task-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin-bottom: 18px; }
        .dl-task-btn { text-align: left; padding: 12px; border-radius: 10px; border: 1px solid #e2e8f0; background: #f8fafc; cursor: pointer; transition: all 0.15s ease; }
        .dl-task-btn:hover { border-color: #67e8f9; background: #ecfeff; }
        .dl-task-btn.active { border-color: #0891b2; background: #ecfeff; box-shadow: 0 0 0 2px rgba(8,145,178,0.16); }
        .dl-task-name { font-size: 13px; font-weight: 700; color: #0f172a; margin-bottom: 3px; }
        .dl-task-desc { font-size: 11.5px; color: #64748b; }
        .dl-config-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; padding: 14px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; margin-bottom: 16px; }
        .dl-field label { display: block; font-size: 11.5px; font-weight: 700; color: #475569; margin-bottom: 5px; }
        .dl-field select, .dl-field input, .dl-field textarea { width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid #cbd5e1; font-size: 13px; background: #ffffff; color: #0f172a; font-family: inherit; }
        .dl-toggles { display: flex; gap: 16px; flex-wrap: wrap; align-items: center; margin-bottom: 16px; }
        .dl-toggle { display: inline-flex; align-items: center; gap: 7px; font-size: 13px; font-weight: 600; color: #334155; cursor: pointer; }
        .dl-primary-btn { display: inline-flex; align-items: center; gap: 8px; padding: 10px 18px; border-radius: 10px; border: none; background: linear-gradient(135deg, #0e7490, #4f46e5); color: #ffffff; font-size: 13.5px; font-weight: 700; cursor: pointer; }
        .dl-primary-btn:disabled { opacity: 0.6; cursor: not-allowed; }
        .dl-metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin: 16px 0; }
        .dl-metric-box { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; }
        .dl-metric-label { font-size: 11px; font-weight: 700; text-transform: uppercase; color: #64748b; }
        .dl-metric-val { font-size: 17px; font-weight: 800; color: #0f172a; margin-top: 4px; }
        .dl-viz-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 14px; margin-bottom: 18px; }
        .dl-card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px; margin-bottom: 14px; }
        .dl-card-title { margin: 0 0 4px; font-size: 14.5px; font-weight: 700; color: #0f172a; }
        .dl-card-sub { margin: 0 0 10px; font-size: 12px; color: #64748b; }
        .dl-table-scroll { overflow-x: auto; }
        .dl-cm-table { border-collapse: collapse; font-size: 12px; width: 100%; }
        .dl-cm-table th, .dl-cm-table td { border: 1px solid #cbd5e1; padding: 8px 10px; text-align: center; }
        .dl-cm-diag { background: #cffafe; font-weight: 700; color: #155e75; }
        .dl-alert-err { padding: 10px 14px; border-radius: 8px; background: #fef2f2; border: 1px solid #fecaca; color: #b91c1c; font-size: 13px; margin-bottom: 14px; display: flex; align-items: center; gap: 8px; }
        .dl-output-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px; margin-top: 12px; font-size: 12.5px; }
        .dl-saved-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 10px 12px; border: 1px solid #e2e8f0; border-radius: 8px; background: #ffffff; margin-bottom: 8px; flex-wrap: wrap; }
        @media (max-width: 640px) {
          .dl-viz-grid { grid-template-columns: 1fr; }
        }
      `}</style>

      <div className="dl-header-row">
        <div>
          <div className="source-panel-title">
            <Cpu size={21} />
            Deep Learning Studio — PyTorch, TorchVision & Transformers
          </div>
          <div className="source-panel-description">
            Train neural networks, BiGRU text classifiers, sentiment analyzers, CNN/ResNet vision classifiers, and Hugging Face Transformers with early stopping, loss/accuracy/ROC/PR curves, and versioned checkpoints.
          </div>
        </div>
        <div className="dl-badge-row">
          <span className="dl-pill">
            <Layers size={13} />
            Source: {taskType === "image_classification" ? "TorchVision ImageFolder / Shapes" : activeDatasetName}
          </span>
          {taskType !== "image_classification" && (
            <button
              type="button"
              className={`dl-btn-sec ${useBuiltinSample ? "active" : ""}`}
              onClick={() => setUseBuiltinSample((prev) => !prev)}
            >
              {useBuiltinSample ? "Using Built-In DL Dataset" : "Use Active Uploaded Dataset"}
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="dl-alert-err">
          <AlertTriangle size={16} />
          <span>{error}</span>
        </div>
      )}

      {/* Task Selector */}
      <div className="dl-task-grid">
        {DL_TASKS.map((t) => (
          <button
            key={t.id}
            type="button"
            className={`dl-task-btn ${taskType === t.id ? "active" : ""}`}
            onClick={() => setTaskType(t.id)}
          >
            <div className="dl-task-name">{t.label}</div>
            <div className="dl-task-desc">{t.desc}</div>
          </button>
        ))}
      </div>

      {/* Hyperparameter & Architecture Controls */}
      <div className="dl-config-grid">
        {taskType !== "image_classification" && (
          <div className="dl-field">
            <label>Target Column</label>
            <select value={targetColumn} onChange={(e) => setTargetColumn(e.target.value)}>
              {columns.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>
        )}

        {isNlpTask && (
          <div className="dl-field">
            <label>Text Column</label>
            <select value={textColumn} onChange={(e) => setTextColumn(e.target.value)}>
              {columns.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>
        )}

        {(taskType === "nn_regression" || taskType === "nn_classification") && (
          <>
            <div className="dl-field">
              <label>Hidden Layers (comma-separated)</label>
              <input value={hiddenLayersText} onChange={(e) => setHiddenLayersText(e.target.value)} />
            </div>
            <div className="dl-field">
              <label>Activation</label>
              <select value={activation} onChange={(e) => setActivation(e.target.value)}>
                <option value="relu">ReLU</option>
                <option value="gelu">GELU</option>
                <option value="silu">SiLU</option>
                <option value="tanh">Tanh</option>
              </select>
            </div>
            <div className="dl-field">
              <label>LR Scheduler</label>
              <select value={lrScheduler} onChange={(e) => setLrScheduler(e.target.value)}>
                <option value="reduce_on_plateau">ReduceLROnPlateau</option>
                <option value="cosine">CosineAnnealingLR</option>
              </select>
            </div>
          </>
        )}

        {taskType === "image_classification" && (
          <div className="dl-field">
            <label>Vision Architecture</label>
            <select value={visionArch} onChange={(e) => setVisionArch(e.target.value)}>
              <option value="simple_cnn">Custom SimpleConvNet (CNN)</option>
              <option value="resnet18">ResNet-18 (Transfer Learning)</option>
              <option value="mobilenet_v3_small">MobileNetV3-Small</option>
            </select>
          </div>
        )}

        {taskType === "transformer_classification" && (
          <div className="dl-field">
            <label>Transformer Backbone</label>
            <input value={hfModelName} onChange={(e) => setHfModelName(e.target.value)} />
          </div>
        )}

        <div className="dl-field">
          <label>Epochs</label>
          <input type="number" min="2" max="150" value={epochs} onChange={(e) => setEpochs(e.target.value)} />
        </div>
        <div className="dl-field">
          <label>Learning Rate</label>
          <input type="number" step="0.0005" value={learningRate} onChange={(e) => setLearningRate(e.target.value)} />
        </div>
        <div className="dl-field">
          <label>Batch Size</label>
          <input type="number" min="2" max="128" value={batchSize} onChange={(e) => setBatchSize(e.target.value)} />
        </div>
        <div className="dl-field">
          <label>Early Stopping Patience</label>
          <input type="number" min="2" max="30" value={patience} onChange={(e) => setPatience(e.target.value)} />
        </div>
        {taskType !== "image_classification" && taskType !== "transformer_classification" && (
          <div className="dl-field">
            <label>Dropout</label>
            <input type="number" step="0.05" min="0" max="0.6" value={dropout} onChange={(e) => setDropout(e.target.value)} />
          </div>
        )}
      </div>

      <div className="dl-toggles">
        {(taskType === "nn_regression" || taskType === "nn_classification") && (
          <label className="dl-toggle">
            <input type="checkbox" checked={useBatchNorm} onChange={(e) => setUseBatchNorm(e.target.checked)} />
            <span>Batch Normalization</span>
          </label>
        )}
        {taskType === "image_classification" && (
          <>
            <label className="dl-toggle">
              <input type="checkbox" checked={visionAugment} onChange={(e) => setVisionAugment(e.target.checked)} />
              <span>Data Augmentation (Flip, Rotation, ColorJitter)</span>
            </label>
            <label className="dl-toggle">
              <input type="checkbox" checked={visionPretrained} onChange={(e) => setVisionPretrained(e.target.checked)} />
              <span>Use Pretrained Weights (Online)</span>
            </label>
          </>
        )}
      </div>

      <button type="button" className="dl-primary-btn" onClick={handleTrain} disabled={training}>
        {training ? <Loader2 size={16} /> : <Play size={16} />}
        <span>{training ? "Training PyTorch Model..." : "Train Deep Learning Model"}</span>
      </button>

      {/* Training Results & Curves */}
      {trainResult && (
        <div>
          <div className="dl-metrics-grid">
            <div className="dl-metric-box">
              <div className="dl-metric-label">Architecture / Version</div>
              <div className="dl-metric-val" style={{ fontSize: 13 }}>
                {trainResult.architecture} ({trainResult.version || "v1"})
              </div>
            </div>
            <div className="dl-metric-box">
              <div className="dl-metric-label">Epochs / Best</div>
              <div className="dl-metric-val">
                {trainResult.training_summary?.epochs_ran ?? "-"} (best #{trainResult.training_summary?.best_epoch ?? "-"})
              </div>
            </div>
            {Object.entries(trainResult.metrics || {}).map(([k, v]) => (
              <div className="dl-metric-box" key={k}>
                <div className="dl-metric-label">{k.replace(/_/g, " ")}</div>
                <div className="dl-metric-val">{v === null || v === undefined ? "N/A" : String(v)}</div>
              </div>
            ))}
          </div>

          <DLVisualizations result={trainResult} />

          {/* Prediction Interface */}
          <div className="dl-card">
            <h4 className="dl-card-title">
              <Target size={15} style={{ verticalAlign: "middle", marginRight: 6 }} />
              Deep Learning Inference Interface
            </h4>
            <p className="dl-card-sub">
              Checkpoint: <code>{trainResult.model_id}</code> ({trainResult.version || "v1"})
            </p>

            <form onSubmit={handlePredict}>
              {trainResult.module === "vision_cnn" ? (
                <div style={{ display: "flex", gap: 16, alignItems: "center", flexWrap: "wrap", marginBottom: 12 }}>
                  {predictImageB64 && (
                    <img
                      src={predictImageB64}
                      alt="Vision input preview"
                      style={{ width: 84, height: 84, borderRadius: 10, border: "1px solid #cbd5e1", objectFit: "cover" }}
                    />
                  )}
                  <div className="dl-field" style={{ flex: 1, minWidth: 220 }}>
                    <label>
                      <ImageIcon size={13} style={{ verticalAlign: "middle", marginRight: 4 }} />
                      Upload Image for Inference (or test sample image)
                    </label>
                    <input type="file" accept="image/*" onChange={handleImageFileUpload} />
                  </div>
                </div>
              ) : (
                <div className="dl-config-grid" style={{ marginBottom: 12 }}>
                  {(trainResult.feature_schema || []).map((feat) => (
                    <div className="dl-field" key={feat.name}>
                      <label>{feat.name}</label>
                      {feat.type === "categorical" && Array.isArray(feat.options) ? (
                        <select
                          value={predictInputs[feat.name] ?? ""}
                          onChange={(e) => setPredictInputs((prev) => ({ ...prev, [feat.name]: e.target.value }))}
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
                          onChange={(e) => setPredictInputs((prev) => ({ ...prev, [feat.name]: e.target.value }))}
                        />
                      )}
                    </div>
                  ))}
                </div>
              )}

              <button type="submit" className="dl-primary-btn" disabled={predictLoading}>
                <Sparkles size={15} />
                <span>{predictLoading ? "Running Inference..." : "Run Neural Prediction"}</span>
              </button>
            </form>

            {predictResult && (
              <div className="dl-output-box">
                <strong>Prediction Output:</strong>
                <pre style={{ margin: "6px 0 0", whiteSpace: "pre-wrap" }}>
                  {JSON.stringify(predictResult.predictions, null, 2)}
                </pre>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Batch Sentiment Analysis & Transformer Feature Extraction Workbench */}
      <div className="dl-card" style={{ marginTop: 16 }}>
        <h4 className="dl-card-title">
          <MessageSquare size={15} style={{ verticalAlign: "middle", marginRight: 6 }} />
          Batch Sentiment Scoring & Transformer Feature Extraction
        </h4>
        <p className="dl-card-sub">Enter one sentence per line to run batch sentiment scoring (binary/multi-class) or extract Hugging Face Transformer embeddings.</p>
        <div className="dl-field" style={{ marginBottom: 10 }}>
          <textarea
            rows={3}
            value={batchTextInput}
            onChange={(e) => setBatchTextInput(e.target.value)}
          />
        </div>
        <div className="dl-badge-row">
          <select
            value={sentimentMode}
            onChange={(e) => setSentimentMode(e.target.value)}
            style={{ padding: "7px 10px", borderRadius: 8, border: "1px solid #cbd5e1", fontSize: 12.5 }}
          >
            <option value="multiclass">Multi-Class Sentiment (Pos/Neu/Neg)</option>
            <option value="binary">Binary Sentiment (Pos/Neg)</option>
          </select>
          <button type="button" className="dl-btn-sec" onClick={handleBatchSentiment} disabled={nlpToolLoading}>
            Run Batch Sentiment
          </button>
          <button type="button" className="dl-btn-sec" onClick={handleExtractFeatures} disabled={nlpToolLoading}>
            Extract Transformer Embeddings
          </button>
        </div>
        {nlpToolResult && (
          <div className="dl-output-box">
            <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>
              {JSON.stringify(nlpToolResult, null, 2)}
            </pre>
          </div>
        )}
      </div>

      {/* Versioned PyTorch Model Management Registry */}
      {savedModels.length > 0 && (
        <div className="dl-card">
          <h4 className="dl-card-title">
            <Activity size={15} style={{ verticalAlign: "middle", marginRight: 6 }} />
            Deep Learning Model Registry & Versioning ({savedModels.length})
          </h4>
          {savedModels.slice(0, 8).map((m) => (
            <div className="dl-saved-row" key={m.model_id}>
              <div>
                <strong>{m.architecture}</strong> · <span>{m.version_label || "v1"}</span> · <code>{m.model_id}</code>
                <div style={{ fontSize: 11.5, color: "#64748b" }}>
                  Task: {m.task_type} | Dataset: {m.dataset_name} | Params: {m.training_summary?.parameter_count ?? "-"}
                </div>
              </div>
              <div className="dl-badge-row">
                <button type="button" className="dl-btn-sec" onClick={() => handleLoadModel(m.model_id)}>
                  Load & Predict
                </button>
                <a
                  className="dl-btn-sec"
                  href={getDlModelDownloadUrl(m.model_id)}
                  target="_blank"
                  rel="noreferrer"
                  style={{ textDecoration: "none" }}
                >
                  <Download size={13} />
                  <span>Download .pt</span>
                </a>
                <button type="button" className="dl-btn-sec" onClick={() => handleDeleteModel(m.model_id)} title="Delete model">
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
