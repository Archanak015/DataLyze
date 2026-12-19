import { useMemo, useState, useRef, useEffect } from "react";

import {
  ResponsiveContainer,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  BarChart,
  Bar,
  ReferenceLine,
  Label,
} from "recharts";

import {
  Upload,
  Database,
  BarChart3,
  AlertTriangle,
  CheckCircle,
  Sparkles,
  Lightbulb,
  LogOut,
  FileSpreadsheet,
  Brain,
  Server,
  MessageSquare,
  Play,
  Send,
  Terminal,
  RefreshCw,
  Check,
  Files,
  FileText,
  X,
  Layers,
  Plus,
  Trash2,
  GitBranch,
  GitCommit,
  FolderGit2,
  ChevronDown,
  ChevronUp,
  Download,
  Table,
  Search,
  TrendingUp,
  Loader2,
  Compass,
  ArrowUpRight,
  CheckCircle2,
  Minus,
  Maximize2,
  Minimize2,
  Copy,
  MoreVertical,
  Eye,
  Grid,
  ListFilter,
  Zap,
  RotateCcw,
  Calendar,
  Hash,
  ZoomIn,
  ZoomOut,
  Image,
  ChevronLeft,
  ChevronRight,
  Filter,
  Bookmark,
  SlidersHorizontal,
  Activity,
  Info,
} from "lucide-react";

import Auth from "./pages/Auth";
import LandingPage from "./pages/LandingPage";
import {
  analyzeDatasetSchema,
  resolveValidChartSelections,
  getChartColumnRestrictions,
  getDescriptiveAxisLabels,
  formatColumnTitle,
  CHART_TYPES,
  DATA_TYPES,
} from "./components/analytics/VisualizationEngine";
import UniversalChartVisualizer from "./components/analytics/UniversalChartVisualizer";
import DynamicChartAxisControls from "./components/analytics/DynamicChartAxisControls";
import ChartErrorBoundary from "./components/analytics/ChartErrorBoundary";
import CombinedComparativeDashboard from "./components/analytics/CombinedComparativeDashboard";
import MLStudio from "./components/ml/MLStudio";
import DLStudio from "./components/dl/DLStudio";
import LLMStudio from "./components/llm/LLMStudio";
import SQLCopilotStudio from "./components/nl2sql/SQLCopilotStudio";
import DocumentIntelligenceStudio from "./components/rag/DocumentIntelligenceStudio";
import AgentsStudio from "./components/agents/AgentsStudio";
import ResearchStudio from "./components/research/ResearchStudio";

const API_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:5000";
const MAX_UPLOAD_FILES = 11;

function formatFileSize(bytes) {
  if (!bytes || bytes === 0) return "0 B";
  const k = 1024;
  const sizes = ["B", "KB", "MB", "GB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
}

function formatTimestamp(date = new Date()) {
  try {
    const d = date instanceof Date ? date : new Date(date);
    const now = new Date();
    const isToday = d.toDateString() === now.toDateString();
    const timeStr = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    return isToday ? `Today ${timeStr}` : `${d.toLocaleDateString([], { month: "short", day: "numeric" })}, ${timeStr}`;
  } catch {
    return "Today";
  }
}

function getSourceConfig(ds) {
  if (!ds) {
    return {
      type: "upload",
      label: "Uploaded Dataset",
      icon: "📁",
      badgeClass: "source-badge-upload",
      themeColor: "#2563eb",
      badgeBg: "#eff6ff",
      badgeBorder: "#bfdbfe"
    };
  }

  const rawType = (ds.sourceType || "").toLowerCase();
  const fileName = (ds.fileName || ds.originalName || "").toLowerCase();

  if (rawType === "combined") {
    return {
      type: "combined",
      label: "Combined Datasets",
      icon: "🌐",
      badgeClass: "source-badge-combined",
      themeColor: "#4f46e5",
      badgeBg: "#eef2ff",
      badgeBorder: "#818cf8"
    };
  }

  if (rawType === "mysql" || fileName.startsWith("mysql:") || ds.sqlType === "mysql") {
    return {
      type: "mysql",
      label: "MySQL",
      icon: "🗄",
      badgeClass: "source-badge-mysql",
      themeColor: "#0284c7",
      badgeBg: "#f0f9ff",
      badgeBorder: "#bae6fd"
    };
  }
  if (rawType === "sqlite" || fileName.startsWith("sqlite:") || ds.sqlType === "sqlite") {
    return {
      type: "sqlite",
      label: "SQLite",
      icon: "📦",
      badgeClass: "source-badge-sqlite",
      themeColor: "#4f46e5",
      badgeBg: "#eef2ff",
      badgeBorder: "#c7d2fe"
    };
  }
  if (rawType === "postgres" || rawType === "postgresql" || fileName.startsWith("postgres:") || ds.sqlType === "postgres") {
    return {
      type: "postgres",
      label: "PostgreSQL",
      icon: "🐘",
      badgeClass: "source-badge-postgres",
      themeColor: "#0f766e",
      badgeBg: "#f0fdfa",
      badgeBorder: "#99f6e4"
    };
  }
  if (rawType === "mongodb" || fileName.startsWith("mongodb:") || fileName.startsWith("mongo:")) {
    return {
      type: "mongodb",
      label: "MongoDB",
      icon: "🍃",
      badgeClass: "source-badge-mongodb",
      themeColor: "#16a34a",
      badgeBg: "#f0fdf4",
      badgeBorder: "#bbf7d0"
    };
  }
  if (rawType === "github" || fileName.startsWith("git-") || fileName.includes("commits") || fileName.includes("github")) {
    return {
      type: "github",
      label: "GitHub",
      icon: "🐙",
      badgeClass: "source-badge-github",
      themeColor: "#7c3aed",
      badgeBg: "#f5f3ff",
      badgeBorder: "#ddd6fe"
    };
  }
  if (rawType === "prompt" || fileName.includes("prompt") || fileName.includes("synthetic")) {
    return {
      type: "prompt",
      label: ds.sourceLabel || "AI Generated",
      icon: "✨",
      badgeClass: "source-badge-prompt",
      themeColor: "#7c3aed",
      badgeBg: "#f5f3ff",
      badgeBorder: "#ddd6fe"
    };
  }

  return {
    type: "upload",
    label: "Uploaded Dataset",
    icon: "📁",
    badgeClass: "source-badge-upload",
    themeColor: "#2563eb",
    badgeBg: "#eff6ff",
    badgeBorder: "#bfdbfe"
  };
}

function extractAnalysisData(raw) {
  if (!raw) return null;
  let cur = raw;
  for (let i = 0; i < 5; i++) {
    if (cur && (cur.profile || cur.results || cur.insights)) {
      return cur;
    }
    if (cur && cur.data && typeof cur.data === "object") {
      cur = cur.data;
    } else if (cur && cur.analysis && typeof cur.analysis === "object") {
      cur = cur.analysis;
    } else {
      break;
    }
  }
  return cur;
}

const ANALYSIS_STAGES = [
  {
    step: 1,
    key: "connecting",
    title: "Connecting Data Source",
    shortTitle: "Connect Source",
    icon: Database,
    description: "Establishing secure streaming connection and validating raw input stream...",
    badge: "Pipeline Connect",
  },
  {
    step: 2,
    key: "profiling",
    title: "Profiling Dataset",
    shortTitle: "Profile Dataset",
    icon: FileSpreadsheet,
    description: "Inferring data types, analyzing schema cardinality, and computing baseline distributions...",
    badge: "Schema & Types",
  },
  {
    step: 3,
    key: "missing_values",
    title: "Detecting Missing Values",
    shortTitle: "Missing Values",
    icon: Search,
    description: "Scanning dataset records for nulls, empty values, NaNs, and sparse attribute patterns...",
    badge: "Null Audit",
  },
  {
    step: 4,
    key: "correlations",
    title: "Finding Correlations",
    shortTitle: "Correlations",
    icon: TrendingUp,
    description: "Calculating cross-feature covariance and Pearson correlation coefficient matrix...",
    badge: "Feature Matrix",
  },
  {
    step: 5,
    key: "outliers",
    title: "Detecting Outliers",
    shortTitle: "Detect Outliers",
    icon: AlertTriangle,
    description: "Evaluating IQR and Z-scores for numerical anomaly detection and variance shifts...",
    badge: "Anomaly Detection",
  },
  {
    step: 6,
    key: "visualization",
    title: "Selecting Best Visualization",
    shortTitle: "Select Visuals",
    icon: BarChart3,
    description: "Evaluating chart fitness, dimensional axes, and categorical distribution hierarchies...",
    badge: "Chart Fitness",
  },
  {
    step: 7,
    key: "insights",
    title: "Generating AI Insights",
    shortTitle: "AI Insights",
    icon: Sparkles,
    description: "Synthesizing executive summaries, key trends, anomalies, and tactical recommendations...",
    badge: "AI Copilot Engine",
  },
  {
    step: 8,
    key: "dashboard",
    title: "Preparing Dashboard",
    shortTitle: "Prepare Dashboard",
    icon: CheckCircle,
    description: "Assembling interactive visualizations, summary KPIs, and data copilot interface...",
    badge: "Final Assembly",
  },
];

const SUGGESTED_COPILOT_PROMPTS = [
  {
    title: "Key Insights & Trends",
    prompt: "What are the most notable key trends and distribution patterns in this dataset?",
    icon: "📈",
  },
  {
    title: "Outlier & Anomaly Scan",
    prompt: "Are there any significant outliers, anomalies, or extreme values in the data?",
    icon: "⚠️",
  },
  {
    title: "Category Breakdown",
    prompt: "Compare performance and summarize distribution across primary categorical segments.",
    icon: "📊",
  },
  {
    title: "Business Recommendations",
    prompt: "What actionable business strategies and next steps do you recommend based on this data?",
    icon: "💡",
  },
];

function CodeBlock({ language, code }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    if (navigator?.clipboard?.writeText) {
      navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  return (
    <div className="chat-code-block">
      <div className="code-block-header">
        <span className="code-lang-tag">{(language || "code").toUpperCase()}</span>
        <button type="button" className="code-copy-btn" onClick={handleCopy} title="Copy code snippet">
          {copied ? (
            <>
              <Check size={12} style={{ color: "#10b981" }} />
              <span>Copied!</span>
            </>
          ) : (
            <>
              <Copy size={12} />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <pre className="code-content-box">
        <code>{code}</code>
      </pre>
    </div>
  );
}

function parseInlineTokens(text) {
  if (!text) return "";
  const tokens = [];
  const regex = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let lastIdx = 0;
  let match;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIdx) {
      tokens.push(text.slice(lastIdx, match.index));
    }
    const token = match[0];
    if (token.startsWith("`") && token.endsWith("`")) {
      tokens.push(
        <code key={match.index} className="chat-inline-code">
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith("**") && token.endsWith("**")) {
      tokens.push(
        <strong key={match.index} className="chat-inline-bold">
          {token.slice(2, -2)}
        </strong>
      );
    } else if (token.startsWith("*") && token.endsWith("*")) {
      tokens.push(
        <em key={match.index} className="chat-inline-italic">
          {token.slice(1, -1)}
        </em>
      );
    }
    lastIdx = match.index + token.length;
  }
  if (lastIdx < text.length) {
    tokens.push(text.slice(lastIdx));
  }
  return tokens.length > 0 ? tokens : text;
}

function MarkdownMessage({ text }) {
  if (!text) return null;

  const codeBlockRegex = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  const sections = [];
  let lastIndex = 0;
  let match;

  while ((match = codeBlockRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      sections.push({ type: "text", value: text.slice(lastIndex, match.index) });
    }
    sections.push({
      type: "code",
      language: match[1] || "code",
      code: match[2].trim(),
    });
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < text.length) {
    sections.push({ type: "text", value: text.slice(lastIndex) });
  }

  return (
    <div className="chat-markdown-root">
      {sections.map((sec, sIdx) => {
        if (sec.type === "code") {
          return <CodeBlock key={sIdx} language={sec.language} code={sec.code} />;
        }

        const lines = sec.value.split("\n");
        const renderedBlocks = [];
        let listBuffer = [];
        let listType = null;
        let tableBuffer = [];

        const flushList = () => {
          if (listBuffer.length > 0) {
            const isOrdered = listType === "ol";
            renderedBlocks.push(
              isOrdered ? (
                <ol key={`ol-${renderedBlocks.length}`} className="chat-md-ol">
                  {listBuffer.map((item, lIdx) => (
                    <li key={lIdx}>{parseInlineTokens(item)}</li>
                  ))}
                </ol>
              ) : (
                <ul key={`ul-${renderedBlocks.length}`} className="chat-md-ul">
                  {listBuffer.map((item, lIdx) => (
                    <li key={lIdx}>{parseInlineTokens(item)}</li>
                  ))}
                </ul>
              )
            );
            listBuffer = [];
            listType = null;
          }
        };

        const flushTable = () => {
          if (tableBuffer.length > 0) {
            const rows = tableBuffer
              .map((row) =>
                row
                  .split("|")
                  .map((c) => c.trim())
                  .filter((c, i, arr) => !(i === 0 && c === "") && !(i === arr.length - 1 && c === ""))
              )
              .filter((r) => r.length > 0 && !r.every((c) => /^-+$/.test(c)));

            if (rows.length > 0) {
              const headers = rows[0];
              const bodyRows = rows.slice(1);
              renderedBlocks.push(
                <div key={`tbl-${renderedBlocks.length}`} className="chat-md-table-wrap">
                  <table className="chat-md-table">
                    <thead>
                      <tr>
                        {headers.map((h, hIdx) => (
                          <th key={hIdx}>{parseInlineTokens(h)}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {bodyRows.map((r, rIdx) => (
                        <tr key={rIdx}>
                          {r.map((c, cIdx) => (
                            <td key={cIdx}>{parseInlineTokens(c)}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              );
            }
            tableBuffer = [];
          }
        };

        lines.forEach((line, lIdx) => {
          const trimmed = line.trim();

          if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
            flushList();
            tableBuffer.push(trimmed);
            return;
          } else {
            flushTable();
          }

          if (trimmed.startsWith("### ")) {
            flushList();
            renderedBlocks.push(
              <h5 key={`h3-${lIdx}`} className="chat-md-h3">
                {parseInlineTokens(trimmed.slice(4))}
              </h5>
            );
          } else if (trimmed.startsWith("## ")) {
            flushList();
            renderedBlocks.push(
              <h4 key={`h2-${lIdx}`} className="chat-md-h2">
                {parseInlineTokens(trimmed.slice(3))}
              </h4>
            );
          } else if (trimmed.startsWith("# ")) {
            flushList();
            renderedBlocks.push(
              <h3 key={`h1-${lIdx}`} className="chat-md-h1">
                {parseInlineTokens(trimmed.slice(2))}
              </h3>
            );
          } else if (trimmed.startsWith("> ")) {
            flushList();
            renderedBlocks.push(
              <blockquote key={`bq-${lIdx}`} className="chat-md-blockquote">
                {parseInlineTokens(trimmed.slice(2))}
              </blockquote>
            );
          } else if (trimmed.startsWith("- ") || trimmed.startsWith("* ") || trimmed.startsWith("• ")) {
            if (listType === "ol") flushList();
            listType = "ul";
            listBuffer.push(trimmed.slice(2));
          } else if (/^\d+\.\s+/.test(trimmed)) {
            if (listType === "ul") flushList();
            listType = "ol";
            listBuffer.push(trimmed.replace(/^\d+\.\s+/, ""));
          } else if (trimmed === "") {
            flushList();
          } else if (trimmed.startsWith("✓ Source:") || trimmed.startsWith("✓ Confidence:")) {
            flushList();
            renderedBlocks.push(
              <div key={`attr-${lIdx}`} className="chat-md-attribution-badge">
                <CheckCircle2 size={13} style={{ color: "#10b981", flexShrink: 0 }} />
                <span>{trimmed}</span>
              </div>
            );
          } else {
            flushList();
            renderedBlocks.push(
              <p key={`p-${lIdx}`} className="chat-md-p">
                {parseInlineTokens(line)}
              </p>
            );
          }
        });

        flushList();
        flushTable();

        return <div key={sIdx}>{renderedBlocks}</div>;
      })}
    </div>
  );
}

function DatasetCard({
  ds,
  index,
  isActive,
  onSelect,
  onChat,
  onDownload,
  onRemove,
  compact = false,
}) {
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    if (!menuOpen) return;
    const handleClickOutside = () => setMenuOpen(false);
    window.addEventListener("click", handleClickOutside);
    return () => window.removeEventListener("click", handleClickOutside);
  }, [menuOpen]);

  const srcConf = getSourceConfig(ds);
  const p = ds.data?.profile || {};
  const cleanName = ds.displayName || (
    ds.fileName?.includes(":") ? ds.fileName.split(":").slice(1).join(":") : (ds.fileName || ds.originalName || "Dataset")
  );

  const rawExt = (ds.fileType || ds.fileName || "").split(".").pop().toUpperCase();
  const formatTag = ds.sourceType === "mongodb"
    ? "MONGODB"
    : ds.sourceType === "mysql"
    ? "MYSQL"
    : ds.sourceType === "sqlite"
    ? "SQLITE"
    : ds.sourceType === "postgres"
    ? "POSTGRES"
    : ds.sourceType === "prompt"
    ? "AI SYNTHETIC"
    : ds.sourceType === "github"
    ? "GIT REPO"
    : ds.sourceType === "combined"
    ? "COMBINED"
    : rawExt || "DATASET";

  const rowCount = p.rows ?? p.totalRows ?? ds.rows ?? 0;
  const colCount = p.columns ?? p.totalColumns ?? ds.columns ?? (
    (p.numeric_columns?.length || 0) + (p.categorical_columns?.length || 0)
  );

  const formattedSize = ds.size
    ? formatFileSize(ds.size)
    : (rowCount > 0 ? `~${formatFileSize(rowCount * (colCount || 4) * 16)}` : "Memory");

  if (compact) {
    return (
      <div
        className={`dataset-card compact ${isActive ? "active" : ""}`}
        style={{
          "--card-accent": srcConf.themeColor,
          "--card-accent-border": srcConf.badgeBorder,
        }}
        onClick={onSelect}
      >
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "8px", overflow: "hidden" }}>
            <div
              className="dataset-source-avatar compact"
              style={{
                background: srcConf.badgeBg,
                borderColor: srcConf.badgeBorder,
                color: srcConf.themeColor,
              }}
            >
              <span>{srcConf.icon}</span>
            </div>
            <div style={{ overflow: "hidden" }}>
              <div className="dataset-card-title compact" title={cleanName}>
                {cleanName}
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "11px", color: "#64748b", marginTop: "2px", flexWrap: "wrap" }}>
                <span className="dataset-badge format-badge-pill" style={{ fontSize: "9.5px", padding: "1px 5px" }}>
                  {formatTag}
                </span>
                {(ds.persisted || ds.collectionName) && (
                  <span style={{ fontSize: "9.5px", padding: "1px 5px", borderRadius: "4px", background: "#ecfdf5", color: "#059669", fontWeight: "700", border: "1px solid #a7f3d0" }}>
                    MongoDB
                  </span>
                )}
                <span>{rowCount.toLocaleString()} rows</span>
                <span>•</span>
                <span>{formattedSize}</span>
              </div>
            </div>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "4px" }} onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              className={`dataset-primary-action-btn ${isActive ? "active" : "inactive"}`}
              style={{ padding: "4px 8px", fontSize: "11px" }}
              onClick={onSelect}
            >
              {isActive ? "Active" : "View"}
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div
      className={`dataset-card ${isActive ? "active" : ""}`}
      style={{
        "--card-accent": srcConf.themeColor,
        "--card-accent-border": srcConf.badgeBorder,
      }}
      onClick={onSelect}
    >
      {/* Header: Source Icon + Name & Type Tag + Kebab Menu */}
      <div className="dataset-card-header">
        <div className="dataset-card-source-info">
          <div
            className="dataset-source-avatar"
            style={{
              background: srcConf.badgeBg,
              borderColor: srcConf.badgeBorder,
              color: srcConf.themeColor,
            }}
          >
            <span>{srcConf.icon}</span>
          </div>
          <div className="dataset-card-headings">
            <h4 className="dataset-card-title" title={cleanName}>
              {cleanName}
            </h4>
            <div className="dataset-card-type-tag" style={{ color: srcConf.themeColor }}>
              <span>{srcConf.label}</span>
            </div>
          </div>
        </div>

        <div className="dataset-card-header-actions" onClick={(e) => e.stopPropagation()}>
          {isActive && (
            <span className="dataset-badge active-pill">
              <span className="pulse-dot"></span>
              ACTIVE
            </span>
          )}

          <div className="dataset-card-kebab-wrap">
            <button
              type="button"
              className="dataset-menu-btn"
              onClick={() => setMenuOpen(!menuOpen)}
              title="Dataset Quick Actions"
            >
              <MoreVertical size={15} />
            </button>

            {menuOpen && (
              <div className="dataset-menu-dropdown">
                <button
                  type="button"
                  className="dataset-menu-item"
                  onClick={() => {
                    onSelect();
                    setMenuOpen(false);
                  }}
                >
                  <Eye size={13} style={{ color: "#4f46e5" }} />
                  <span>View & Visualize</span>
                </button>
                <button
                  type="button"
                  className="dataset-menu-item"
                  onClick={() => {
                    onChat();
                    setMenuOpen(false);
                  }}
                >
                  <Sparkles size={13} style={{ color: "#7c3aed" }} />
                  <span>Ask AI Copilot</span>
                </button>
                <button
                  type="button"
                  className="dataset-menu-item"
                  onClick={() => {
                    onDownload();
                    setMenuOpen(false);
                  }}
                >
                  <Download size={13} style={{ color: "#059669" }} />
                  <span>Download CSV</span>
                </button>
                {onRemove && (
                  <button
                    type="button"
                    className="dataset-menu-item danger"
                    onClick={() => {
                      onRemove();
                      setMenuOpen(false);
                    }}
                  >
                    <Trash2 size={13} style={{ color: "#ef4444" }} />
                    <span>Remove Dataset</span>
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Color-coded Badges Strip */}
      <div className="dataset-card-badges">
        <span
          className="dataset-badge source-badge-pill"
          style={{
            background: srcConf.badgeBg,
            borderColor: srcConf.badgeBorder,
            color: srcConf.themeColor,
          }}
        >
          {srcConf.icon} {srcConf.label}
        </span>
        <span className="dataset-badge format-badge-pill">
          {formatTag}
        </span>
        <span className="dataset-badge quality-badge-pill">
          <CheckCircle2 size={11} style={{ color: "#10b981" }} />
          <span>✓ Ready</span>
        </span>
      </div>

      {/* 3-Column Metrics Grid (Rows, Columns, Size) */}
      <div className="dataset-card-metrics-grid">
        <div className="dataset-card-metric-col">
          <span className="dataset-metric-value">{rowCount.toLocaleString()}</span>
          <span className="dataset-metric-label">Rows</span>
        </div>
        <div className="dataset-card-metric-col">
          <span className="dataset-metric-value">{colCount}</span>
          <span className="dataset-metric-label">Columns</span>
        </div>
        <div className="dataset-card-metric-col">
          <span className="dataset-metric-value">{formattedSize}</span>
          <span className="dataset-metric-label">Size</span>
        </div>
      </div>

      {/* Bottom Quick Action Footer */}
      <div className="dataset-card-footer" onClick={(e) => e.stopPropagation()}>
        <button
          type="button"
          className={`dataset-primary-action-btn ${isActive ? "active" : "inactive"}`}
          onClick={onSelect}
        >
          {isActive ? (
            <>
              <Check size={14} style={{ color: "#4f46e5" }} />
              <span>Active in Studio</span>
            </>
          ) : (
            <>
              <Eye size={14} />
              <span>Switch View</span>
            </>
          )}
        </button>

        <button
          type="button"
          className="dataset-icon-action-btn"
          title="Chat with AI Copilot about this dataset"
          onClick={onChat}
        >
          <Sparkles size={14} style={{ color: "#7c3aed" }} />
        </button>

        <button
          type="button"
          className="dataset-icon-action-btn"
          title="Download CSV"
          onClick={onDownload}
        >
          <Download size={14} style={{ color: "#059669" }} />
        </button>
      </div>
    </div>
  );
}

/* =====================================================
   VISUALIZATION ENHANCEMENT UTILITIES & COMPONENTS
===================================================== */

function createMinimalPdfBlob(jpegDataUrl, imgWidth, imgHeight) {
  // Convert Data URL to binary array
  const base64Data = jpegDataUrl.split(",")[1];
  const binaryStr = window.atob(base64Data);
  const binaryLen = binaryStr.length;
  const imgStream = new Uint8Array(binaryLen);
  for (let i = 0; i < binaryLen; i++) {
    imgStream[i] = binaryStr.charCodeAt(i);
  }

  const ptWidth = 595.28;
  const ptHeight = 841.89; // A4 standard
  const margin = 36;
  const availW = ptWidth - margin * 2;
  const availH = ptHeight - margin * 2;
  const imgAspect = imgWidth / imgHeight;
  let drawW = availW;
  let drawH = drawW / imgAspect;
  if (drawH > availH) {
    drawH = availH;
    drawW = drawH * imgAspect;
  }
  const drawX = margin + (availW - drawW) / 2;
  const drawY = ptHeight - margin - drawH;

  const enc = new TextEncoder();
  const chunks = [];
  const offsets = [];
  let currentLen = 0;

  function writeAscii(str) {
    const bytes = enc.encode(str);
    chunks.push(bytes);
    currentLen += bytes.length;
  }

  function writeBytes(bytes) {
    chunks.push(bytes);
    currentLen += bytes.length;
  }

  writeAscii("%PDF-1.4\n%\xe2\xe3\xcf\xd3\n");

  // Obj 1: Catalog
  offsets.push(currentLen);
  writeAscii("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

  // Obj 2: Pages
  offsets.push(currentLen);
  writeAscii("2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

  // Obj 3: Page
  offsets.push(currentLen);
  writeAscii(`3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${ptWidth.toFixed(2)} ${ptHeight.toFixed(2)}] /Resources << /XObject << /Im1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n`);

  // Obj 4: Image XObject (JPEG DCTDecode)
  offsets.push(currentLen);
  const imgHead = `4 0 obj\n<< /Type /XObject /Subtype /Image /Width ${imgWidth} /Height ${imgHeight} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${imgStream.length} >>\nstream\n`;
  writeAscii(imgHead);
  writeBytes(imgStream);
  writeAscii("\nendstream\nendobj\n");

  // Obj 5: Content stream
  const content = `q\n${drawW.toFixed(2)} 0 0 ${drawH.toFixed(2)} ${drawX.toFixed(2)} ${drawY.toFixed(2)} cm\n/Im1 Do\nQ`;
  offsets.push(currentLen);
  writeAscii(`5 0 obj\n<< /Length ${content.length} >>\nstream\n${content}\nendstream\nendobj\n`);

  // xref
  const startxref = currentLen;
  let xref = `xref\n0 6\n0000000000 65535 f \n`;
  for (let i = 0; i < offsets.length; i++) {
    xref += String(offsets[i]).padStart(10, "0") + " 00000 n \n";
  }
  xref += `trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${startxref}\n%%EOF`;
  writeAscii(xref);

  return new Blob(chunks, { type: "application/pdf" });
}

function exportChartAsImage(containerEl, format = "png", fileName = "datalyze-chart") {
  if (!containerEl) return;
  const svgEl = containerEl.querySelector("svg");
  if (!svgEl) {
    console.error("No SVG element found in chart container");
    return;
  }

  const bbox = svgEl.getBoundingClientRect();
  const width = Math.max(bbox.width || 800, 600);
  const height = Math.max(bbox.height || 500, 400);

  const svgClone = svgEl.cloneNode(true);
  svgClone.setAttribute("width", width);
  svgClone.setAttribute("height", height);
  svgClone.setAttribute("xmlns", "http://www.w3.org/2000/svg");

  const serializer = new XMLSerializer();
  const svgString = serializer.serializeToString(svgClone);

  if (format === "svg") {
    const blob = new Blob([svgString], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${fileName}.svg`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    return;
  }

  // PNG or PDF export via Canvas with 2x retina DPI
  const canvas = document.createElement("canvas");
  const scale = 2;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.scale(scale, scale);

  // White clean background
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);

  const img = new window.Image();
  const svgBlob = new Blob([svgString], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(svgBlob);

  img.onload = () => {
    ctx.drawImage(img, 0, 0, width, height);
    URL.revokeObjectURL(url);

    if (format === "pdf") {
      try {
        const jpegUrl = canvas.toDataURL("image/jpeg", 0.95);
        const pdfBlob = createMinimalPdfBlob(jpegUrl, canvas.width, canvas.height);
        const pdfUrl = URL.createObjectURL(pdfBlob);
        const a = document.createElement("a");
        a.href = pdfUrl;
        a.download = `${fileName}.pdf`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(pdfUrl);
      } catch (err) {
        console.error("PDF export failed:", err);
      }
      return;
    }

    const pngUrl = canvas.toDataURL("image/png");
    const a = document.createElement("a");
    a.href = pngUrl;
    a.download = `${fileName}.png`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };
  img.src = url;
}

function exportChartDataAsCsv(data, fileName = "datalyze-chart-data.csv") {
  if (!data || !data.length) return;
  const sample = data[0];
  const keys = Object.keys(sample).filter(
    (k) => typeof sample[k] !== "object" || sample[k] === null
  );
  const header = keys.join(",");
  const rows = data.map((row) =>
    keys
      .map((k) => {
        const val = row[k];
        if (val === null || val === undefined) return '""';
        const str = String(val).replace(/"/g, '""');
        return `"${str}"`;
      })
      .join(",")
  );
  const csvContent = "data:text/csv;charset=utf-8," + encodeURIComponent([header, ...rows].join("\n"));
  const a = document.createElement("a");
  a.href = csvContent;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

function exportChartDataAsJson(data, fileName = "datalyze-chart-data.json") {
  if (!data || !data.length) return;
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function ProfessionalChartTooltip({ active, payload, label, coordinate, xLabel, yLabel, isCurrency, isPercent }) {
  if (!active || !payload || !payload.length) return null;

  return (
    <div className="custom-glass-tooltip">
      {label !== undefined && label !== "" && (
        <div className="tooltip-header">
          <span className="tooltip-title">{String(label)}</span>
        </div>
      )}
      <div className="tooltip-body">
        {payload.map((entry, index) => {
          const color = entry.color || entry.fill || entry.stroke || "#4f46e5";
          const name = entry.name || entry.dataKey || yLabel || "Value";
          let val = entry.value;
          let formattedVal = val;
          if (typeof val === "number") {
            const nameLower = String(name).toLowerCase();
            if (
              isCurrency ||
              nameLower.includes("revenue") ||
              nameLower.includes("cost") ||
              nameLower.includes("price") ||
              nameLower.includes("salary") ||
              nameLower.includes("spend") ||
              nameLower.includes("mrr") ||
              nameLower.includes("amount")
            ) {
              formattedVal = `$${Number(val).toLocaleString(undefined, { minimumFractionDigits: 0, maximumFractionDigits: 2 })}`;
            } else if (
              isPercent ||
              nameLower.includes("pct") ||
              nameLower.includes("rate") ||
              nameLower.includes("margin")
            ) {
              formattedVal = `${Number(val).toLocaleString(undefined, { maximumFractionDigits: 2 })}%`;
            } else {
              formattedVal = Number(val).toLocaleString(undefined, { maximumFractionDigits: 2 });
            }
          }

          return (
            <div key={`entry-${index}`} className="tooltip-entry">
              <div className="tooltip-entry-label">
                <span className="tooltip-dot" style={{ backgroundColor: color, boxShadow: `0 0 6px ${color}80` }} />
                <span>{name}:</span>
              </div>
              <span className="tooltip-entry-val">{formattedVal}</span>
            </div>
          );
        })}
      </div>
      {payload[0]?.payload?.category && (
        <div className="tooltip-footer">
          <span>Category: <strong>{payload[0].payload.category}</strong></span>
        </div>
      )}
    </div>
  );
}

function InteractiveChartLegend({ payload, hiddenSeries = [], onToggleSeries, onShowAll }) {
  if (!payload || !payload.length) return null;
  const hasHidden = hiddenSeries.length > 0;

  return (
    <div className="interactive-legend-container">
      <div className="interactive-legend-list">
        {payload.map((entry, index) => {
          const id = entry.value || entry.dataKey || `series-${index}`;
          const isHidden = hiddenSeries.includes(id);
          const color = entry.color || entry.fill || "#4f46e5";

          return (
            <button
              key={`legend-${index}`}
              type="button"
              className={`interactive-legend-item ${isHidden ? "muted" : "active"}`}
              onClick={() => onToggleSeries(id)}
              title={isHidden ? `Click to show ${entry.value}` : `Click to hide ${entry.value}`}
            >
              <span
                className="legend-color-dot"
                style={{
                  backgroundColor: isHidden ? "#94a3b8" : color,
                  boxShadow: isHidden ? "none" : `0 0 6px ${color}80`
                }}
              />
              <span className="legend-text" style={{ textDecoration: isHidden ? "line-through" : "none" }}>
                {entry.value}
              </span>
            </button>
          );
        })}
      </div>
      {hasHidden && (
        <button
          type="button"
          className="legend-show-all-btn"
          onClick={onShowAll}
          title="Restore all series"
        >
          <RotateCcw size={11} />
          <span>Show All</span>
        </button>
      )}
    </div>
  );
}

function ChartActionToolbar({
  zoom,
  onZoomIn,
  onZoomOut,
  onResetZoom,
  canPan,
  onPanLeft,
  onPanRight,
  panStatusText,
  onExportPng,
  onExportSvg,
  onExportPdf,
  onExportCsv,
  onExportJson,
  isFullscreen,
  onToggleFullscreen,
  activeChartLabel,
}) {
  const [exportMenuOpen, setExportMenuOpen] = useState(false);

  return (
    <div className="chart-action-toolbar">
      {/* Left: Active chart badge & Zoom/Pan controls */}
      <div className="chart-toolbar-group">
        <span className="chart-toolbar-tag">
          <Sparkles size={11} />
          <span>{activeChartLabel}</span>
        </span>

        {/* Zoom Controls */}
        <div className="chart-control-cluster">
          <button
            type="button"
            className="chart-ctrl-btn"
            onClick={onZoomIn}
            title="Zoom In (Scale 1.5x, 2x, 3x)"
            disabled={zoom >= 3}
          >
            <ZoomIn size={13} />
          </button>
          <span className="chart-zoom-val">{Math.round(zoom * 100)}%</span>
          <button
            type="button"
            className="chart-ctrl-btn"
            onClick={onZoomOut}
            title="Zoom Out"
            disabled={zoom <= 1}
          >
            <ZoomOut size={13} />
          </button>
          {zoom > 1 && (
            <button
              type="button"
              className="chart-ctrl-btn reset"
              onClick={onResetZoom}
              title="Reset Zoom & Pan to 100%"
            >
              <RotateCcw size={11} />
              <span>Reset</span>
            </button>
          )}
        </div>

        {/* Pan Controls (visible when zoomed in) */}
        {zoom > 1 && canPan && (
          <div className="chart-control-cluster">
            <button
              type="button"
              className="chart-ctrl-btn"
              onClick={onPanLeft}
              title="Pan Left across records"
            >
              <ChevronLeft size={13} />
            </button>
            <span className="chart-pan-text">{panStatusText}</span>
            <button
              type="button"
              className="chart-ctrl-btn"
              onClick={onPanRight}
              title="Pan Right across records"
            >
              <ChevronRight size={13} />
            </button>
          </div>
        )}
      </div>

      {/* Right: Export & Fullscreen */}
      <div className="chart-toolbar-group">
        {/* Export Dropdown */}
        <div className="chart-export-dropdown-wrap">
          <button
            type="button"
            className="chart-ctrl-btn export-trigger"
            onClick={() => setExportMenuOpen(!exportMenuOpen)}
            title="Export chart as Image, Vector, PDF or Data"
          >
            <Download size={13} />
            <span>Export</span>
            <ChevronDown size={11} />
          </button>

          {exportMenuOpen && (
            <div className="chart-export-menu" onClick={() => setExportMenuOpen(false)}>
              <div className="export-menu-header">Download Visuals</div>
              <button
                type="button"
                className="export-menu-item"
                onClick={() => {
                  setExportMenuOpen(false);
                  onExportPng();
                }}
              >
                <Image size={13} style={{ color: "#4f46e5" }} />
                <span>PNG Image (High-Res 2x)</span>
              </button>
              <button
                type="button"
                className="export-menu-item"
                onClick={() => {
                  setExportMenuOpen(false);
                  onExportSvg();
                }}
              >
                <Image size={13} style={{ color: "#06b6d4" }} />
                <span>SVG Vector Graphics</span>
              </button>
              <button
                type="button"
                className="export-menu-item"
                onClick={() => {
                  setExportMenuOpen(false);
                  if (onExportPdf) onExportPdf();
                }}
              >
                <FileText size={13} style={{ color: "#e11d48" }} />
                <span>PDF Document (.pdf)</span>
              </button>
              <div className="export-menu-header">Download Data</div>
              <button
                type="button"
                className="export-menu-item"
                onClick={() => {
                  setExportMenuOpen(false);
                  onExportCsv();
                }}
              >
                <FileSpreadsheet size={13} style={{ color: "#059669" }} />
                <span>CSV Spreadsheet (.csv)</span>
              </button>
              <button
                type="button"
                className="export-menu-item"
                onClick={() => {
                  setExportMenuOpen(false);
                  onExportJson();
                }}
              >
                <Table size={13} style={{ color: "#d97706" }} />
                <span>JSON Records (.json)</span>
              </button>
            </div>
          )}
        </div>

        {/* Fullscreen Button */}
        <button
          type="button"
          className={`chart-ctrl-btn fullscreen-btn ${isFullscreen ? "active" : ""}`}
          onClick={onToggleFullscreen}
          title={isFullscreen ? "Exit Fullscreen (Esc)" : "Fullscreen Mode"}
        >
          {isFullscreen ? (
            <>
              <Minimize2 size={13} />
              <span>Exit Fullscreen</span>
            </>
          ) : (
            <>
              <Maximize2 size={13} />
              <span>Fullscreen</span>
            </>
          )}
        </button>
      </div>
    </div>
  );
}

/* =====================================================
   ENTERPRISE HISTOGRAM STUDIO COMPONENT
===================================================== */

function HistogramStudio({
  data = [],
  numericColumns = [],
  activeColumn = "",
  onColumnChange,
  datasetName = "Active Dataset",
}) {
  const [selectedCol, setSelectedCol] = useState(activeColumn || numericColumns[0] || "");
  const [manualBins, setManualBins] = useState(0);
  const [showMeanLine, setShowMeanLine] = useState(true);
  const [showMedianLine, setShowMedianLine] = useState(true);
  const [showDensityCurve, setShowDensityCurve] = useState(false);
  const [copiedTable, setCopiedTable] = useState(false);

  useEffect(() => {
    if (activeColumn && numericColumns.includes(activeColumn)) {
      setSelectedCol(activeColumn);
    } else if (!selectedCol && numericColumns.length > 0) {
      setSelectedCol(numericColumns[0]);
    }
  }, [activeColumn, numericColumns]);

  const targetCol = selectedCol || numericColumns[0] || "";

  const numericValues = useMemo(() => {
    if (!data || !data.length || !targetCol) return [];
    return data
      .map((row) => Number(row[targetCol]))
      .filter((v) => Number.isFinite(v));
  }, [data, targetCol]);

  const profile = useMemo(() => {
    try {
      const n = numericValues.length;
      if (n === 0) return null;

      const sorted = [...numericValues].sort((a, b) => a - b);
      const min = Number.isFinite(sorted[0]) ? sorted[0] : 0;
      const max = Number.isFinite(sorted[n - 1]) ? sorted[n - 1] : 0;
      const range = Math.max(0, max - min);

      const sum = sorted.reduce((acc, v) => acc + (Number.isFinite(v) ? v : 0), 0);
      const mean = n > 0 ? sum / n : 0;
      const variance =
        n > 1
          ? sorted.reduce((acc, v) => acc + Math.pow((Number.isFinite(v) ? v : 0) - mean, 2), 0) / (n - 1)
          : 0;
      const stdDev = Math.sqrt(Math.max(0, variance));

      const median =
        n % 2 === 0
          ? (sorted[n / 2 - 1] + sorted[n / 2]) / 2
          : sorted[Math.floor(n / 2)];
      const q1 = sorted[Math.floor(n * 0.25)] ?? min;
      const q3 = sorted[Math.floor(n * 0.75)] ?? max;
      const iqr = Math.max(0, q3 - q1);

      let skewness = 0;
      if (n > 2 && stdDev > 0.0001) {
        const m3 =
          sorted.reduce((acc, v) => acc + Math.pow(v - mean, 3), 0) / n;
        skewness = m3 / Math.pow(stdDev, 3);
        if (!Number.isFinite(skewness)) skewness = 0;
      }

      let optBins = 10;
      if (range > 0 && n >= 10) {
        if (iqr > 0) {
          const fdWidth = 2 * iqr * Math.pow(n, -1 / 3);
          if (fdWidth > 0) {
            optBins = Math.round(range / fdWidth);
          }
        } else {
          optBins = Math.round(Math.sqrt(n));
        }
      }
      if (!Number.isFinite(optBins) || optBins < 1) optBins = 8;
      const finalBinCount = manualBins > 0 ? manualBins : Math.max(4, Math.min(25, optBins));
      const finalBinWidth = (range > 0 && finalBinCount > 0) ? (range / finalBinCount) : 1;

      let shape = "Symmetric (Bell-shaped)";
      let shapeColor = "#059669";
      if (Math.abs(skewness) < 0.25) {
        shape = "Approximately Normal (Symmetric)";
        shapeColor = "#059669";
      } else if (skewness >= 0.25 && skewness <= 0.8) {
        shape = "Moderately Right-Skewed";
        shapeColor = "#2563eb";
      } else if (skewness > 0.8) {
        shape = "Strongly Right-Skewed (Long Positive Tail)";
        shapeColor = "#d97706";
      } else if (skewness <= -0.25 && skewness >= -0.8) {
        shape = "Moderately Left-Skewed";
        shapeColor = "#2563eb";
      } else if (skewness < -0.8) {
        shape = "Strongly Left-Skewed (Long Negative Tail)";
        shapeColor = "#d97706";
      }

      const lowerFence = q1 - 1.5 * iqr;
      const upperFence = q3 + 1.5 * iqr;
      const outliers = sorted.filter((v) => v < lowerFence || v > upperFence);

      return {
        n,
        min,
        max,
        range,
        mean: Number.isFinite(mean) ? mean : 0,
        median: Number.isFinite(median) ? median : 0,
        stdDev: Number.isFinite(stdDev) ? stdDev : 0,
        variance: Number.isFinite(variance) ? variance : 0,
        skewness: Number.isFinite(skewness) ? skewness : 0,
        shape,
        shapeColor,
        q1,
        q3,
        iqr,
        binCount: finalBinCount,
        binWidth: Number.isFinite(finalBinWidth) && finalBinWidth > 0 ? finalBinWidth : 1,
        outlierCount: outliers.length,
        outlierPct: n > 0 ? ((outliers.length / n) * 100).toFixed(1) : "0.0"
      };
    } catch (err) {
      console.error("[HistogramStudio] Error calculating statistical profile:", err);
      return null;
    }
  }, [numericValues, manualBins]);

  const { binsData, peakBin } = useMemo(() => {
    try {
      if (!profile || profile.n === 0) return { binsData: [], peakBin: null };

      const { min, max, binCount, binWidth, n, mean, stdDev } = profile;

      const safeBinCount = Math.max(1, Math.min(50, binCount || 8));
      const safeBinWidth = Number.isFinite(binWidth) && binWidth > 0 ? binWidth : 1;

      const normalPdf = (x) => {
        if (!stdDev || stdDev <= 0.0001) return 0;
        return (
          (1 / (stdDev * Math.sqrt(2 * Math.PI))) *
          Math.exp(-0.5 * Math.pow((x - mean) / stdDev, 2))
        );
      };

      const bins = Array.from({ length: safeBinCount }, (_, i) => {
        const bStart = min + i * safeBinWidth;
        const bEnd = i === safeBinCount - 1 ? max : bStart + safeBinWidth;
        const mid = (bStart + bEnd) / 2;
        return {
          binIndex: i + 1,
          start: bStart,
          end: bEnd,
          midPoint: mid,
          range: `${bStart.toFixed(1)} – ${bEnd.toFixed(1)}`,
          shortRange: `${Math.round(bStart)}–${Math.round(bEnd)}`,
          count: 0,
          pct: 0,
          cumulativePct: 0,
          densityCurve: 0
        };
      });

      numericValues.forEach((val) => {
        let idx = Math.floor((val - min) / safeBinWidth);
        if (idx >= safeBinCount) idx = safeBinCount - 1;
        if (idx < 0) idx = 0;
        if (bins[idx]) {
          bins[idx].count++;
        }
      });

      let runningSum = 0;
      let maxC = -1;
      let peak = null;

      bins.forEach((b) => {
        runningSum += b.count;
        b.pct = n > 0 ? Number(((b.count / n) * 100).toFixed(1)) : 0;
        b.cumulativePct = n > 0 ? Number(((runningSum / n) * 100).toFixed(1)) : 0;
        b.densityCurve = Number((normalPdf(b.midPoint) * safeBinWidth * n).toFixed(1));

        if (b.count > maxC) {
          maxC = b.count;
          peak = b;
        }
      });

      return { binsData: bins, peakBin: peak || bins[0] || null };
    } catch (err) {
      console.error("[HistogramStudio] Error generating bin distribution:", err);
      return { binsData: [], peakBin: null };
    }
  }, [profile, numericValues]);

  const handleCopyTable = () => {
    if (!binsData.length) return;
    const header = "Bin Range\tCount\tPercentage\tCumulative %\n";
    const rows = binsData
      .map((b) => `${b.range}\t${b.count}\t${b.pct}%\t${b.cumulativePct}%`)
      .join("\n");
    navigator.clipboard?.writeText(header + rows);
    setCopiedTable(true);
    setTimeout(() => setCopiedTable(false), 2000);
  };

  if (!numericColumns || numericColumns.length === 0) {
    return (
      <div style={{ background: "#f8fafc", border: "1.5px dashed #cbd5e1", borderRadius: "12px", padding: "36px 20px", textAlign: "center", display: "flex", flexDirection: "column", alignItems: "center" }}>
        <AlertTriangle size={36} color="#d97706" />
        <h3 style={{ margin: "10px 0 6px", color: "#1e293b", fontSize: "16px" }}>
          No Numeric Columns Available
        </h3>
        <p style={{ color: "#64748b", fontSize: "13px", maxWidth: "440px", margin: 0 }}>
          Histograms require continuous quantitative data (integers or decimals) to group values into frequency intervals.
        </p>
      </div>
    );
  }

  if (numericValues.length < 10) {
    return (
      <div style={{ background: "#f8fafc", border: "1.5px dashed #cbd5e1", borderRadius: "12px", padding: "36px 20px", textAlign: "center", display: "flex", flexDirection: "column", alignItems: "center" }}>
        <Info size={36} color="#4f46e5" />
        <h3 style={{ margin: "10px 0 6px", color: "#1e293b", fontSize: "16px" }}>
          Histogram Not Recommended (Sample Too Small)
        </h3>
        <p style={{ color: "#64748b", fontSize: "13px", maxWidth: "460px", margin: "0 0 14px" }}>
          The selected column '{targetCol}' has only {numericValues.length} numeric observations. Histograms require at least 10 observations to construct meaningful frequency bins.
        </p>
        <div style={{ display: "flex", gap: "8px" }}>
          <span style={{ fontSize: "11.5px", fontWeight: "600", color: "#4338ca", background: "#eef2ff", border: "1px solid #c7d2fe", borderRadius: "16px", padding: "4px 10px" }}>✓ Table View Recommended</span>
          <span style={{ fontSize: "11.5px", fontWeight: "600", color: "#4338ca", background: "#eef2ff", border: "1px solid #c7d2fe", borderRadius: "16px", padding: "4px 10px" }}>✓ Bar Chart Recommended</span>
        </div>
      </div>
    );
  }

  const cleanColTitle = targetCol.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  const chartTitle = `${cleanColTitle} Frequency Distribution`;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "16px", width: "100%" }}>
      {/* 1. TOP HEADER & PROVENANCE CARD */}
      <div style={{ background: "linear-gradient(180deg, #fbfbfe 0%, #f5f3ff 100%)", border: "1px solid #ddd6fe", borderRadius: "12px", padding: "14px 18px", boxShadow: "0 2px 8px rgba(124, 58, 237, 0.05)" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: "10px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
            <div style={{ width: "36px", height: "36px", borderRadius: "10px", background: "#ede9fe", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>
              <Sparkles size={18} color="#7c3aed" />
            </div>
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                <span style={{ fontSize: "14px", fontWeight: "700", color: "#0f172a" }}>
                  AI Distribution Intelligence: {cleanColTitle}
                </span>
                <span style={{ fontSize: "11px", fontWeight: "700", background: "#ecfdf5", color: "#059669", border: "1px solid #a7f3d0", borderRadius: "12px", padding: "2px 8px" }}>
                  🟢 96% AI Confidence
                </span>
              </div>
              <p style={{ margin: "3px 0 0", fontSize: "12px", color: "#475569", lineHeight: 1.4 }}>
                Histogram selected because <strong>'{targetCol}'</strong> is a continuous numeric variable with {profile.n.toLocaleString()} records across a range of {profile.range.toFixed(1)} units.
              </p>
            </div>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <span style={{ fontSize: "12px", fontWeight: "600", color: "#64748b" }}>Measure:</span>
            <select
              value={targetCol}
              onChange={(e) => {
                setSelectedCol(e.target.value);
                if (onColumnChange) onColumnChange(e.target.value);
              }}
              style={{ fontSize: "12px", fontWeight: "600", color: "#1e293b", background: "#ffffff", border: "1px solid #cbd5e1", borderRadius: "6px", padding: "4px 8px", cursor: "pointer" }}
            >
              {numericColumns.map((c) => (
                <option key={c} value={c}>
                  # {c}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* 2. CONTROLS TOOLBAR */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "10px", background: "#ffffff", border: "1px solid #e2e8f0", borderRadius: "10px", padding: "8px 14px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "12px", flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
            <SlidersHorizontal size={14} color="#6366f1" />
            <span style={{ fontSize: "12px", fontWeight: "600", color: "#334155" }}>Bins:</span>
            <select
              value={manualBins}
              onChange={(e) => setManualBins(Number(e.target.value))}
              style={{ fontSize: "11.5px", fontWeight: "500", color: "#334155", background: "#f8fafc", border: "1px solid #cbd5e1", borderRadius: "5px", padding: "3px 6px" }}
            >
              <option value={0}>Auto Freedman ({profile.binCount} bins)</option>
              <option value={5}>5 Bins (Coarse)</option>
              <option value={8}>8 Bins</option>
              <option value={10}>10 Bins (Standard)</option>
              <option value={15}>15 Bins (Granular)</option>
              <option value={20}>20 Bins (Dense)</option>
            </select>
          </div>

          <label style={{ display: "flex", alignItems: "center", gap: "5px", fontSize: "11.5px", color: "#475569", cursor: "pointer", fontWeight: "500" }}>
            <input
              type="checkbox"
              checked={showMeanLine}
              onChange={(e) => setShowMeanLine(e.target.checked)}
              style={{ cursor: "pointer" }}
            />
            <span>Mean Line ({profile.mean.toFixed(1)})</span>
          </label>

          <label style={{ display: "flex", alignItems: "center", gap: "5px", fontSize: "11.5px", color: "#475569", cursor: "pointer", fontWeight: "500" }}>
            <input
              type="checkbox"
              checked={showMedianLine}
              onChange={(e) => setShowMedianLine(e.target.checked)}
              style={{ cursor: "pointer" }}
            />
            <span>Median Line ({profile.median.toFixed(1)})</span>
          </label>

          <label style={{ display: "flex", alignItems: "center", gap: "5px", fontSize: "11.5px", color: "#475569", cursor: "pointer", fontWeight: "500" }}>
            <input
              type="checkbox"
              checked={showDensityCurve}
              onChange={(e) => setShowDensityCurve(e.target.checked)}
              style={{ cursor: "pointer" }}
            />
            <span>Gaussian Fit</span>
          </label>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <button
            type="button"
            onClick={handleCopyTable}
            style={{ display: "inline-flex", alignItems: "center", gap: "5px", fontSize: "11.5px", fontWeight: "600", color: "#4f46e5", background: "#eef2ff", border: "1px solid #c7d2fe", borderRadius: "6px", padding: "4px 9px", cursor: "pointer" }}
            title="Copy frequency table data to clipboard"
          >
            {copiedTable ? <CheckCircle2 size={13} color="#059669" /> : <Table size={13} />}
            <span>{copiedTable ? "Copied Table!" : "Copy Frequencies"}</span>
          </button>
        </div>
      </div>

      {/* 3. MAIN WORKSPACE: CHART (LEFT) + STATISTICS PANEL (RIGHT) */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 280px", gap: "16px", alignItems: "stretch" }}>
        <div style={{ background: "#ffffff", border: "1px solid #e2e8f0", borderRadius: "12px", padding: "16px", boxShadow: "0 1px 3px rgba(0,0,0,0.02)" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
            <h4 style={{ margin: 0, fontSize: "14px", fontWeight: "700", color: "#1e293b" }}>
              {chartTitle}
            </h4>
            <span style={{ fontSize: "11px", color: "#64748b" }}>
              Bin Width (h): <strong>{profile.binWidth.toFixed(2)}</strong>
            </span>
          </div>

          <div style={{ width: "100%", height: "380px" }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={binsData} margin={{ top: 20, right: 35, left: 35, bottom: 65 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
                <XAxis
                  dataKey="shortRange"
                  tick={{ fontSize: 11, fill: "#64748b" }}
                  interval={0}
                  angle={-15}
                  textAnchor="end"
                  height={45}
                >
                  <Label
                    value={cleanColTitle}
                    position="insideBottom"
                    offset={-15}
                    style={{ textAnchor: "middle", fill: "#334155", fontSize: 13, fontWeight: "bold" }}
                  />
                </XAxis>
                <YAxis
                  tick={{ fontSize: 11, fill: "#64748b" }}
                >
                  <Label
                    value="Frequency"
                    angle={-90}
                    position="insideLeft"
                    offset={-15}
                    style={{ textAnchor: "middle", fill: "#334155", fontSize: 13, fontWeight: "bold" }}
                  />
                </YAxis>
                <Tooltip content={<CustomHistogramTooltip targetCol={cleanColTitle} />} />

                <Bar
                  dataKey="count"
                  name="Observed Count"
                  fill="#6366f1"
                  radius={[5, 5, 0, 0]}
                  isAnimationActive={true}
                  animationDuration={600}
                >
                  {binsData.map((entry, index) => (
                    <Cell
                      key={`cell-${index}`}
                      fill={entry === peakBin ? "#4f46e5" : "#818cf8"}
                      stroke={entry === peakBin ? "#3730a3" : "#6366f1"}
                      strokeWidth={1}
                    />
                  ))}
                </Bar>

                {showMeanLine && peakBin && Number.isFinite(peakBin.count) && profile?.mean !== undefined && (
                  <ReferenceLine
                    y={Math.max(0, peakBin.count * 0.9)}
                    stroke="#dc2626"
                    strokeDasharray="4 4"
                    label={{
                      value: `Mean: ${Number(profile.mean).toFixed(1)}`,
                      fill: "#dc2626",
                      fontSize: 11,
                      position: "top"
                    }}
                  />
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* RIGHT: DESCRIPTIVE STATISTICS PANEL */}
        <div style={{ background: "#ffffff", border: "1px solid #e2e8f0", borderRadius: "12px", padding: "16px", display: "flex", flexDirection: "column" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "6px", marginBottom: "12px" }}>
            <Activity size={16} color="#4f46e5" />
            <h4 style={{ margin: 0, fontSize: "13.5px", fontWeight: "700", color: "#0f172a" }}>
              Descriptive Statistics
            </h4>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "8px" }}>
            <div style={{ background: "#f8fafc", border: "1px solid #f1f5f9", borderRadius: "8px", padding: "8px", display: "flex", flexDirection: "column" }}>
              <span style={{ fontSize: "10.5px", color: "#64748b", fontWeight: "600" }}>Mean (μ)</span>
              <span style={{ fontSize: "13px", fontWeight: "700", color: "#0f172a", marginTop: "2px" }}>{Number(profile?.mean || 0).toFixed(2)}</span>
            </div>
            <div style={{ background: "#f8fafc", border: "1px solid #f1f5f9", borderRadius: "8px", padding: "8px", display: "flex", flexDirection: "column" }}>
              <span style={{ fontSize: "10.5px", color: "#64748b", fontWeight: "600" }}>Median</span>
              <span style={{ fontSize: "13px", fontWeight: "700", color: "#0f172a", marginTop: "2px" }}>{Number(profile?.median || 0).toFixed(2)}</span>
            </div>
            <div style={{ background: "#f8fafc", border: "1px solid #f1f5f9", borderRadius: "8px", padding: "8px", display: "flex", flexDirection: "column" }}>
              <span style={{ fontSize: "10.5px", color: "#64748b", fontWeight: "600" }}>Std Dev (σ)</span>
              <span style={{ fontSize: "13px", fontWeight: "700", color: "#0f172a", marginTop: "2px" }}>{Number(profile?.stdDev || 0).toFixed(2)}</span>
            </div>
            <div style={{ background: "#f8fafc", border: "1px solid #f1f5f9", borderRadius: "8px", padding: "8px", display: "flex", flexDirection: "column" }}>
              <span style={{ fontSize: "10.5px", color: "#64748b", fontWeight: "600" }}>Variance (σ²)</span>
              <span style={{ fontSize: "13px", fontWeight: "700", color: "#0f172a", marginTop: "2px" }}>{Number(profile?.variance || 0).toFixed(1)}</span>
            </div>
            <div style={{ background: "#f8fafc", border: "1px solid #f1f5f9", borderRadius: "8px", padding: "8px", display: "flex", flexDirection: "column" }}>
              <span style={{ fontSize: "10.5px", color: "#64748b", fontWeight: "600" }}>Minimum</span>
              <span style={{ fontSize: "13px", fontWeight: "700", color: "#0f172a", marginTop: "2px" }}>{Number(profile?.min || 0).toLocaleString()}</span>
            </div>
            <div style={{ background: "#f8fafc", border: "1px solid #f1f5f9", borderRadius: "8px", padding: "8px", display: "flex", flexDirection: "column" }}>
              <span style={{ fontSize: "10.5px", color: "#64748b", fontWeight: "600" }}>Maximum</span>
              <span style={{ fontSize: "13px", fontWeight: "700", color: "#0f172a", marginTop: "2px" }}>{Number(profile?.max || 0).toLocaleString()}</span>
            </div>
            <div style={{ background: "#f8fafc", border: "1px solid #f1f5f9", borderRadius: "8px", padding: "8px", display: "flex", flexDirection: "column" }}>
              <span style={{ fontSize: "10.5px", color: "#64748b", fontWeight: "600" }}>Total Range</span>
              <span style={{ fontSize: "13px", fontWeight: "700", color: "#0f172a", marginTop: "2px" }}>{Number(profile?.range || 0).toFixed(1)}</span>
            </div>
            <div style={{ background: "#f8fafc", border: "1px solid #f1f5f9", borderRadius: "8px", padding: "8px", display: "flex", flexDirection: "column" }}>
              <span style={{ fontSize: "10.5px", color: "#64748b", fontWeight: "600" }}>Records (N)</span>
              <span style={{ fontSize: "13px", fontWeight: "700", color: "#0f172a", marginTop: "2px" }}>{Number(profile?.n || 0).toLocaleString()}</span>
            </div>
          </div>

          <div style={{ marginTop: "14px", paddingTop: "12px", borderTop: "1px solid #e2e8f0" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px" }}>
              <span style={{ fontSize: "11.5px", fontWeight: "600", color: "#64748b" }}>Shape:</span>
              <span style={{ fontSize: "11px", fontWeight: "700", color: profile.shapeColor, background: "#f0fdf4", padding: "2px 8px", borderRadius: "10px", border: `1px solid #bbf7d0` }}>
                {profile.shape}
              </span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: "11.5px", color: "#475569" }}>
              <span>Modal Peak:</span>
              <strong>{peakBin?.range || "N/A"} ({peakBin?.count} rows)</strong>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: "11.5px", color: "#475569", marginTop: "4px" }}>
              <span>Outliers (&gt; 1.5 IQR):</span>
              <strong style={{ color: profile.outlierCount > 0 ? "#ea580c" : "#059669" }}>
                {profile.outlierCount} records ({profile.outlierPct}%)
              </strong>
            </div>
          </div>
        </div>
      </div>

      {/* 4. FREQUENCY TABLE */}
      <div style={{ background: "#ffffff", border: "1px solid #e2e8f0", borderRadius: "12px", padding: "14px 16px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
            <Table size={14} color="#6366f1" />
            <span style={{ fontSize: "12.5px", fontWeight: "700", color: "#1e293b" }}>
              Dynamic Frequency Table ({binsData.length} Bins, Width: {profile.binWidth.toFixed(1)})
            </span>
          </div>
          <span style={{ fontSize: "11px", color: "#64748b" }}>
            Height of each bar equals total records in interval
          </span>
        </div>

        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12px", textAlign: "left" }}>
            <thead>
              <tr style={{ background: "#f8fafc", borderBottom: "1.5px solid #e2e8f0" }}>
                <th style={{ padding: "7px 10px", fontSize: "11px", fontWeight: "700", color: "#475569" }}>Bin Range</th>
                <th style={{ padding: "7px 10px", fontSize: "11px", fontWeight: "700", color: "#475569" }}>Frequency (Count)</th>
                <th style={{ padding: "7px 10px", fontSize: "11px", fontWeight: "700", color: "#475569" }}>Percentage (%)</th>
                <th style={{ padding: "7px 10px", fontSize: "11px", fontWeight: "700", color: "#475569" }}>Cumulative (%)</th>
                <th style={{ padding: "7px 10px", fontSize: "11px", fontWeight: "700", color: "#475569" }}>Density Bar</th>
              </tr>
            </thead>
            <tbody>
              {binsData.map((bin) => {
                const isPeak = bin === peakBin;
                return (
                  <tr key={bin.binIndex} style={{ borderBottom: "1px solid #f1f5f9", background: isPeak ? "#eef2ff" : "#ffffff" }}>
                    <td style={{ padding: "7px 10px", fontWeight: isPeak ? "700" : "500", color: isPeak ? "#4338ca" : "#1e293b" }}>
                      {bin.range} {isPeak && <span style={{ fontSize: "9.5px", fontWeight: "700", background: "#4f46e5", color: "#ffffff", borderRadius: "8px", padding: "1px 5px", marginLeft: "4px" }}>Peak</span>}
                    </td>
                    <td style={{ padding: "7px 10px", fontWeight: "600", color: "#334155" }}>{bin.count}</td>
                    <td style={{ padding: "7px 10px", color: "#334155" }}>{bin.pct}%</td>
                    <td style={{ padding: "7px 10px", color: "#334155" }}>{bin.cumulativePct}%</td>
                    <td style={{ padding: "7px 10px", color: "#334155" }}>
                      <div style={{ background: "#e2e8f0", borderRadius: "4px", width: "100px", height: "6px", overflow: "hidden" }}>
                        <div
                          style={{
                            background: isPeak ? "#4f46e5" : "#6366f1",
                            width: `${(bin.count / (peakBin?.count || 1)) * 100}%`,
                            height: "100%"
                          }}
                        />
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* 5. AGENTIC INSIGHTS & BUSINESS INTERPRETATION */}
      <div style={{ background: "linear-gradient(180deg, #f0fdf4 0%, #ecfdf5 100%)", border: "1px solid #a7f3d0", borderRadius: "12px", padding: "16px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "10px" }}>
          <TrendingUp size={16} color="#059669" />
          <span style={{ fontSize: "13.5px", fontWeight: "700", color: "#065f46" }}>
            Autonomous Statistical Insights & Business Interpretation
          </span>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "16px" }}>
          <div>
            <span style={{ fontSize: "12px", fontWeight: "700", color: "#065f46" }}>📊 Core Distribution Observations</span>
            <ul style={{ margin: "6px 0 0", paddingLeft: "16px", fontSize: "12px", color: "#047857", lineHeight: 1.5 }}>
              <li>
                <strong>Central Tendency:</strong> Mean value is <strong>{profile.mean.toFixed(2)}</strong> while median is <strong>{profile.median.toFixed(2)}</strong>, confirming a {profile.shape.toLowerCase()} profile.
              </li>
              <li>
                <strong>Cohort Concentration:</strong> The highest frequency interval is <strong>{peakBin?.range}</strong> containing <strong>{peakBin?.count} records ({peakBin?.pct}% of dataset)</strong>.
              </li>
              <li>
                <strong>Dispersion Spread:</strong> Standard deviation of {profile.stdDev.toFixed(2)} indicates {profile.stdDev / profile.mean < 0.3 ? "tight, low-variance cluster around the mean" : "wide variance spread across subjects"}.
              </li>
            </ul>
          </div>

          <div>
            <span style={{ fontSize: "12px", fontWeight: "700", color: "#065f46" }}>💼 Business Directives & Next Steps</span>
            <ul style={{ margin: "6px 0 0", paddingLeft: "16px", fontSize: "12px", color: "#047857", lineHeight: 1.5 }}>
              <li>
                <strong>Primary Segment Alignment:</strong> Prioritize operational focus and resource allocation to cohorts within the <strong>{peakBin?.range}</strong> threshold.
              </li>
              {profile.outlierCount > 0 ? (
                <li>
                  <strong>Outlier Audit:</strong> <strong>{profile.outlierCount} anomalous records ({profile.outlierPct}%)</strong> fall outside standard boundaries. Review flagged tail records to eliminate data skew.
                </li>
              ) : (
                <li>
                  <strong>Clean Boundary Conformity:</strong> Zero extreme outliers detected across the entire numeric domain, ensuring safe predictive modeling.
                </li>
              )}
              <li>
                <strong>Cross-Dimensional Partition:</strong> Segment this distribution by categorical groups (e.g. Department, Status, or Region) to uncover sub-cohort variances.
              </li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}

function CustomHistogramTooltip({ active, payload, targetCol }) {
  if (!active || !payload || !payload.length) return null;
  const data = payload[0].payload;

  return (
    <div
      style={{
        background: "#0f172a",
        color: "#ffffff",
        padding: "10px 14px",
        borderRadius: "8px",
        boxShadow: "0 10px 25px -5px rgba(0,0,0,0.3)",
        fontSize: "12px",
        lineHeight: 1.4,
        border: "1px solid #334155",
        minWidth: "180px"
      }}
    >
      <div style={{ fontWeight: "700", color: "#cbd5e1", marginBottom: "6px", borderBottom: "1px solid #334155", paddingBottom: "4px" }}>
        📶 {targetCol}: {data.range}
      </div>
      <div style={{ display: "flex", justifyContent: "space-between", gap: "10px" }}>
        <span style={{ color: "#94a3b8" }}>Frequency Count:</span>
        <strong style={{ color: "#ffffff" }}>{data.count} records</strong>
      </div>
      <div style={{ display: "flex", justifyContent: "space-between", gap: "10px", marginTop: "3px" }}>
        <span style={{ color: "#94a3b8" }}>Share of Total:</span>
        <strong style={{ color: "#38bdf8" }}>{data.pct}%</strong>
      </div>
      <div style={{ display: "flex", justifyContent: "space-between", gap: "10px", marginTop: "3px" }}>
        <span style={{ color: "#94a3b8" }}>Cumulative Density:</span>
        <strong style={{ color: "#a78bfa" }}>{data.cumulativePct}%</strong>
      </div>
    </div>
  );
}

/* =====================================================
   GLOBAL ANALYTICS FILTER BAR COMPONENT
===================================================== */

function GlobalAnalyticsFilterBar({
  search,
  onSearchChange,
  dateRange,
  onDateRangeChange,
  dateColumns = [],
  numericFilters = {},
  onNumericFilterChange,
  onRemoveNumericFilter,
  numericColumns = [],
  numericDomains = {},
  categoricalFilters = {},
  onCategoricalFilterChange,
  onRemoveCategoricalFilter,
  categoricalColumns = [],
  uniqueCategoricalValues = {},
  totalRecords = 0,
  filteredRecords = 0,
  onResetFilters,
  savedPresets = [],
  onSavePreset,
  onApplyPreset,
  onDeletePreset,
  isCombinedView = false,
}) {
  const [activePopover, setActivePopover] = useState(null); // 'date' | 'numeric' | 'categorical' | 'presets' | null
  const [selectedNumCol, setSelectedNumCol] = useState(numericColumns[0] || "");
  const [numMinInput, setNumMinInput] = useState("");
  const [numMaxInput, setNumMaxInput] = useState("");
  const [selectedCatCol, setSelectedCatCol] = useState(categoricalColumns[0] || "");
  const [catSearch, setCatSearch] = useState("");
  const [presetNameInput, setPresetNameInput] = useState("");
  const [showSavePresetInput, setShowSavePresetInput] = useState(false);

  useEffect(() => {
    if (numericColumns.length > 0 && (!selectedNumCol || !numericColumns.includes(selectedNumCol))) {
      setSelectedNumCol(numericColumns[0]);
    }
  }, [numericColumns]);

  useEffect(() => {
    if (categoricalColumns.length > 0 && (!selectedCatCol || !categoricalColumns.includes(selectedCatCol))) {
      setSelectedCatCol(categoricalColumns[0]);
    }
  }, [categoricalColumns]);

  useEffect(() => {
    if (selectedNumCol && numericFilters[selectedNumCol]) {
      setNumMinInput(numericFilters[selectedNumCol].min ?? "");
      setNumMaxInput(numericFilters[selectedNumCol].max ?? "");
    } else {
      setNumMinInput("");
      setNumMaxInput("");
    }
  }, [selectedNumCol, numericFilters]);

  const hasSearch = !!(search || "").trim();
  const hasDate = !!(dateRange?.column && (dateRange.start || dateRange.end));
  const activeNumCols = Object.keys(numericFilters || {}).filter(
    (k) => numericFilters[k] && (numericFilters[k].min !== "" || numericFilters[k].max !== "")
  );
  const activeCatCols = Object.keys(categoricalFilters || {}).filter(
    (k) => categoricalFilters[k] && categoricalFilters[k].length > 0
  );
  const totalActiveCount = (hasSearch ? 1 : 0) + (hasDate ? 1 : 0) + activeNumCols.length + activeCatCols.length;

  const percentFiltered = totalRecords > 0 ? Math.round((filteredRecords / totalRecords) * 100) : 100;

  const handleApplyNumeric = () => {
    if (!selectedNumCol) return;
    onNumericFilterChange(selectedNumCol, numMinInput, numMaxInput);
    setActivePopover(null);
  };

  const handleClearSelectedNumeric = () => {
    if (!selectedNumCol) return;
    onRemoveNumericFilter(selectedNumCol);
    setNumMinInput("");
    setNumMaxInput("");
    setActivePopover(null);
  };

  const handleToggleCatValue = (col, val) => {
    const cur = categoricalFilters[col] || [];
    let next;
    if (cur.includes(val)) {
      next = cur.filter((x) => x !== val);
    } else {
      next = [...cur, val];
    }
    onCategoricalFilterChange(col, next);
  };

  const handleSelectAllCatValues = (col) => {
    const list = (uniqueCategoricalValues[col] || []).map((x) => x.value);
    onCategoricalFilterChange(col, list);
  };

  const handleDeselectAllCatValues = (col) => {
    onCategoricalFilterChange(col, []);
  };

  const handleSaveCurrentPreset = () => {
    if (!presetNameInput.trim()) return;
    onSavePreset(presetNameInput.trim());
    setPresetNameInput("");
    setShowSavePresetInput(false);
    setActivePopover(null);
  };

  return (
    <div className="global-filter-bar-container">
      {/* Popover Backdrop Click-Catcher */}
      {activePopover && (
        <div className="filter-popover-backdrop" onClick={() => setActivePopover(null)} />
      )}

      {/* Main Bar */}
      <div className="global-filter-bar">
        {/* Left: Branding & Search */}
        <div className="filter-bar-left">
          <div className="filter-bar-badge">
            <Filter size={13} style={{ color: "#4f46e5" }} />
            <span>Filters</span>
            {totalActiveCount > 0 && (
              <span className="filter-count-pill">{totalActiveCount}</span>
            )}
          </div>

          {/* Search Box */}
          <div className="filter-search-box">
            <Search size={14} className="filter-search-icon" />
            <input
              type="text"
              className="filter-search-input"
              placeholder={isCombinedView ? "Search datasets by name or format..." : "Search records across all attributes..."}
              value={search}
              onChange={(e) => onSearchChange(e.target.value)}
            />
            {search && (
              <button
                type="button"
                className="filter-search-clear-btn"
                onClick={() => onSearchChange("")}
                title="Clear search"
              >
                <X size={12} />
              </button>
            )}
          </div>
        </div>

        {/* Center: Filter Triggers */}
        <div className="filter-bar-center">
          {/* 1. Date Range Trigger */}
          {dateColumns.length > 0 && (
            <div className="filter-trigger-wrap">
              <button
                type="button"
                className={`filter-trigger-btn ${hasDate ? "active" : ""}`}
                onClick={() => setActivePopover(activePopover === "date" ? null : "date")}
              >
                <Calendar size={13} />
                <span>Date Range</span>
                {hasDate && <span className="filter-dot-active" />}
                <ChevronDown size={11} />
              </button>

              {activePopover === "date" && (
                <div className="filter-popover" style={{ width: "310px" }}>
                  <div className="filter-popover-header">
                    <span className="popover-title">Date Range Filter</span>
                    <button type="button" className="popover-close-btn" onClick={() => setActivePopover(null)}>
                      <X size={12} />
                    </button>
                  </div>
                  <div className="filter-popover-body">
                    {dateColumns.length > 1 && (
                      <div className="popover-field">
                        <label className="popover-label">Date Column</label>
                        <select
                          className="popover-select"
                          value={dateRange.column || dateColumns[0]}
                          onChange={(e) => onDateRangeChange({ ...dateRange, column: e.target.value })}
                        >
                          {dateColumns.map((c) => (
                            <option key={c} value={c}>
                              {c}
                            </option>
                          ))}
                        </select>
                      </div>
                    )}
                    <div className="popover-row">
                      <div className="popover-field">
                        <label className="popover-label">Start Date</label>
                        <input
                          type="date"
                          className="popover-input"
                          value={dateRange.start || ""}
                          onChange={(e) =>
                            onDateRangeChange({
                              ...dateRange,
                              column: dateRange.column || dateColumns[0],
                              start: e.target.value,
                            })
                          }
                        />
                      </div>
                      <div className="popover-field">
                        <label className="popover-label">End Date</label>
                        <input
                          type="date"
                          className="popover-input"
                          value={dateRange.end || ""}
                          onChange={(e) =>
                            onDateRangeChange({
                              ...dateRange,
                              column: dateRange.column || dateColumns[0],
                              end: e.target.value,
                            })
                          }
                        />
                      </div>
                    </div>

                    <div className="popover-quick-chips">
                      <button
                        type="button"
                        className="popover-chip-btn"
                        onClick={() => {
                          const now = new Date();
                          const past30 = new Date(now.getTime() - 30 * 24 * 60 * 60 * 1000);
                          onDateRangeChange({
                            column: dateRange.column || dateColumns[0],
                            start: past30.toISOString().split("T")[0],
                            end: now.toISOString().split("T")[0],
                          });
                        }}
                      >
                        Last 30 Days
                      </button>
                      <button
                        type="button"
                        className="popover-chip-btn"
                        onClick={() => {
                          const now = new Date();
                          const past90 = new Date(now.getTime() - 90 * 24 * 60 * 60 * 1000);
                          onDateRangeChange({
                            column: dateRange.column || dateColumns[0],
                            start: past90.toISOString().split("T")[0],
                            end: now.toISOString().split("T")[0],
                          });
                        }}
                      >
                        Last 90 Days
                      </button>
                      <button
                        type="button"
                        className="popover-chip-btn"
                        onClick={() => {
                          const now = new Date();
                          const ytd = new Date(now.getFullYear(), 0, 1);
                          onDateRangeChange({
                            column: dateRange.column || dateColumns[0],
                            start: ytd.toISOString().split("T")[0],
                            end: now.toISOString().split("T")[0],
                          });
                        }}
                      >
                        Year to Date
                      </button>
                    </div>

                    {hasDate && (
                      <button
                        type="button"
                        className="popover-clear-btn"
                        onClick={() => onDateRangeChange({ start: "", end: "", column: dateColumns[0] || "" })}
                      >
                        Clear Date Range
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 2. Numeric Range Trigger */}
          {numericColumns.length > 0 && (
            <div className="filter-trigger-wrap">
              <button
                type="button"
                className={`filter-trigger-btn ${activeNumCols.length > 0 ? "active" : ""}`}
                onClick={() => setActivePopover(activePopover === "numeric" ? null : "numeric")}
              >
                <Hash size={13} />
                <span>Numeric</span>
                {activeNumCols.length > 0 && (
                  <span className="filter-count-pill">{activeNumCols.length}</span>
                )}
                <ChevronDown size={11} />
              </button>

              {activePopover === "numeric" && (
                <div className="filter-popover" style={{ width: "290px" }}>
                  <div className="filter-popover-header">
                    <span className="popover-title">Numeric Range Filter</span>
                    <button type="button" className="popover-close-btn" onClick={() => setActivePopover(null)}>
                      <X size={12} />
                    </button>
                  </div>
                  <div className="filter-popover-body">
                    <div className="popover-field">
                      <label className="popover-label">Select Measure</label>
                      <select
                        className="popover-select"
                        value={selectedNumCol}
                        onChange={(e) => setSelectedNumCol(e.target.value)}
                      >
                        {numericColumns.map((c) => (
                          <option key={c} value={c}>
                            {c} {numericFilters[c] ? "●" : ""}
                          </option>
                        ))}
                      </select>
                    </div>

                    {numericDomains[selectedNumCol] && (
                      <div className="popover-extent-info">
                        Dataset Range: <strong>{numericDomains[selectedNumCol].min.toLocaleString()}</strong> to{" "}
                        <strong>{numericDomains[selectedNumCol].max.toLocaleString()}</strong>
                      </div>
                    )}

                    <div className="popover-row">
                      <div className="popover-field">
                        <label className="popover-label">Minimum</label>
                        <input
                          type="number"
                          className="popover-input"
                          placeholder={numericDomains[selectedNumCol]?.min ?? "Min"}
                          value={numMinInput}
                          onChange={(e) => setNumMinInput(e.target.value)}
                        />
                      </div>
                      <div className="popover-field">
                        <label className="popover-label">Maximum</label>
                        <input
                          type="number"
                          className="popover-input"
                          placeholder={numericDomains[selectedNumCol]?.max ?? "Max"}
                          value={numMaxInput}
                          onChange={(e) => setNumMaxInput(e.target.value)}
                        />
                      </div>
                    </div>

                    <div className="popover-action-btns">
                      <button type="button" className="popover-btn primary" onClick={handleApplyNumeric}>
                        Apply Range
                      </button>
                      {numericFilters[selectedNumCol] && (
                        <button type="button" className="popover-btn danger" onClick={handleClearSelectedNumeric}>
                          Remove
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 3. Categorical Filter Trigger */}
          {categoricalColumns.length > 0 && (
            <div className="filter-trigger-wrap">
              <button
                type="button"
                className={`filter-trigger-btn ${activeCatCols.length > 0 ? "active" : ""}`}
                onClick={() => setActivePopover(activePopover === "categorical" ? null : "categorical")}
              >
                <Layers size={13} />
                <span>Categories</span>
                {activeCatCols.length > 0 && (
                  <span className="filter-count-pill">{activeCatCols.length}</span>
                )}
                <ChevronDown size={11} />
              </button>

              {activePopover === "categorical" && (
                <div className="filter-popover" style={{ width: "300px" }}>
                  <div className="filter-popover-header">
                    <span className="popover-title">Categorical Filter</span>
                    <button type="button" className="popover-close-btn" onClick={() => setActivePopover(null)}>
                      <X size={12} />
                    </button>
                  </div>
                  <div className="filter-popover-body">
                    <div className="popover-field">
                      <label className="popover-label">Select Dimension</label>
                      <select
                        className="popover-select"
                        value={selectedCatCol}
                        onChange={(e) => {
                          setSelectedCatCol(e.target.value);
                          setCatSearch("");
                        }}
                      >
                        {categoricalColumns.map((c) => (
                          <option key={c} value={c}>
                            {c} {categoricalFilters[c]?.length ? `(${categoricalFilters[c].length})` : ""}
                          </option>
                        ))}
                      </select>
                    </div>

                    {(uniqueCategoricalValues[selectedCatCol] || []).length > 5 && (
                      <div className="popover-field">
                        <input
                          type="text"
                          className="popover-input"
                          placeholder="Search categories..."
                          value={catSearch}
                          onChange={(e) => setCatSearch(e.target.value)}
                        />
                      </div>
                    )}

                    <div className="popover-checklist-header">
                      <span>Values ({(uniqueCategoricalValues[selectedCatCol] || []).length})</span>
                      <div style={{ display: "flex", gap: "6px" }}>
                        <button
                          type="button"
                          className="popover-link-btn"
                          onClick={() => handleSelectAllCatValues(selectedCatCol)}
                        >
                          Select All
                        </button>
                        <span>•</span>
                        <button
                          type="button"
                          className="popover-link-btn"
                          onClick={() => handleDeselectAllCatValues(selectedCatCol)}
                        >
                          Clear
                        </button>
                      </div>
                    </div>

                    <div className="popover-checklist-scroll">
                      {(uniqueCategoricalValues[selectedCatCol] || [])
                        .filter((item) => !catSearch || item.value.toLowerCase().includes(catSearch.toLowerCase()))
                        .map((item) => {
                          const isChecked = (categoricalFilters[selectedCatCol] || []).includes(item.value);
                          return (
                            <label key={item.value} className="popover-checkbox-row">
                              <input
                                type="checkbox"
                                checked={isChecked}
                                onChange={() => handleToggleCatValue(selectedCatCol, item.value)}
                              />
                              <span className="popover-check-text">{item.value}</span>
                              <span className="popover-check-count">{item.count}</span>
                            </label>
                          );
                        })}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 4. Saved Presets Dropdown */}
          <div className="filter-trigger-wrap">
            <button
              type="button"
              className={`filter-trigger-btn ${savedPresets.length > 0 ? "preset-btn" : ""}`}
              onClick={() => setActivePopover(activePopover === "presets" ? null : "presets")}
            >
              <Bookmark size={13} />
              <span>Presets</span>
              {savedPresets.length > 0 && <span className="filter-count-pill">{savedPresets.length}</span>}
              <ChevronDown size={11} />
            </button>

            {activePopover === "presets" && (
              <div className="filter-popover" style={{ width: "310px" }}>
                <div className="filter-popover-header">
                  <span className="popover-title">Saved Filter Presets</span>
                  <button type="button" className="popover-close-btn" onClick={() => setActivePopover(null)}>
                    <X size={12} />
                  </button>
                </div>
                <div className="filter-popover-body">
                  {!showSavePresetInput ? (
                    <button
                      type="button"
                      className="popover-save-current-btn"
                      onClick={() => setShowSavePresetInput(true)}
                      disabled={totalActiveCount === 0}
                      title={totalActiveCount === 0 ? "Apply at least 1 filter first to save a preset" : "Save active filters as preset"}
                    >
                      <Plus size={13} />
                      <span>Save Current Filters as Preset</span>
                    </button>
                  ) : (
                    <div className="popover-save-form">
                      <input
                        type="text"
                        className="popover-input"
                        placeholder="Preset Name (e.g., 'Q3 West Coast')"
                        value={presetNameInput}
                        onChange={(e) => setPresetNameInput(e.target.value)}
                        autoFocus
                      />
                      <div style={{ display: "flex", gap: "6px", marginTop: "6px" }}>
                        <button
                          type="button"
                          className="popover-btn primary"
                          onClick={handleSaveCurrentPreset}
                          disabled={!presetNameInput.trim()}
                        >
                          Save
                        </button>
                        <button
                          type="button"
                          className="popover-btn"
                          onClick={() => {
                            setShowSavePresetInput(false);
                            setPresetNameInput("");
                          }}
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}

                  <div className="popover-section-label">Your Saved Presets</div>
                  {savedPresets.length === 0 ? (
                    <div className="popover-empty-notice">No saved presets yet. Filter data and click save!</div>
                  ) : (
                    <div className="popover-presets-list">
                      {savedPresets.map((preset) => (
                        <div key={preset.id} className="popover-preset-item">
                          <div className="preset-item-info">
                            <div className="preset-name">{preset.name}</div>
                            <div className="preset-meta">
                              {preset.filters.search && `Search: "${preset.filters.search}" • `}
                              {Object.keys(preset.filters.numeric || {}).length > 0 &&
                                `${Object.keys(preset.filters.numeric).length} numeric • `}
                              {Object.keys(preset.filters.categorical || {}).length > 0 &&
                                `${Object.keys(preset.filters.categorical).length} cat`}
                            </div>
                          </div>
                          <div className="preset-item-actions">
                            <button
                              type="button"
                              className="preset-apply-btn"
                              onClick={() => {
                                onApplyPreset(preset);
                                setActivePopover(null);
                              }}
                            >
                              Apply
                            </button>
                            <button
                              type="button"
                              className="preset-delete-btn"
                              onClick={() => onDeletePreset(preset.id)}
                              title="Delete preset"
                            >
                              <Trash2 size={12} />
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* System Quick Presets */}
                  <div className="popover-section-label">Quick Smart Presets</div>
                  <div className="popover-quick-chips">
                    <button
                      type="button"
                      className="popover-chip-btn"
                      onClick={() => {
                        if (numericColumns.length > 0) {
                          const col = numericColumns[0];
                          const dom = numericDomains[col];
                          if (dom) {
                            const medianApprox = dom.min + (dom.max - dom.min) * 0.5;
                            onNumericFilterChange(col, Math.round(medianApprox), "");
                            setActivePopover(null);
                          }
                        }
                      }}
                    >
                      ⚡ Above 50% ({numericColumns[0] || "Measure"})
                    </button>
                    <button
                      type="button"
                      className="popover-chip-btn"
                      onClick={() => {
                        if (numericColumns.length > 0) {
                          const col = numericColumns[0];
                          const dom = numericDomains[col];
                          if (dom) {
                            const top25 = dom.min + (dom.max - dom.min) * 0.75;
                            onNumericFilterChange(col, Math.round(top25), "");
                            setActivePopover(null);
                          }
                        }
                      }}
                    >
                      🏆 Top 25% Records
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* 5. Reset All Button */}
          {totalActiveCount > 0 && (
            <button
              type="button"
              className="filter-reset-btn"
              onClick={onResetFilters}
              title="Reset all filters to default"
            >
              <RotateCcw size={12} />
              <span>Reset</span>
            </button>
          )}
        </div>

        {/* Right: Telemetry Badge */}
        <div className="filter-bar-right">
          <div
            className={`filter-telemetry-badge ${percentFiltered === 100 ? "full" : percentFiltered > 15 ? "filtered" : "low"}`}
            title={`${filteredRecords} rows match the active filter criteria`}
          >
            <div className="telemetry-dot" />
            <span>
              <strong>{filteredRecords.toLocaleString()}</strong> / {totalRecords.toLocaleString()} rows
            </span>
            <span className="telemetry-pct">({percentFiltered}%)</span>
          </div>
        </div>
      </div>

      {/* Active Filter Chips Row */}
      {totalActiveCount > 0 && (
        <div className="active-filter-chips-bar">
          <span className="active-chips-label">Active Filters:</span>

          {hasSearch && (
            <div className="active-filter-chip">
              <span className="chip-key">Search:</span>
              <span className="chip-val">"{search}"</span>
              <button type="button" className="chip-remove-btn" onClick={() => onSearchChange("")}>
                <X size={11} />
              </button>
            </div>
          )}

          {hasDate && (
            <div className="active-filter-chip">
              <span className="chip-key">Date:</span>
              <span className="chip-val">
                {dateRange.start || "..."} → {dateRange.end || "..."}
              </span>
              <button
                type="button"
                className="chip-remove-btn"
                onClick={() => onDateRangeChange({ start: "", end: "", column: dateColumns[0] || "" })}
              >
                <X size={11} />
              </button>
            </div>
          )}

          {activeNumCols.map((col) => {
            const r = numericFilters[col];
            const text = `${r.min !== "" ? `≥ ${r.min}` : ""}${r.min !== "" && r.max !== "" ? " & " : ""}${r.max !== "" ? `≤ ${r.max}` : ""}`;
            return (
              <div key={col} className="active-filter-chip">
                <span className="chip-key">{col}:</span>
                <span className="chip-val">{text}</span>
                <button type="button" className="chip-remove-btn" onClick={() => onRemoveNumericFilter(col)}>
                  <X size={11} />
                </button>
              </div>
            );
          })}

          {activeCatCols.map((col) => {
            const list = categoricalFilters[col];
            const text = list.length <= 2 ? list.join(", ") : `${list.slice(0, 2).join(", ")} +${list.length - 2}`;
            return (
              <div key={col} className="active-filter-chip">
                <span className="chip-key">{col}:</span>
                <span className="chip-val">{text}</span>
                <button type="button" className="chip-remove-btn" onClick={() => onRemoveCategoricalFilter(col)}>
                  <X size={11} />
                </button>
              </div>
            );
          })}

          <button type="button" className="clear-all-chips-link" onClick={onResetFilters}>
            Clear All
          </button>
        </div>
      )}
    </div>
  );
}

/* =====================================================
   ENGAGING MODULE EMPTY STATES COMPONENT & ILLUSTRATIONS
===================================================== */

function EmptyStateSvgIllustration({ type = "dashboard" }) {
  if (type === "dashboard") {
    return (
      <svg width="180" height="110" viewBox="0 0 180 110" fill="none" xmlns="http://www.w3.org/2000/svg" className="empty-svg-illustration">
        <rect x="15" y="10" width="150" height="90" rx="12" fill="#f8fafc" stroke="#cbd5e1" strokeWidth="1.5" strokeDasharray="4 4" />
        <rect x="25" y="20" width="38" height="26" rx="6" fill="#ffffff" stroke="#e2e8f0" strokeWidth="1.2" filter="drop-shadow(0 2px 4px rgba(0,0,0,0.04))" />
        <rect x="30" y="26" width="16" height="4" rx="2" fill="#818cf8" />
        <rect x="30" y="34" width="26" height="6" rx="3" fill="#4f46e5" />

        <rect x="71" y="20" width="38" height="26" rx="6" fill="#ffffff" stroke="#e2e8f0" strokeWidth="1.2" filter="drop-shadow(0 2px 4px rgba(0,0,0,0.04))" />
        <rect x="76" y="26" width="16" height="4" rx="2" fill="#34d399" />
        <rect x="76" y="34" width="24" height="6" rx="3" fill="#059669" />

        <rect x="117" y="20" width="38" height="26" rx="6" fill="#ffffff" stroke="#e2e8f0" strokeWidth="1.2" filter="drop-shadow(0 2px 4px rgba(0,0,0,0.04))" />
        <rect x="122" y="26" width="16" height="4" rx="2" fill="#f472b6" />
        <rect x="122" y="34" width="22" height="6" rx="3" fill="#db2777" />

        <rect x="25" y="54" width="130" height="38" rx="8" fill="#ffffff" stroke="#e2e8f0" strokeWidth="1.2" />
        <line x1="35" y1="84" x2="145" y2="84" stroke="#f1f5f9" strokeWidth="1.5" />
        <line x1="35" y1="72" x2="145" y2="72" stroke="#f1f5f9" strokeWidth="1" strokeDasharray="2 2" />
        <rect x="42" y="66" width="10" height="18" rx="3" fill="url(#barGrad1)" />
        <rect x="58" y="60" width="10" height="24" rx="3" fill="url(#barGrad1)" />
        <rect x="74" y="68" width="10" height="16" rx="3" fill="url(#barGrad1)" />
        <rect x="90" y="58" width="10" height="26" rx="3" fill="url(#barGrad2)" />
        <rect x="106" y="64" width="10" height="20" rx="3" fill="url(#barGrad2)" />
        <rect x="122" y="70" width="10" height="14" rx="3" fill="url(#barGrad1)" />

        <circle cx="95" cy="50" r="16" fill="url(#coreGlow)" opacity="0.9" />
        <circle cx="95" cy="50" r="9" fill="#4f46e5" />
        <path d="M95 45L96.2 48.8L100 50L96.2 51.2L95 55L93.8 51.2L90 50L93.8 48.8L95 45Z" fill="#ffffff" />

        <defs>
          <linearGradient id="barGrad1" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#818cf8" />
            <stop offset="100%" stopColor="#4f46e5" />
          </linearGradient>
          <linearGradient id="barGrad2" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#38bdf8" />
            <stop offset="100%" stopColor="#0284c7" />
          </linearGradient>
          <radialGradient id="coreGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#818cf8" stopOpacity="0.4" />
            <stop offset="100%" stopColor="#4f46e5" stopOpacity="0" />
          </radialGradient>
        </defs>
      </svg>
    );
  }

  if (type === "chart" || type === "filter") {
    return (
      <svg width="180" height="110" viewBox="0 0 180 110" fill="none" xmlns="http://www.w3.org/2000/svg" className="empty-svg-illustration">
        <rect x="20" y="10" width="140" height="90" rx="10" fill="#f8fafc" stroke="#e2e8f0" strokeWidth="1.5" />
        <line x1="36" y1="84" x2="148" y2="84" stroke="#94a3b8" strokeWidth="2" strokeLinecap="round" />
        <line x1="36" y1="24" x2="36" y2="84" stroke="#94a3b8" strokeWidth="2" strokeLinecap="round" />
        <path d="M44 76C60 70 80 50 100 55C120 60 135 40 144 32" stroke="#cbd5e1" strokeWidth="2" strokeDasharray="3 3" />
        <circle cx="92" cy="52" r="22" fill="#ffffff" stroke="#6366f1" strokeWidth="3" filter="drop-shadow(0 4px 10px rgba(99, 102, 241, 0.2))" />
        <circle cx="92" cy="52" r="16" fill="rgba(99, 102, 241, 0.08)" />
        <line x1="84" y1="52" x2="100" y2="52" stroke="#6366f1" strokeWidth="2.5" strokeLinecap="round" />
        <line x1="108" y1="68" x2="124" y2="84" stroke="#4f46e5" strokeWidth="4" strokeLinecap="round" />
      </svg>
    );
  }

  if (type === "combined") {
    return (
      <svg width="180" height="110" viewBox="0 0 180 110" fill="none" xmlns="http://www.w3.org/2000/svg" className="empty-svg-illustration">
        <ellipse cx="56" cy="40" rx="26" ry="9" fill="#e0e7ff" stroke="#6366f1" strokeWidth="1.5" />
        <path d="M30 40V70C30 75 42 79 56 79C70 79 82 75 82 70V40" fill="#e0e7ff" stroke="#6366f1" strokeWidth="1.5" />
        <ellipse cx="56" cy="70" rx="26" ry="9" fill="#c7d2fe" />

        <ellipse cx="124" cy="40" rx="26" ry="9" fill="#dcfce7" stroke="#10b981" strokeWidth="1.5" />
        <path d="M98 40V70C98 75 110 79 124 79C138 79 150 75 150 70V40" fill="#dcfce7" stroke="#10b981" strokeWidth="1.5" />
        <ellipse cx="124" cy="70" rx="26" ry="9" fill="#bbf7d0" />

        <circle cx="90" cy="55" r="14" fill="#ffffff" stroke="#4f46e5" strokeWidth="2" filter="drop-shadow(0 2px 6px rgba(0,0,0,0.1))" />
        <path d="M85 55H95M90 50V60" stroke="#4f46e5" strokeWidth="2" strokeLinecap="round" />
      </svg>
    );
  }

  if (type === "mongodb") {
    return (
      <svg width="180" height="110" viewBox="0 0 180 110" fill="none" xmlns="http://www.w3.org/2000/svg" className="empty-svg-illustration">
        <ellipse cx="90" cy="55" rx="45" ry="30" fill="rgba(16, 185, 129, 0.1)" />
        <rect x="45" y="24" width="70" height="56" rx="8" fill="#ffffff" stroke="#10b981" strokeWidth="1.8" filter="drop-shadow(0 4px 10px rgba(16, 185, 129, 0.15))" />
        <rect x="55" y="34" width="30" height="5" rx="2.5" fill="#10b981" />
        <rect x="55" y="44" width="46" height="4" rx="2" fill="#cbd5e1" />
        <rect x="55" y="52" width="38" height="4" rx="2" fill="#cbd5e1" />
        <rect x="55" y="60" width="24" height="4" rx="2" fill="#cbd5e1" />
        <circle cx="122" cy="62" r="18" fill="#059669" stroke="#ffffff" strokeWidth="2.5" filter="drop-shadow(0 3px 6px rgba(0,0,0,0.12))" />
        <path d="M122 50C122 50 116 57 116 62C116 66 119 69 122 72C125 69 128 66 128 62C128 57 122 50 122 50Z" fill="#ffffff" />
      </svg>
    );
  }

  if (type === "sql") {
    return (
      <svg width="180" height="110" viewBox="0 0 180 110" fill="none" xmlns="http://www.w3.org/2000/svg" className="empty-svg-illustration">
        <rect x="25" y="16" width="130" height="78" rx="10" fill="#0f172a" stroke="#334155" strokeWidth="1.5" filter="drop-shadow(0 4px 12px rgba(15, 23, 42, 0.15))" />
        <circle cx="39" cy="28" r="3.5" fill="#ef4444" />
        <circle cx="49" cy="28" r="3.5" fill="#f59e0b" />
        <circle cx="59" cy="28" r="3.5" fill="#10b981" />
        <text x="36" y="50" fill="#38bdf8" fontFamily="monospace" fontSize="11" fontWeight="600">SELECT * FROM ...</text>
        <text x="36" y="68" fill="#64748b" fontFamily="monospace" fontSize="10">WHERE status = 'ready'</text>
        <rect x="36" y="74" width="8" height="12" fill="#38bdf8" opacity="0.8" />
        <circle cx="134" cy="30" r="14" fill="#0284c7" stroke="#ffffff" strokeWidth="2" />
        <ellipse cx="134" cy="27" rx="7" ry="2.5" fill="#bae6fd" />
        <path d="M127 27V33C127 34.5 130 35.5 134 35.5C138 35.5 141 34.5 141 33V27" stroke="#ffffff" strokeWidth="1.2" fill="none" />
      </svg>
    );
  }

  if (type === "github") {
    return (
      <svg width="180" height="110" viewBox="0 0 180 110" fill="none" xmlns="http://www.w3.org/2000/svg" className="empty-svg-illustration">
        <line x1="45" y1="80" x2="45" y2="30" stroke="#7c3aed" strokeWidth="2.5" strokeLinecap="round" />
        <path d="M45 55C60 55 70 40 85 40H115" stroke="#a78bfa" strokeWidth="2.5" strokeLinecap="round" />
        <circle cx="45" cy="75" r="6" fill="#7c3aed" stroke="#ffffff" strokeWidth="2" />
        <circle cx="45" cy="55" r="5" fill="#8b5cf6" stroke="#ffffff" strokeWidth="2" />
        <circle cx="45" cy="35" r="6" fill="#7c3aed" stroke="#ffffff" strokeWidth="2" />
        <circle cx="115" cy="40" r="6" fill="#10b981" stroke="#ffffff" strokeWidth="2" />
        <rect x="85" y="56" width="65" height="26" rx="6" fill="#ffffff" stroke="#c4b5fd" strokeWidth="1.5" filter="drop-shadow(0 2px 6px rgba(124, 58, 237, 0.12))" />
        <text x="94" y="73" fill="#6d28d9" fontFamily="monospace" fontSize="10" fontWeight="700">data.csv</text>
        <circle cx="138" cy="69" r="4" fill="#10b981" />
      </svg>
    );
  }

  if (type === "copilot") {
    return (
      <svg width="180" height="110" viewBox="0 0 180 110" fill="none" xmlns="http://www.w3.org/2000/svg" className="empty-svg-illustration">
        <circle cx="90" cy="55" r="42" fill="rgba(99, 102, 241, 0.12)" />
        <rect x="25" y="22" width="70" height="34" rx="8" fill="#ffffff" stroke="#c7d2fe" strokeWidth="1.5" filter="drop-shadow(0 2px 8px rgba(79, 70, 229, 0.1))" />
        <rect x="35" y="32" width="36" height="4" rx="2" fill="#6366f1" />
        <rect x="35" y="40" width="48" height="4" rx="2" fill="#cbd5e1" />
        <rect x="85" y="52" width="70" height="34" rx="8" fill="#4f46e5" stroke="#4338ca" strokeWidth="1.5" filter="drop-shadow(0 4px 10px rgba(79, 70, 229, 0.25))" />
        <rect x="95" y="62" width="45" height="4" rx="2" fill="#ffffff" />
        <rect x="95" y="70" width="32" height="4" rx="2" fill="rgba(255,255,255,0.7)" />
        <circle cx="90" cy="46" r="14" fill="#ffffff" stroke="#4f46e5" strokeWidth="2" />
        <path d="M90 39L91.2 43.8L96 45L91.2 46.2L90 51L88.8 46.2L84 45L88.8 43.8L90 39Z" fill="#4f46e5" />
      </svg>
    );
  }

  if (type === "recommendations") {
    return (
      <svg width="180" height="110" viewBox="0 0 180 110" fill="none" xmlns="http://www.w3.org/2000/svg" className="empty-svg-illustration">
        <path d="M90 20L125 35V60C125 80 110 93 90 98C70 93 55 80 55 60V35L90 20Z" fill="url(#shieldGrad)" stroke="#f59e0b" strokeWidth="2" filter="drop-shadow(0 4px 12px rgba(245, 158, 11, 0.18))" />
        <circle cx="90" cy="55" r="18" fill="#ffffff" stroke="#f59e0b" strokeWidth="1.5" />
        <path d="M83 55L88 60L97 49" stroke="#10b981" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
        <defs>
          <linearGradient id="shieldGrad" x1="55" y1="20" x2="125" y2="98" gradientUnits="userSpaceOnUse">
            <stop stopColor="#fef3c7" />
            <stop offset="100%" stopColor="#fffbeb" />
          </linearGradient>
        </defs>
      </svg>
    );
  }

  // Fallback: upload
  return (
    <svg width="180" height="110" viewBox="0 0 180 110" fill="none" xmlns="http://www.w3.org/2000/svg" className="empty-svg-illustration">
      <path d="M55 75C46.7 75 40 68.3 40 60C40 52.4 45.6 46.1 53 45.2C54.8 35.7 63 28.5 73 28.5C81.8 28.5 89.4 34.1 92.2 42C94.4 41 97 40.5 99.7 40.5C108.7 40.5 116 47.8 116 56.8C116 57.5 115.9 58.2 115.8 58.9C122.2 60.4 127 66.2 127 73C127 80.7 120.7 87 113 87H55C48.4 87 43 81.6 43 75" fill="rgba(99, 102, 241, 0.08)" stroke="#6366f1" strokeWidth="2" strokeDasharray="3 3" />
      <circle cx="90" cy="62" r="17" fill="#4f46e5" stroke="#ffffff" strokeWidth="2.5" filter="drop-shadow(0 3px 8px rgba(79, 70, 229, 0.3))" />
      <path d="M90 54V70M90 54L84 60M90 54L96 60" stroke="#ffffff" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function ModuleEmptyState({
  type = "dashboard",
  badge,
  title,
  description,
  primaryAction,
  secondaryAction,
  quickTips = [],
  className = "",
  style = {}
}) {
  return (
    <div className={`module-empty-state empty-state-${type} ${className}`} style={style}>
      <div className="empty-state-illustration-wrap">
        <EmptyStateSvgIllustration type={type} />
      </div>

      {badge && <span className="empty-state-badge">{badge}</span>}
      <h3 className="empty-state-title">{title}</h3>
      <p className="empty-state-description">{description}</p>

      {(primaryAction || secondaryAction) && (
        <div className="empty-state-actions">
          {primaryAction && (
            <button
              type="button"
              className={`empty-state-btn primary-btn ${primaryAction.variant || ""}`}
              onClick={primaryAction.onClick}
              disabled={primaryAction.disabled}
            >
              {primaryAction.icon}
              <span>{primaryAction.label}</span>
            </button>
          )}
          {secondaryAction && (
            <button
              type="button"
              className="empty-state-btn secondary-btn"
              onClick={secondaryAction.onClick}
              disabled={secondaryAction.disabled}
            >
              {secondaryAction.icon}
              <span>{secondaryAction.label}</span>
            </button>
          )}
        </div>
      )}

      {quickTips && quickTips.length > 0 && (
        <div className="empty-state-tips-box">
          <div className="empty-state-tips-header">
            <Lightbulb size={13} className="empty-tips-icon" />
            <span>Quick Tips & Guidance:</span>
          </div>
          <ul className="empty-state-tips-list">
            {quickTips.map((tip, idx) => (
              <li key={idx} className="empty-state-tip-item">
                <span className="tip-bullet">•</span>
                <span>{typeof tip === "string" ? tip : tip.text}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

/* =====================================================
   AI DATASET GENERATOR: TEMPLATES, DICTIONARY & HELPERS
===================================================== */

const PROMPT_SUGGESTION_CHIPS = [
  { label: "+ Include Profit Margin & Discounts", modifier: " with profit margin percentage and item discount rates" },
  { label: "+ Add Anomaly Outlier Spikes", modifier: " including rare high-value anomaly outliers and seasonal spikes" },
  { label: "+ Add Customer Age & Segment", modifier: " broken down by customer age demographic and loyalty tier" },
  { label: "+ Include Geographic Region", modifier: " across North America, EMEA, and APAC regions" },
  { label: "+ Include Date / Timestamp Range", modifier: " with daily ISO timestamps spanning the last 12 months" },
  { label: "+ Add Retention & CSAT Ratings", modifier: " with customer satisfaction CSAT ratings from 1 to 10" },
  { label: "+ Set to 100 Records", modifier: " with exactly 100 comprehensive rows" }
];

const AUTOCOMPLETE_DICTIONARY = [
  { match: "retail", text: "Quarterly retail sales across 4 regions with product categories, units sold, unit prices, revenue, and profit margins", category: "E-Commerce", icon: "🛍️" },
  { match: "ecommerce", text: "E-commerce order transactions with customer lifetime value, return rates, delivery days, and cart totals", category: "E-Commerce", icon: "🛒" },
  { match: "sales", text: "B2B enterprise sales pipeline with deal size, stage, lead source, close probability, and rep quotas", category: "Sales", icon: "💼" },
  { match: "employee", text: "Tech company employee compensation, performance review scores, satisfaction rating, and years of experience", category: "HR", icon: "👥" },
  { match: "salary", text: "Annual salary distribution across software engineering levels, location tiers, bonus percentage, and equity", category: "HR", icon: "💰" },
  { match: "marketing", text: "Digital marketing campaigns across channels with ad spend, impressions, clicks, conversions, and customer acquisition cost", category: "Marketing", icon: "📈" },
  { match: "ad spend", text: "Omni-channel marketing spend, click-through rate, cost per conversion, and return on ad spend (ROAS)", category: "Marketing", icon: "🎯" },
  { match: "patient", text: "Hospital patient admissions across departments with wait times, treatment cost, length of stay, and satisfaction", category: "Healthcare", icon: "🏥" },
  { match: "hospital", text: "Clinical triage emergency department visits, vital indicators, recovery outcomes, and ICU bed occupancy", category: "Healthcare", icon: "🩺" },
  { match: "fraud", text: "FinTech banking transactions with transaction amount, merchant category, fraud risk score, and fraud indicator flag", category: "FinTech", icon: "💳" },
  { match: "transaction", text: "Credit card payment authorizations with country codes, merchant category, velocity checks, and anomaly scores", category: "FinTech", icon: "🔒" },
  { match: "churn", text: "B2B SaaS customer subscription metrics with monthly MRR, plan tier, seat count, login frequency, and churn status", category: "SaaS", icon: "☁️" },
  { match: "saas", text: "Cloud software subscription accounts, net dollar retention, user activation rate, and annual contract value", category: "SaaS", icon: "📊" },
  { match: "supply chain", text: "Supply chain freight shipments with origin, destination hub, transit days, shipping cost, and on-time delivery status", category: "Logistics", icon: "🚚" },
  { match: "logistics", text: "Warehouse freight dispatch, shipping container weight, fuel surcharge, carrier SLAs, and port dwell days", category: "Logistics", icon: "📦" },
  { match: "student", text: "University students across engineering majors with attendance rate, study hours, GPA, and test scores", category: "Education", icon: "🎓" },
  { match: "university", text: "Higher education graduation cohorts, tuition aid, GPA distribution, credits completed, and career placement", category: "Education", icon: "📚" }
];

function resolveDynamicPreview(promptText, rowCount = 50) {
  const text = (promptText || '').trim();
  const lower = text.toLowerCase();

  // Helper to extract explicit column names requested in the prompt
  const extractRequestedColumns = (input) => {
    if (!input) return null;
    const match = input.match(/(?:with|containing|columns?|fields?|attributes?|including)\s*[:]?\s*([a-zA-Z0-9_,\s]+)/i);
    if (match && match[1]) {
      const rawTokens = match[1]
        .split(/,| and /i)
        .map((t) => t.trim().toLowerCase().replace(/[^a-z0-9_]/g, '_').replace(/^_+|_+$/g, ''))
        .filter(Boolean);
      const stopWords = ['generate', 'approximately', 'records', 'rows', 'tabular', 'dataset', 'synthetic', 'scenario', 'such', 'as'];
      const valid = rawTokens.filter((t) => t.length > 1 && !stopWords.includes(t));
      if (valid.length >= 2) return valid;
    }
    return null;
  };

  const requestedCols = extractRequestedColumns(text);

  let columns = [];
  let schema = [];
  let sampleRows = [];

  if (requestedCols && requestedCols.length > 0) {
    // Generate dynamic columns and schema strictly matching requested columns
    columns = requestedCols.map((col) => {
      const isId = col.includes('id') || col.endsWith('_no') || col.includes('code');
      const isDate = col.includes('date') || col.includes('time') || col.includes('at') || col.includes('dob');
      const isNumeric = col.includes('age') || col.includes('fee') || col.includes('cost') || col.includes('amount') ||
        col.includes('price') || col.includes('salary') || col.includes('count') || col.includes('rate') || col.includes('score');
      const isFlag = col.includes('flag') || col.includes('status') || col.startsWith('is_') || col.startsWith('has_');

      if (isId) {
        return { name: col, type: 'string', role: 'Key', typeIcon: '🔑', domain: `${col.slice(0, 3).toUpperCase()}-1001..${col.slice(0, 3).toUpperCase()}-1050` };
      }
      if (isDate) {
        return { name: col, type: 'date', role: 'Temporal', typeIcon: '📅', domain: '2024-01-01..2024-12-31' };
      }
      if (isNumeric) {
        return { name: col, type: 'float', role: 'Metric', typeIcon: '#', domain: '10.00..5000.00' };
      }
      if (isFlag) {
        return { name: col, type: 'boolean', role: 'Target', typeIcon: '✓', domain: 'Active / Completed' };
      }
      return { name: col, type: 'string', role: 'Dimension', typeIcon: 'Aa', domain: `Synthesized ${col.replace(/_/g, ' ')}` };
    });

    schema = columns.map((col) => {
      const sql = col.type === 'float' ? 'DECIMAL(10,2)' : col.type === 'date' ? 'DATE' : col.type === 'boolean' ? 'BOOLEAN' : 'VARCHAR(128)';
      const pandas = col.type === 'float' ? 'float64' : col.type === 'date' ? 'datetime64[ns]' : col.type === 'boolean' ? 'int64 (0/1)' : 'string';
      const constraints = col.role === 'Key' ? 'PRIMARY KEY, NOT NULL' : 'NOT NULL';
      return {
        field: col.name,
        sql,
        pandas,
        role: col.role,
        constraints,
        notes: `Synthesized attribute according to prompt specification (${col.name})`
      };
    });

    // Realistic sample rows generator for preview
    const samplePool = [
      { id: '101', name: 'John Doe', age: 42, dept: 'Cardiology', doc: 'Dr. Emily Watson', diag: 'Arrhythmia', treat: 'Beta-blockers', fee: 1850.00, date1: '2024-03-01', date2: '2024-03-05' },
      { id: '102', name: 'Sarah Connor', age: 35, dept: 'Neurology', doc: 'Dr. Marcus Vance', diag: 'Migraine', treat: 'Triptans & Therapy', fee: 920.50, date1: '2024-03-08', date2: '2024-03-10' },
      { id: '103', name: 'Michael Chang', age: 58, dept: 'Orthopedics', doc: 'Dr. Sarah Patel', diag: 'Knee Osteoarthritis', treat: 'Physical Rehab', fee: 2400.00, date1: '2024-03-12', date2: '2024-03-18' },
      { id: '104', name: 'Elena Rostova', age: 29, dept: 'General Medicine', doc: 'Dr. Alex Rivera', diag: 'Acute Bronchitis', treat: 'Antibiotics', fee: 450.00, date1: '2024-03-15', date2: '2024-03-17' }
    ];

    sampleRows = samplePool.map((p, pIdx) => {
      const row = {};
      columns.forEach((c) => {
        const cn = c.name;
        if (cn.includes('id')) row[cn] = `${cn.slice(0, 3).toUpperCase()}-${p.id}`;
        else if (cn.includes('name') && (cn.includes('doc') || cn.includes('physician'))) row[cn] = p.doc;
        else if (cn.includes('name')) row[cn] = p.name;
        else if (cn.includes('age')) row[cn] = p.age;
        else if (cn.includes('dept') || cn.includes('service')) row[cn] = p.dept;
        else if (cn.includes('diag')) row[cn] = p.diag;
        else if (cn.includes('treat')) row[cn] = p.treat;
        else if (cn.includes('fee') || cn.includes('cost') || cn.includes('price') || cn.includes('amount')) row[cn] = p.fee;
        else if (cn.includes('admiss') || (cn.includes('date') && !cn.includes('discharg'))) row[cn] = p.date1;
        else if (cn.includes('discharg') || cn.includes('end')) row[cn] = p.date2;
        else if (c.type === 'float') row[cn] = (pIdx + 1) * 125.5;
        else if (c.type === 'date') row[cn] = '2024-03-15';
        else row[cn] = `Value ${pIdx + 1}`;
      });
      return row;
    });
  } else {
    // If no explicit columns are typed yet, provide a neutral schema preview
    columns = [
      { name: 'entity_id', type: 'string', role: 'Key', typeIcon: '🔑', domain: 'ENT-1001..ENT-1050' },
      { name: 'event_date', type: 'date', role: 'Temporal', typeIcon: '📅', domain: '2024-01-01..2024-12-31' },
      { name: 'entity_name', type: 'string', role: 'Dimension', typeIcon: 'Aa', domain: 'Synthesized Domain Entities' },
      { name: 'primary_metric', type: 'float', role: 'Metric', typeIcon: '#', domain: '10.00..5000.00' },
      { name: 'status', type: 'string', role: 'Dimension', typeIcon: 'Aa', domain: 'Completed, Pending, Active' }
    ];

    schema = columns.map((col) => ({
      field: col.name,
      sql: col.type === 'float' ? 'DECIMAL(10,2)' : col.type === 'date' ? 'DATE' : 'VARCHAR(128)',
      pandas: col.type === 'float' ? 'float64' : col.type === 'date' ? 'datetime64[ns]' : 'string',
      role: col.role,
      constraints: col.role === 'Key' ? 'PRIMARY KEY, NOT NULL' : 'NOT NULL',
      notes: `Dynamic field placeholder. Specify exact columns in prompt (e.g. 'with patient_id, name, age...')`
    }));

    sampleRows = [
      { entity_id: 'ENT-1001', event_date: '2024-03-15', entity_name: 'Instance Alpha', primary_metric: 1240.50, status: 'Active' },
      { entity_id: 'ENT-1002', event_date: '2024-04-10', entity_name: 'Instance Beta', primary_metric: 3480.00, status: 'Completed' },
      { entity_id: 'ENT-1003', event_date: '2024-05-22', entity_name: 'Instance Gamma', primary_metric: 890.25, status: 'Pending' },
      { entity_id: 'ENT-1004', event_date: '2024-06-01', entity_name: 'Instance Delta', primary_metric: 4120.75, status: 'Active' }
    ];
  }

  return {
    title: lower ? 'Custom Scenario Dynamic Synthesis' : 'Custom Tabular Synthesis Profile',
    columns,
    schema,
    sampleRows,
    estimatedRows: rowCount,
    estimatedCols: columns.length,
    estimatedSizeKb: ((rowCount * columns.length * 36) / 1024).toFixed(1),
    estimatedLatency: rowCount > 100 ? '3.2s - 4.5s' : '1.8s - 2.8s'
  };
}

function App() {
  /* =====================================================
     AUTHENTICATION
  ===================================================== */

  const [user, setUser] = useState(() => {
    const savedUser =
      localStorage.getItem("datalyze_user");

    try {
      return savedUser
        ? JSON.parse(savedUser)
        : null;
    } catch {
      return null;
    }
  });

  /* =====================================================
     DASHBOARD STATE
  ===================================================== */

  const [files, setFiles] = useState([]);
  const [file, setFile] = useState(null); // backward compatibility
  const [uploadedDatasets, setUploadedDatasets] = useState([]);
  const [activeDatasetIndex, setActiveDatasetIndex] = useState(0);
  const hasRestoredDatasetsRef = useRef(false);

  // Restore persisted datasets from MongoDB when user enters studio
  useEffect(() => {
    if (!user || hasRestoredDatasetsRef.current) return;
    hasRestoredDatasetsRef.current = true;

    const token = localStorage.getItem("datalyze_token");
    fetch(`${API_URL}/api/datasets`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    })
      .then((r) => r.json())
      .then((res) => {
        if (!res.success || !Array.isArray(res.datasets) || res.datasets.length === 0) return;
        const mapped = res.datasets.map((d) => {
          const extData = extractAnalysisData({
            ...(d.analysisResults || {}),
            metadata: d.metadata,
            previewRows: d.previewRows,
            datasetId: d.datasetId,
            collectionName: d.collectionName,
            persisted: true,
          });
          return {
            id: d.datasetId,
            datasetId: d.datasetId,
            collectionName: d.collectionName,
            persisted: true,
            indexes: d.indexes || [],
            projectId: d.projectId,
            userId: d.userId,
            uploadTimestamp: d.uploadTimestamp,
            sourceType: d.sourceType || "upload",
            sourceLabel: d.sourceType === "mongodb" ? "MongoDB Collection" : d.sourceType === "sql" ? "SQL Database" : d.sourceType === "prompt" ? "AI Generated" : d.sourceType === "github" ? "GitHub Repo" : "Persisted Dataset",
            sourceIcon: "🍃",
            displayName: d.datasetName,
            fileName: d.datasetName,
            originalName: d.datasetName,
            fileType: d.fileType || "CSV",
            size: d.fileSize || 0,
            rows: d.rowCount || 0,
            columns: d.columnCount || 0,
            loadedAt: d.uploadTimestamp ? new Date(d.uploadTimestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : formatTimestamp(),
            metadata: d.metadata,
            previewRows: d.previewRows || [],
            data: extData,
          };
        });
        setUploadedDatasets((prev) => {
          if (prev.length > 0) return prev;
          return mapped;
        });
        setAnalysis((prev) => prev || mapped[0]?.data || null);
      })
      .catch((err) => console.warn("Persisted datasets restore skipped:", err.message));
  }, [user]);
  const [viewMode, setViewMode] = useState("single"); // "single" | "combined"
  const [datasetCardViewMode, setDatasetCardViewMode] = useState("cards"); // "cards" | "pills"
  const [combinedMetric, setCombinedMetric] = useState("rows"); // "rows" | "columns" | "sizeKb" | "missing" | "anomalies"
  const [isDragging, setIsDragging] = useState(false);
  const [showComparison, setShowComparison] = useState(false);
  const [loading, setLoading] = useState(false);
  const [analysisStageIndex, setAnalysisStageIndex] = useState(0);
  const [showAnalysisProgress, setShowAnalysisProgress] = useState(false);
  const [analysis, setAnalysis] = useState(null);
  const [chartTypeOverride, setChartTypeOverride] = useState("");
  const [selectedXColumn, setSelectedXColumn] = useState("");
  const [selectedYColumn, setSelectedYColumn] = useState("");
  const [selectedAggregation, setSelectedAggregation] = useState("average"); // "average" | "sum" | "count" | "min" | "max"
  const [pieDimension, setPieDimension] = useState("");
  const [pieMetric, setPieMetric] = useState("count"); // "count" | "sum"
  const [chartZoom, setChartZoom] = useState(1);
  const [chartPanOffset, setChartPanOffset] = useState(0);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [hiddenSeries, setHiddenSeries] = useState([]);
  const chartContainerRef = useRef(null);
  const fullscreenContainerRef = useRef(null);
  const [filterSearch, setFilterSearch] = useState("");
  const [filterDateRange, setFilterDateRange] = useState({ start: "", end: "", column: "" });
  const [filterNumeric, setFilterNumeric] = useState({});
  const [filterCategorical, setFilterCategorical] = useState({});
  const [savedFilterPresets, setSavedFilterPresets] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem("datalyze_saved_filters") || "[]");
    } catch {
      return [];
    }
  });
  const [error, setError] = useState("");
  const fileInputRef = useRef(null);

  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === "Escape" && isFullscreen) {
        setIsFullscreen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isFullscreen]);

  useEffect(() => {
    let tickInterval = null;
    let fastForwardInterval = null;
    let exitTimeout = null;

    if (loading) {
      setShowAnalysisProgress(true);
      setAnalysisStageIndex(0);

      setTimeout(() => {
        const el = document.getElementById("analysis-progress-card");
        if (el) {
          el.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      }, 60);

      // Real-time progression through stages while waiting for backend
      tickInterval = setInterval(() => {
        setAnalysisStageIndex((prev) => {
          if (prev < ANALYSIS_STAGES.length - 2) {
            return prev + 1;
          }
          return prev;
        });
      }, 700);
    } else {
      // Backend analysis has resolved
      if (showAnalysisProgress) {
        if (tickInterval) clearInterval(tickInterval);

        // Fast-forward any remaining steps smoothly to Stage 8 (100%)
        fastForwardInterval = setInterval(() => {
          setAnalysisStageIndex((prev) => {
            if (prev < ANALYSIS_STAGES.length - 1) {
              return prev + 1;
            } else {
              clearInterval(fastForwardInterval);
              // Hold at 100% for 500ms so user clearly sees completion
              exitTimeout = setTimeout(() => {
                setShowAnalysisProgress(false);
                setTimeout(() => {
                  const resultsEl = document.getElementById("dashboard-results");
                  if (resultsEl) {
                    resultsEl.scrollIntoView({ behavior: "smooth", block: "start" });
                  }
                }, 80);
              }, 500);
              return prev;
            }
          });
        }, 120);
      }
    }

    return () => {
      if (tickInterval) clearInterval(tickInterval);
      if (fastForwardInterval) clearInterval(fastForwardInterval);
      if (exitTimeout) clearTimeout(exitTimeout);
    };
  }, [loading]);

  useEffect(() => {
    if (error) {
      setShowAnalysisProgress(false);
    }
  }, [error]);

  const currentAnalysisStage = ANALYSIS_STAGES[analysisStageIndex] || ANALYSIS_STAGES[0];
  const CurrentAnalysisIcon = currentAnalysisStage.icon;
  const analysisProgressPct = Math.min(100, Math.round(((analysisStageIndex + 1) / ANALYSIS_STAGES.length) * 100));

  /* =====================================================
     DATA SOURCE STATE
  ===================================================== */

  const [activeSource, setActiveSource] = useState("");

  // MongoDB State
  const [mongoUri, setMongoUri] = useState("mongodb://127.0.0.1:27017/datalyze");
  const [mongoConnected, setMongoConnected] = useState(false);
  const [mongoCollections, setMongoCollections] = useState([]);
  const [selectedCollection, setSelectedCollection] = useState("");
  const [mongoData, setMongoData] = useState([]);
  const [mongoLoading, setMongoLoading] = useState(false);
  const [mongoError, setMongoError] = useState("");
  const [mongoSuccess, setMongoSuccess] = useState("");

  // SQL Studio State
  const [sqlType, setSqlType] = useState("sqlite");
  const [sqlConfig, setSqlConfig] = useState({
    path: "sample",
    host: "127.0.0.1",
    port: "3306",
    user: "root",
    password: "",
    database: "datalyze",
    ssl: false,
  });
  const [sqlTables, setSqlTables] = useState([]);
  const [selectedSqlTable, setSelectedSqlTable] = useState("");
  const [sqlQuery, setSqlQuery] = useState("SELECT * FROM sales_orders LIMIT 50;");
  const [sqlPreviewData, setSqlPreviewData] = useState([]);
  const [sqlPreviewCols, setSqlPreviewCols] = useState([]);
  const [sqlLoading, setSqlLoading] = useState(false);
  const [sqlError, setSqlError] = useState("");
  const [sqlSuccess, setSqlSuccess] = useState("");

  // AI Prompt & Synthetic Dataset Generator State
  const [promptText, setPromptText] = useState("");
  const [promptLoading, setPromptLoading] = useState(false);
  const [promptError, setPromptError] = useState("");
  const [promptQuotaExhausted, setPromptQuotaExhausted] = useState(false);
  const [promptQuotaFailCount, setPromptQuotaFailCount] = useState(0);
  const [generatedDataset, setGeneratedDataset] = useState(null);
  const [isGeneratedDatasetCollapsed, setIsGeneratedDatasetCollapsed] = useState(false);
  const [isAnalyzingGenerated, setIsAnalyzingGenerated] = useState(false);
  const [aiGenActiveTab, setAiGenActiveTab] = useState("sample"); // "sample" | "columns" | "schema"
  const [aiGenRowCount, setAiGenRowCount] = useState(50);
  const [autocompleteMatches, setAutocompleteMatches] = useState([]);
  const [isAutocompleteOpen, setIsAutocompleteOpen] = useState(false);
  const [autocompleteIndex, setAutocompleteIndex] = useState(-1);

  // AI Data Copilot Chat State
  const [copilotMessages, setCopilotMessages] = useState([]);
  const [copilotInput, setCopilotInput] = useState("");
  const [copilotLoading, setCopilotLoading] = useState(false);
  const [isCopilotOpen, setIsCopilotOpen] = useState(false);
  const [isCopilotExpanded, setIsCopilotExpanded] = useState(false);
  const copilotEndRef = useRef(null);

  useEffect(() => {
    if (isCopilotOpen) {
      copilotEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [copilotMessages, copilotLoading, isCopilotOpen]);

  const handleClearCopilotChat = () => {
    setCopilotMessages([]);
  };

  // AI Business Recommendations State
  const [recFilterPriority, setRecFilterPriority] = useState("ALL"); // "ALL" | "HIGH" | "MEDIUM" | "QUICK_WIN" | "STRATEGIC"
  const [copiedRecId, setCopiedRecId] = useState(null);

  const handleCopyRecommendation = (rec, idKey) => {
    const textToCopy = `🎯 ${rec.title} [${rec.priority} | ${rec.category}]\n\nAction Directive:\n${rec.action}\n\nExpected Business Impact:\n${rec.impact}\n\n📊 Dataset Evidence:\n${rec.evidence}`;
    navigator.clipboard?.writeText(textToCopy);
    setCopiedRecId(idKey);
    setTimeout(() => {
      setCopiedRecId(null);
    }, 2000);
  };

  const handleAskCopilotRecommendation = (rec) => {
    const promptText = `How should we implement this recommendation: "${rec.title}"?\n\nAction Directive: ${rec.action}\nImpact Rationale: ${rec.impact}\nDataset Evidence: ${rec.evidence}\n\nPlease outline a tactical 3-step execution plan, ownership, and key performance metrics to monitor.`;
    setCopilotInput(promptText);
    setIsCopilotOpen(true);
    setTimeout(() => {
      const copilotEl = document.getElementById("ai-copilot-section") || document.getElementById("copilot-chat-container");
      if (copilotEl) {
        copilotEl.scrollIntoView({ behavior: "smooth" });
      }
    }, 120);
  };

  // Git / GitHub Repository State
  const [gitRepoUrl, setGitRepoUrl] = useState("");
  const [gitToken, setGitToken] = useState("");
  const [gitBranch, setGitBranch] = useState("");
  const [gitScanning, setGitScanning] = useState(false);
  const [gitAnalyzing, setGitAnalyzing] = useState(false);
  const [gitError, setGitError] = useState("");
  const [gitSuccess, setGitSuccess] = useState("");
  const [gitScanResult, setGitScanResult] = useState(null);
  const [gitActiveTab, setGitActiveTab] = useState("files");
  const [gitRawUrl, setGitRawUrl] = useState("");

  // Home / Landing Page State
  const [currentView, setCurrentView] = useState("studio"); // "landing" | "studio"
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authModalMode, setAuthModalMode] = useState("login"); // "login" | "register"

  const handleLaunchDemoFromLanding = async () => {
    try {
      const res = await fetch(`${API_URL}/api/auth/demo`, {
        method: "POST",
        headers: { "Content-Type": "application/json" }
      });
      const result = await res.json();
      if (res.ok && result.success) {
        localStorage.setItem("datalyze_token", result.token);
        localStorage.setItem("datalyze_user", JSON.stringify(result.user));
        setUser(result.user);
        setCurrentView("studio");
      } else {
        setAuthModalMode("login");
        setAuthModalOpen(true);
      }
    } catch (e) {
      setAuthModalMode("login");
      setAuthModalOpen(true);
    }
  };

  /* =====================================================
     LOGIN
  ===================================================== */

  const handleLogin = (loggedInUser) => {
    setUser(loggedInUser);
    setCurrentView("studio");
  };

  /* =====================================================
     LOGOUT
  ===================================================== */

  const handleLogout = () => {
    localStorage.removeItem("datalyze_token");
    localStorage.removeItem("datalyze_user");

    setUser(null);
    setAnalysis(null);
    setFiles([]);
    setFile(null);
    setUploadedDatasets([]);
    setActiveDatasetIndex(0);
    hasRestoredDatasetsRef.current = false;
    setError("");
    setActiveSource("");
    setMongoCollections([]);
    setSelectedCollection("");
    setMongoData([]);
    setMongoError("");
    setCurrentView("landing");
  };

  /* =====================================================
     DATA SOURCE HANDLERS
  ===================================================== */

  const handleCsvSource = () => {
    setActiveSource("csv");
    setError("");
    document
      .getElementById("dataset-upload")
      ?.scrollIntoView({ behavior: "smooth" });
  };

  const handleMongoSource = async () => {
    setActiveSource("mongodb");
    setMongoError("");
    setMongoSuccess("");
    setMongoLoading(true);
    setError("");

    try {
      const response = await fetch(
        `${API_URL}/api/mongodb-collections`
      );

      const result = await response.json();

      if (!response.ok || !result.success) {
        throw new Error(
          result.error ||
            "Could not connect to MongoDB."
        );
      }

      setMongoConnected(true);
      setMongoCollections(
        Array.isArray(result.collections)
          ? result.collections
          : []
      );

      if (!result.collections?.length) {
        setMongoError(
          "MongoDB is connected, but no collections were found. Click 'Seed Sample Sales Data' below to generate demo records."
        );
      }
    } catch (err) {
      console.error(err);
      setMongoConnected(false);
      setMongoError(
        err.message ||
          "Could not connect to MongoDB. You can enter an Atlas or custom connection URI below."
      );
    } finally {
      setMongoLoading(false);
    }
  };

  const handleConnectMongo = async () => {
    setMongoLoading(true);
    setMongoError("");
    setMongoSuccess("");
    try {
      const res = await fetch(`${API_URL}/api/mongodb-connect`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ uri: mongoUri })
      });
      const data = await res.json();
      if (!res.ok || !data.success) {
        throw new Error(data.error || "Failed to connect to MongoDB");
      }
      setMongoConnected(true);
      setMongoSuccess(`Connected to MongoDB (${data.database})`);
      handleMongoSource();
    } catch (err) {
      setMongoError(err.message || "Failed to connect to MongoDB");
    } finally {
      setMongoLoading(false);
    }
  };

  const handleSeedMongo = async () => {
    setMongoLoading(true);
    setMongoError("");
    setMongoSuccess("");
    try {
      const res = await fetch(`${API_URL}/api/mongodb-test-data`, {
        method: "POST"
      });
      const data = await res.json();
      if (!res.ok || !data.success) {
        throw new Error(data.error || "Failed to seed sample sales data");
      }
      setMongoSuccess(data.message || "Sample sales data created!");
      handleMongoSource();
    } catch (err) {
      setMongoError(err.message);
    } finally {
      setMongoLoading(false);
    }
  };

  const handleMongoCollectionChange = async (
    collection
  ) => {
    setSelectedCollection(collection);
    setMongoData([]);
    setMongoError("");

    if (!collection) {
      return;
    }

    setMongoLoading(true);

    try {
      const response = await fetch(
        `${API_URL}/api/mongodb-data/${encodeURIComponent(
          collection
        )}`
      );

      const result = await response.json();

      if (!response.ok || !result.success) {
        throw new Error(
          result.error ||
            "Could not load MongoDB data."
        );
      }

      setMongoData(
        Array.isArray(result.data)
          ? result.data
          : []
      );
    } catch (err) {
      console.error(err);
      setMongoError(
        err.message ||
          "Could not load MongoDB data."
      );
    } finally {
      setMongoLoading(false);
    }
  };

  const handleMongoAnalyze = async () => {
    if (!selectedCollection) {
      setMongoError(
        "Please select a MongoDB collection first."
      );
      return;
    }

    setLoading(true);
    setMongoError("");
    setError("");
    setAnalysis(null);

    try {
      const token = localStorage.getItem("datalyze_token");
      const res = await fetch(
        `${API_URL}/api/analyze-mongodb/${encodeURIComponent(selectedCollection)}`,
        {
          method: "POST",
          headers: token
            ? { Authorization: `Bearer ${token}` }
            : {}
        }
      );

      const result = await res.json();

      if (!res.ok || !result.success) {
        throw new Error(
          result.error ||
            result.message ||
            "MongoDB analysis failed."
        );
      }

      const extracted = extractAnalysisData(result.data || result.analysis || result);
      setAnalysis(extracted);
      setUploadedDatasets((prev) => [
        {
          id: result.datasetId || `mongo-${selectedCollection}-${Date.now()}`,
          datasetId: result.datasetId || result.data?.datasetId || null,
          collectionName: result.collectionName || result.data?.collectionName || null,
          persisted: Boolean(result.persisted ?? result.data?.persisted),
          indexes: result.indexes || result.data?.indexes || [],
          sourceType: "mongodb",
          sourceLabel: "MongoDB Collection",
          sourceIcon: "🍃",
          database: "datalyze",
          collection: selectedCollection,
          connection: "localhost:27017",
          displayName: selectedCollection,
          fileName: `mongodb:${selectedCollection}`,
          originalName: `mongodb:${selectedCollection}`,
          size: result.source?.records ? result.source.records * 128 : 1024,
          rows: result.source?.records || extracted?.profile?.totalRows || 0,
          columns: extracted?.profile?.totalColumns || (extracted?.profile?.numericColumns?.length || 0) + (extracted?.profile?.categoricalColumns?.length || 0),
          loadedAt: formatTimestamp(),
          previewRows: result.data?.previewRows || [],
          metadata: result.data?.metadata || null,
          data: extracted,
        },
        ...prev.filter((d) => d.fileName !== `mongodb:${selectedCollection}`),
      ]);
      setActiveDatasetIndex(0);
      setViewMode("single");
      setChartTypeOverride("");
      document
        .getElementById("dashboard-results")
        ?.scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      console.error(err);
      setMongoError(
        err.message ||
          "MongoDB analysis failed."
      );
    } finally {
      setLoading(false);
    }
  };

  /* =====================================================
     SQL STUDIO HANDLERS
  ===================================================== */

  const handleSqlSource = () => {
    setActiveSource("sql");
    setSqlError("");
    setSqlSuccess("");
    if (sqlTables.length === 0) {
      handleTestSql();
    }
  };

  const handleTestSql = async () => {
    setSqlLoading(true);
    setSqlError("");
    setSqlSuccess("");
    try {
      const res = await fetch(`${API_URL}/api/sql/test`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ type: sqlType, config: sqlConfig })
      });
      const data = await res.json();
      if (!res.ok || !data.success) throw new Error(data.error || "Connection failed");
      setSqlSuccess(data.message || "Connected successfully!");
      handleLoadSqlTables();
    } catch (err) {
      setSqlError(err.message);
    } finally {
      setSqlLoading(false);
    }
  };

  const handleLoadSqlTables = async () => {
    setSqlLoading(true);
    setSqlError("");
    try {
      const res = await fetch(`${API_URL}/api/sql/tables`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ type: sqlType, config: sqlConfig })
      });
      const data = await res.json();
      if (!res.ok || !data.success) throw new Error(data.error || "Failed to load tables");
      setSqlTables(data.tables || []);
      if (data.tables && data.tables.length > 0 && !selectedSqlTable) {
        setSelectedSqlTable(data.tables[0]);
        setSqlQuery(`SELECT * FROM ${data.tables[0]} LIMIT 50;`);
      }
    } catch (err) {
      setSqlError(err.message);
    } finally {
      setSqlLoading(false);
    }
  };

  const handleRunSqlQuery = async () => {
    if (!sqlQuery.trim()) return;
    setSqlLoading(true);
    setSqlError("");
    setSqlSuccess("");
    try {
      const res = await fetch(`${API_URL}/api/sql/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ type: sqlType, config: sqlConfig, query: sqlQuery })
      });
      const data = await res.json();
      if (!res.ok || !data.success) throw new Error(data.error || "Query execution failed");
      setSqlPreviewCols(data.columns || []);
      setSqlPreviewData(data.rows || []);
      setSqlSuccess(`Query executed successfully: ${data.rowCount} records returned.`);
    } catch (err) {
      setSqlError(err.message);
    } finally {
      setSqlLoading(false);
    }
  };

  const handleSqlAnalyze = async () => {
    setLoading(true);
    setSqlError("");
    setError("");
    setAnalysis(null);
    try {
      const res = await fetch(`${API_URL}/api/sql/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          type: sqlType,
          config: sqlConfig,
          query: sqlQuery,
          tableName: selectedSqlTable
        })
      });
      const result = await res.json();
      if (!res.ok || !result.success) throw new Error(result.error || "SQL analysis failed");
      const extracted = extractAnalysisData(result.data || result.analysis || result);
      setAnalysis(extracted);
      const isSqlite = sqlType === "sqlite";
      const dbName = isSqlite ? (sqlConfig.path || "sqlite.db") : (sqlConfig.database || "datalyze");
      const hostConn = isSqlite ? "Embedded SQLite" : `${sqlConfig.host || "localhost"}:${sqlConfig.port || (sqlType === "mysql" ? "3306" : "5432")}`;
      const srcLabel = sqlType === "mysql" ? "MySQL" : sqlType === "postgres" ? "PostgreSQL" : "SQLite";
      const srcIcon = sqlType === "mysql" ? "🗄" : sqlType === "postgres" ? "🐘" : "📦";
      const entityName = selectedSqlTable || "query_result";

      setUploadedDatasets((prev) => [
        {
          id: result.datasetId || `sql-${selectedSqlTable || "query"}-${Date.now()}`,
          datasetId: result.datasetId || result.data?.datasetId || null,
          collectionName: result.collectionName || result.data?.collectionName || null,
          persisted: Boolean(result.persisted ?? result.data?.persisted),
          indexes: result.indexes || result.data?.indexes || [],
          sourceType: sqlType,
          sqlType: sqlType,
          sourceLabel: srcLabel,
          sourceIcon: srcIcon,
          database: dbName,
          table: entityName,
          connection: hostConn,
          displayName: entityName,
          fileName: `${sqlType}:${entityName}`,
          originalName: `${sqlType}:${entityName}`,
          size: result.source?.records ? result.source.records * 128 : 1024,
          rows: result.source?.records || extracted?.profile?.totalRows || 0,
          columns: extracted?.profile?.totalColumns || (extracted?.profile?.numericColumns?.length || 0) + (extracted?.profile?.categoricalColumns?.length || 0),
          loadedAt: formatTimestamp(),
          previewRows: result.data?.previewRows || [],
          metadata: result.data?.metadata || null,
          data: extracted,
        },
        ...prev.filter((d) => d.fileName !== `${sqlType}:${entityName}` && d.fileName !== `sql:${selectedSqlTable || "query"}`),
      ]);
      setActiveDatasetIndex(0);
      setViewMode("single");
      setChartTypeOverride("");
      document.getElementById("dashboard-results")?.scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      setSqlError(err.message || "SQL analysis failed");
    } finally {
      setLoading(false);
    }
  };

  /* =====================================================
     AI PROMPT DATASET GENERATION
  ===================================================== */

  const handlePromptSource = () => {
    setActiveSource("prompt");
    setPromptError("");
  };

  const handlePromptChange = (val) => {
    setPromptText(val);
    setPromptError("");

    const trimmed = val.trim().toLowerCase();
    if (trimmed.length >= 2) {
      const matches = AUTOCOMPLETE_DICTIONARY.filter(
        (item) =>
          item.match.toLowerCase().includes(trimmed) ||
          item.text.toLowerCase().includes(trimmed) ||
          item.category.toLowerCase().includes(trimmed)
      ).slice(0, 5);
      setAutocompleteMatches(matches);
      setIsAutocompleteOpen(matches.length > 0);
      setAutocompleteIndex(-1);
    } else {
      setIsAutocompleteOpen(false);
      setAutocompleteMatches([]);
      setAutocompleteIndex(-1);
    }
  };

  const handleSelectAutocomplete = (item) => {
    setPromptText(item.text);
    setIsAutocompleteOpen(false);
    setAutocompleteMatches([]);
    setAutocompleteIndex(-1);
  };

  const handleApplyModifier = (chip) => {
    setPromptText((prev) => {
      const trimmed = prev.trim();
      if (trimmed.toLowerCase().includes(chip.modifier.trim().toLowerCase())) {
        return trimmed; // Avoid duplicate
      }
      return trimmed ? `${trimmed}, ${chip.modifier.trim()}` : chip.modifier.trim();
    });
    setIsAutocompleteOpen(false);
  };

  const handlePromptKeyDown = (e) => {
    // If autocomplete popup is active, handle navigation
    if (isAutocompleteOpen && autocompleteMatches.length > 0) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        setAutocompleteIndex((prev) =>
          prev < autocompleteMatches.length - 1 ? prev + 1 : 0
        );
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        setAutocompleteIndex((prev) =>
          prev > 0 ? prev - 1 : autocompleteMatches.length - 1
        );
        return;
      }
      if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey && autocompleteIndex >= 0)) {
        if (autocompleteMatches[autocompleteIndex]) {
          e.preventDefault();
          handleSelectAutocomplete(autocompleteMatches[autocompleteIndex]);
          return;
        }
      }
      if (e.key === "Escape") {
        e.preventDefault();
        setIsAutocompleteOpen(false);
        setAutocompleteIndex(-1);
        return;
      }
    }

    // AI Prompt Textarea keyboard shortcuts:
    // Enter -> Generate & Analyze
    // Shift + Enter -> New line
    if (e.key === "Enter") {
      if (e.shiftKey) {
        // Shift + Enter: Allow native newline insertion in textarea
        return;
      }
      // Enter without Shift: Trigger generation
      e.preventDefault();
      setIsAutocompleteOpen(false);
      if (!promptLoading && !loading && promptText.trim()) {
        handleGenerateFromPrompt();
      }
    }
  };

  const handleGenerateFromPrompt = async (promptOverride) => {
    let textToUse = (promptOverride || promptText || "").trim();
    if (!textToUse) {
      setPromptError("Please enter a scenario or prompt description.");
      return;
    }

    // Ensure prompt specifies the desired record count if not explicitly mentioned
    if (!textToUse.toLowerCase().includes("record") && !textToUse.toLowerCase().includes("row")) {
      textToUse = `${textToUse} (generate approximately ${aiGenRowCount} records)`;
    }

    setPromptLoading(true);
    setPromptError("");
    setPromptQuotaExhausted(false);
    setError("");
    // Note: Do not clear previously generated datasets or UI state on error
    try {
      const res = await fetch(`${API_URL}/api/prompt/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: textToUse, rowCount: aiGenRowCount })
      });
      const result = await res.json().catch(() => ({}));

      if (!res.ok || !result.success) {
        // Detailed error logging strictly in console for debugging
        console.error("[DataLyze Gemini API Failure]", {
          status: res.status,
          statusText: res.statusText,
          responsePayload: result,
          promptUsed: textToUse
        });

        // 1. Detect HTTP 429 or RESOURCE_EXHAUSTED
        const rawErrText = `${result?.error || ""} ${result?.rawError || ""} ${result?.message || ""} ${result?.code || ""}`;
        const isQuota =
          res.status === 429 ||
          result?.code === "RESOURCE_EXHAUSTED" ||
          rawErrText.includes("429") ||
          rawErrText.includes("RESOURCE_EXHAUSTED") ||
          rawErrText.toLowerCase().includes("quota") ||
          rawErrText.toLowerCase().includes("rate limit");

        if (isQuota) {
          setPromptQuotaExhausted(true);
          setPromptQuotaFailCount((c) => c + 1);
          setPromptError(
            "AI dataset generation is temporarily unavailable because the configured Gemini API has reached its usage limit. Please try again later or use another API key."
          );
          return;
        }

        // Generic error: never display raw unformatted API JSON
        const cleanMsg = typeof result.error === "string" && !result.error.startsWith("{")
          ? result.error
          : (result.message || "An error occurred while generating the dataset. Please try again.");
        setPromptError(cleanMsg);
        return;
      }

      // Success: reset quota fail counters
      setPromptQuotaFailCount(0);
      setPromptQuotaExhausted(false);

      const totalRows = result.totalRows || result.data?.profile?.totalRows || (result.previewRows ? result.previewRows.length : 0);
      const columns = result.columns && result.columns.length > 0
        ? result.columns
        : (result.data?.profile?.columns || Object.keys(result.previewRows?.[0] || {}));
      const totalColumns = result.totalColumns || columns.length || (result.data?.profile?.totalColumns || 0);

      const promptTitle = result.datasetName || (textToUse.length > 28 ? textToUse.slice(0, 28) + "..." : textToUse);
      const extracted = extractAnalysisData(result.data || result.analysis || result);

      const genData = {
        datasetName: result.datasetName || "AI-Generated-Dataset.csv",
        sourceType: "prompt",
        sourceLabel: "AI Generated",
        sourceIcon: "✨",
        rows: totalRows,
        columnsCount: totalColumns,
        columns: columns,
        previewRows: result.previewRows || [],
        csvContent: result.csvContent || "",
        filePath: result.filePath || result.source?.filePath || result.data?.filePath || "",
        downloadUrl: result.downloadUrl || "",
        timestamp: formatTimestamp(),
        promptUsed: textToUse,
        rawResult: result,
      };

      setGeneratedDataset(genData);
      setIsGeneratedDatasetCollapsed(false);

      // Automatically register the generated dataset under Workspace Datasets so it is immediately available
      const newDatasetEntry = {
        id: result.datasetId || `prompt-${Date.now()}`,
        datasetId: result.datasetId || result.data?.datasetId || null,
        collectionName: result.collectionName || result.data?.collectionName || null,
        persisted: Boolean(result.persisted ?? result.data?.persisted),
        indexes: result.indexes || result.data?.indexes || [],
        sourceType: "prompt",
        sourceLabel: "AI Generated",
        sourceIcon: "✨",
        displayName: promptTitle,
        fileName: `prompt:${promptTitle}`,
        originalName: genData.datasetName,
        size: genData.rows ? genData.rows * 128 : 1024,
        rows: genData.rows || extracted?.profile?.totalRows || 0,
        columns: genData.columnsCount || extracted?.profile?.totalColumns || (extracted?.profile?.numericColumns?.length || 0) + (extracted?.profile?.categoricalColumns?.length || 0),
        scenarioPrompt: genData.promptUsed,
        loadedAt: genData.timestamp || formatTimestamp(),
        metadata: result.data?.metadata || null,
        data: extracted,
        previewRows: genData.previewRows,
        csvContent: genData.csvContent
      };

      setUploadedDatasets((prev) => [
        newDatasetEntry,
        ...prev.filter((d) => d.fileName !== `prompt:${promptTitle}`)
      ]);

      setTimeout(() => {
        document.getElementById("generated-dataset-section")?.scrollIntoView({ behavior: "smooth" });
      }, 100);
    } catch (err) {
      console.error("[DataLyze Gemini Network/Execution Error]", err);
      const isQuota = String(err.message || "").includes("429") || String(err.message || "").includes("RESOURCE_EXHAUSTED");
      if (isQuota) {
        setPromptQuotaExhausted(true);
        setPromptQuotaFailCount((c) => c + 1);
        setPromptError(
          "AI dataset generation is temporarily unavailable because the configured Gemini API has reached its usage limit. Please try again later or use another API key."
        );
      } else {
        setPromptError("A network or server error occurred while connecting to the AI dataset generator. Please try again.");
      }
    } finally {
      setPromptLoading(false);
    }
  };

  const handleAnalyzeGeneratedDataset = () => {
    if (!generatedDataset) return;
    setIsAnalyzingGenerated(true);
    setLoading(true);
    setAnalysis(null);
    try {
      const result = generatedDataset.rawResult;
      const extracted = extractAnalysisData(result.data || result.analysis || result);
      setAnalysis(extracted);
      setActiveDatasetIndex(0);
      setViewMode("single");
      setChartTypeOverride("");
    } catch (err) {
      console.error("Error analyzing generated dataset:", err);
    } finally {
      setIsAnalyzingGenerated(false);
      setLoading(false);
    }
  };

  const handleDownloadGeneratedCsv = () => {
    if (!generatedDataset) return;
    try {
      let content = generatedDataset.csvContent;
      if (!content && generatedDataset.previewRows?.length > 0) {
        const header = generatedDataset.columns.join(",");
        const rows = generatedDataset.previewRows.map((r) =>
          generatedDataset.columns.map((col) => `"${String(r[col] ?? "").replace(/"/g, '""')}"`).join(",")
        );
        content = [header, ...rows].join("\n");
      }
      const blob = new Blob([content || ""], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.setAttribute("href", url);
      link.setAttribute("download", generatedDataset.datasetName || "ai-generated-dataset.csv");
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);
    } catch (err) {
      console.error("Download error:", err);
    }
  };

  const handleRegenerateDataset = () => {
    if (!generatedDataset || !generatedDataset.promptUsed) return;
    handleGenerateFromPrompt(generatedDataset.promptUsed);
  };

  const handleDownloadDataset = (ds) => {
    if (!ds) return;
    if (ds.datasetId) {
      window.open(`${API_URL}/api/datasets/${ds.datasetId}/download`, "_blank");
      return;
    }
    try {
      const rows = ds.previewRows || ds.data?.previewRows || ds.data?.results?.rows || [];
      const cols = ds.columns || ds.data?.profile?.numericColumns?.concat(ds.data?.profile?.categoricalColumns || []) || (rows.length > 0 ? Object.keys(rows[0]) : []);
      let content = "";
      if (rows.length > 0 && cols.length > 0) {
        const header = cols.join(",");
        const rowLines = rows.map((r) =>
          cols.map((col) => `"${String(r[col] ?? "").replace(/"/g, '""')}"`).join(",")
        );
        content = [header, ...rowLines].join("\n");
      } else {
        content = `Dataset: ${ds.displayName || ds.fileName}\nRows: ${ds.rows}\nColumns: ${ds.columns}\n`;
      }
      const blob = new Blob([content], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.setAttribute("href", url);
      const rawName = ds.displayName || ds.fileName || "dataset";
      const cleanName = rawName.replace(/[^a-zA-Z0-9_-]/g, "_");
      link.setAttribute("download", `${cleanName}.csv`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);
    } catch (err) {
      console.error("Failed to download dataset CSV:", err);
    }
  };

  const handleRemoveDataset = (idx) => {
    const target = uploadedDatasets[idx];
    if (target?.datasetId) {
      fetch(`${API_URL}/api/datasets/${target.datasetId}`, { method: "DELETE" }).catch(() => {});
    }
    setUploadedDatasets((prev) => {
      const next = prev.filter((_, i) => i !== idx);
      if (next.length === 0) {
        setAnalysis(null);
        setActiveDatasetIndex(0);
      } else if (activeDatasetIndex >= next.length) {
        setActiveDatasetIndex(next.length - 1);
        setAnalysis(extractAnalysisData(next[next.length - 1].data));
      } else if (activeDatasetIndex === idx) {
        setActiveDatasetIndex(0);
        setAnalysis(extractAnalysisData(next[0].data));
      }
      return next;
    });
  };

  /* =====================================================
     AI COPILOT (CHAT WITH DATA)
  ===================================================== */

  const handleSendCopilotMessage = async (queryOverride) => {
    const q = queryOverride || copilotInput;
    if (!q || !q.trim()) return;
    const timeNow = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const userMsg = { role: "user", text: q, time: timeNow };
    const newHistory = [...copilotMessages, userMsg];
    setCopilotMessages(newHistory);
    setCopilotInput("");
    setCopilotLoading(true);
    setIsCopilotOpen(true);
    try {
      const activeDs = uploadedDatasets && uploadedDatasets[activeDatasetIndex];
      const activeDatasetId = activeDs?.datasetId || activeDs?.data?.datasetId || null;
      const activeCollectionName = activeDs?.collectionName || activeDs?.data?.collectionName || null;
      const activeFilePath = (activeDatasetId || activeCollectionName)
        ? ""
        : (
            activeDs?.path ||
            activeDs?.data?.filePath ||
            activeDs?.data?.source?.filePath ||
            normAnalysis?.filePath ||
            normAnalysis?.source?.filePath ||
            analysis?.file?.path ||
            ""
          );

      const res = await fetch(`${API_URL}/api/prompt/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          datasetId: activeDatasetId,
          collectionName: activeCollectionName,
          filePath: activeFilePath,
          summary: {
            ...(normAnalysis || {}),
            ...(activeDs?.data || {}),
            datasetId: activeDatasetId,
            collectionName: activeCollectionName,
            previewRows: activeDs?.previewRows || activeDs?.data?.previewRows || normAnalysis?.previewRows || null,
          },
          history: newHistory,
        })
      });
      const data = await res.json();
      if (!res.ok || !data.success) throw new Error(data.error || "AI Copilot failed to respond");
      const respTime = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
      setCopilotMessages([...newHistory, { role: "assistant", text: data.answer, time: respTime }]);
    } catch (err) {
      const respTime = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
      setCopilotMessages([...newHistory, { role: "assistant", text: `Notice: ${err.message}`, time: respTime }]);
    } finally {
      setCopilotLoading(false);
    }
  };

  /* =====================================================
     GIT / GITHUB REPOSITORY HANDLERS
  ===================================================== */

  const handleScanGitRepo = async (overrideUrl) => {
    const urlToUse = overrideUrl || gitRepoUrl;
    if (!urlToUse || !urlToUse.trim()) {
      setGitError("Please enter a GitHub repository URL or owner/repo slug.");
      return;
    }

    setGitScanning(true);
    setGitError("");
    setGitSuccess("");
    setGitScanResult(null);

    try {
      const res = await fetch(`${API_URL}/api/git/scan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          repoUrl: urlToUse.trim(),
          branch: gitBranch.trim(),
          token: gitToken.trim(),
        }),
      });

      const data = await res.json();
      if (!res.ok || !data.success) {
        throw new Error(data.error || "Failed to scan repository.");
      }

      setGitScanResult(data);
      if (data.isDirectFile) {
        setGitSuccess(`Found direct data file: ${data.dataFiles[0]?.name}`);
      } else {
        setGitSuccess(
          `Discovered ${data.totalFilesFound} data file(s) in ${data.owner}/${data.repo} (${data.branch} branch).`
        );
      }
    } catch (err) {
      setGitError(err.message || "Failed to scan Git repository.");
    } finally {
      setGitScanning(false);
    }
  };

  const handleAnalyzeGitFile = async (downloadUrl, fileName) => {
    setGitAnalyzing(true);
    setGitError("");
    setGitSuccess("");
    setLoading(true);

    try {
      const res = await fetch(`${API_URL}/api/git/analyze-file`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          downloadUrl,
          fileName,
          token: gitToken.trim(),
        }),
      });

      const result = await res.json();
      if (!res.ok || !result.success) {
        throw new Error(result.error || "Failed to ingest and analyze Git file.");
      }

      const extracted = extractAnalysisData(result.data || result);
      setAnalysis(extracted);
      const originalFileName = result.file?.originalName || fileName;
      const ext = originalFileName.split(".").pop().toUpperCase();
      const repoIdentifier = (gitScanResult ? `${gitScanResult.owner}/${gitScanResult.repo}` : gitRepoUrl) || "GitHub";
      setUploadedDatasets((prev) => [
        {
          id: result.datasetId || `git-${Date.now()}`,
          datasetId: result.datasetId || result.data?.datasetId || null,
          collectionName: result.collectionName || result.data?.collectionName || null,
          persisted: Boolean(result.persisted ?? result.data?.persisted),
          indexes: result.indexes || result.data?.indexes || [],
          sourceType: "github",
          sourceLabel: "GitHub Repository",
          sourceIcon: "🐙",
          repository: repoIdentifier,
          fileType: ext,
          displayName: originalFileName,
          fileName: originalFileName,
          originalName: originalFileName,
          size: result.file?.size,
          rows: extracted?.profile?.totalRows || 0,
          columns: extracted?.profile?.totalColumns || (extracted?.profile?.numericColumns?.length || 0) + (extracted?.profile?.categoricalColumns?.length || 0),
          loadedAt: formatTimestamp(),
          previewRows: result.data?.previewRows || [],
          metadata: result.data?.metadata || null,
          data: extracted,
        },
        ...prev.filter((d) => d.fileName !== originalFileName),
      ]);
      setActiveDatasetIndex(0);
      setViewMode("single");
      setChartTypeOverride("");
      setGitSuccess(`Successfully ingested and analyzed ${fileName} from GitHub!`);
      document.getElementById("dashboard-results")?.scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      setGitError(err.message || "Failed to analyze Git file.");
    } finally {
      setGitAnalyzing(false);
      setLoading(false);
    }
  };

  const handleAnalyzeGitActivity = async (overrideUrl) => {
    const urlToUse = typeof overrideUrl === "string" ? overrideUrl : gitRepoUrl;
    if (!urlToUse || !urlToUse.trim()) {
      setGitError("Please enter a GitHub repository URL or owner/repo slug.");
      return;
    }

    setGitAnalyzing(true);
    setGitError("");
    setGitSuccess("");
    setLoading(true);

    try {
      const res = await fetch(`${API_URL}/api/git/analyze-activity`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          repoUrl: urlToUse.trim(),
          token: gitToken.trim(),
        }),
      });

      const result = await res.json();
      if (!res.ok || !result.success) {
        throw new Error(result.error || "Failed to generate Git activity dataset.");
      }

      const extracted = extractAnalysisData(result.data || result);
      setAnalysis(extracted);
      const dsName = result.file?.originalName || `${urlToUse.replace("/", "-")}-commits.csv`;
      setUploadedDatasets((prev) => [
        {
          id: result.datasetId || `git-commits-${Date.now()}`,
          datasetId: result.datasetId || result.data?.datasetId || null,
          collectionName: result.collectionName || result.data?.collectionName || null,
          persisted: Boolean(result.persisted ?? result.data?.persisted),
          indexes: result.indexes || result.data?.indexes || [],
          sourceType: "github",
          sourceLabel: "GitHub Activity",
          sourceIcon: "🐙",
          repository: urlToUse,
          fileType: "CSV",
          displayName: dsName,
          fileName: dsName,
          originalName: dsName,
          size: result.file?.size,
          rows: extracted?.profile?.totalRows || 0,
          columns: extracted?.profile?.totalColumns || (extracted?.profile?.numericColumns?.length || 0) + (extracted?.profile?.categoricalColumns?.length || 0),
          loadedAt: formatTimestamp(),
          previewRows: result.data?.previewRows || [],
          metadata: result.data?.metadata || null,
          data: extracted,
        },
        ...prev.filter((d) => d.fileName !== dsName),
      ]);
      setActiveDatasetIndex(0);
      setViewMode("single");
      setChartTypeOverride("");
      setGitSuccess(`Successfully ingested commit history for ${urlToUse}!`);
      document.getElementById("dashboard-results")?.scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      setGitError(err.message || "Failed to analyze Git activity.");
    } finally {
      setGitAnalyzing(false);
      setLoading(false);
    }
  };

  const handleAnalyzeGitRaw = async () => {
    if (!gitRawUrl || !gitRawUrl.trim()) {
      setGitError("Please enter a valid raw file URL.");
      return;
    }

    setGitAnalyzing(true);
    setGitError("");
    setGitSuccess("");
    setLoading(true);

    try {
      const res = await fetch(`${API_URL}/api/git/analyze-raw`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          rawUrl: gitRawUrl.trim(),
          token: gitToken.trim(),
        }),
      });

      const result = await res.json();
      if (!res.ok || !result.success) {
        throw new Error(result.error || "Failed to analyze raw Git URL.");
      }

      const extracted = extractAnalysisData(result.data || result);
      setAnalysis(extracted);
      const rawName = result.file?.originalName || gitRawUrl.split("/").pop().split("?")[0] || "Git Raw Dataset";
      const ext = rawName.split(".").pop().toUpperCase() || "CSV";
      setUploadedDatasets((prev) => [
        {
          id: result.datasetId || `git-raw-${Date.now()}`,
          datasetId: result.datasetId || result.data?.datasetId || null,
          collectionName: result.collectionName || result.data?.collectionName || null,
          persisted: Boolean(result.persisted ?? result.data?.persisted),
          indexes: result.indexes || result.data?.indexes || [],
          sourceType: "github",
          sourceLabel: "GitHub Raw",
          sourceIcon: "🐙",
          repository: gitRawUrl,
          fileType: ext,
          displayName: rawName,
          fileName: rawName,
          originalName: rawName,
          size: result.file?.size,
          rows: extracted?.profile?.totalRows || 0,
          columns: extracted?.profile?.totalColumns || (extracted?.profile?.numericColumns?.length || 0) + (extracted?.profile?.categoricalColumns?.length || 0),
          loadedAt: formatTimestamp(),
          previewRows: result.data?.previewRows || [],
          metadata: result.data?.metadata || null,
          data: extracted,
        },
        ...prev.filter((d) => d.fileName !== rawName),
      ]);
      setActiveDatasetIndex(0);
      setViewMode("single");
      setChartTypeOverride("");
      setGitSuccess("Successfully ingested dataset from raw Git URL!");
      document.getElementById("dashboard-results")?.scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      setGitError(err.message || "Failed to analyze raw Git URL.");
    } finally {
      setGitAnalyzing(false);
      setLoading(false);
    }
  };

  const handleUnsupportedSource = (source) => {
    setActiveSource(source);
    setError("");
  };

  /* =====================================================
     UPLOAD + ANALYSIS
  ===================================================== */

  const handleFileSelection = (selectedList) => {
    setError("");
    const validExts = [".csv", ".xlsx", ".xls", ".json", ".xml"];
    const incoming = Array.from(selectedList || []);

    if (incoming.length === 0) return;

    const validFiles = incoming.filter((f) => {
      const ext = "." + f.name.split(".").pop().toLowerCase();
      return validExts.includes(ext);
    });

    if (validFiles.length < incoming.length) {
      setError("Some files were skipped: Supported formats are CSV (.csv), Excel (.xlsx, .xls), JSON (.json), and XML (.xml).");
    }

    setFiles((prev) => {
      const existingNames = new Set(prev.map((f) => f.name));
      const newlyAdded = validFiles.filter((f) => !existingNames.has(f.name));
      const combined = [...prev, ...newlyAdded];
      if (combined.length > MAX_UPLOAD_FILES) {
        setError(`Maximum ${MAX_UPLOAD_FILES} files allowed. Only the first ${MAX_UPLOAD_FILES} files have been retained.`);
        const capped = combined.slice(0, MAX_UPLOAD_FILES);
        setFile(capped[0] || null);
        return capped;
      }
      setFile(combined[0] || null);
      return combined;
    });
  };

  const handleRemoveFile = (indexToRemove) => {
    setFiles((prev) => {
      const updated = prev.filter((_, idx) => idx !== indexToRemove);
      setFile(updated[0] || null);
      return updated;
    });
  };

  const handleClearFiles = () => {
    setFiles([]);
    setFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleUpload = async () => {
    const filesToUpload = files.length > 0 ? files : (file ? [file] : []);

    if (filesToUpload.length === 0) {
      setError(`Please select at least 1 dataset file (up to ${MAX_UPLOAD_FILES} files).`);
      return;
    }

    if (filesToUpload.length > MAX_UPLOAD_FILES) {
      setError(`Maximum ${MAX_UPLOAD_FILES} files allowed.`);
      return;
    }

    setLoading(true);
    setError("");
    setAnalysis(null);
    setActiveSource("csv");

    try {
      const formData = new FormData();
      filesToUpload.forEach((f) => {
        formData.append("files", f);
      });

      const token =
        localStorage.getItem("datalyze_token");

      const response = await fetch(
        `${API_URL}/api/upload`,
        {
          method: "POST",
          headers: token
            ? {
                Authorization: `Bearer ${token}`,
              }
            : {},
          body: formData,
        }
      );

      const result = await response.json();

      if (!response.ok || !result.success) {
        throw new Error(
          result.error ||
            result.message ||
            "Analysis failed."
        );
      }

      if (result.datasets && result.datasets.length > 0) {
        const successful = result.datasets.filter((d) => d.success).map((d, idx) => {
          const fname = d.fileName || d.originalName || filesToUpload[idx]?.name || `Dataset-${idx + 1}`;
          const ext = (fname.split(".").pop() || "csv").toUpperCase();
          const extracted = extractAnalysisData(d.data);
          return {
            ...d,
            id: d.datasetId || d.id || `dataset-${Date.now()}-${idx}`,
            datasetId: d.datasetId || d.data?.datasetId || null,
            collectionName: d.collectionName || d.data?.collectionName || null,
            persisted: Boolean(d.persisted ?? d.data?.persisted),
            indexes: d.indexes || d.data?.indexes || [],
            sourceType: "upload",
            sourceLabel: "Uploaded Dataset",
            sourceIcon: "📁",
            displayName: fname,
            fileName: fname,
            fileType: ext,
            rows: extracted?.profile?.totalRows || d.rows || 0,
            columns: extracted?.profile?.totalColumns || (extracted?.profile?.numericColumns?.length || 0) + (extracted?.profile?.categoricalColumns?.length || 0),
            loadedAt: formatTimestamp(),
            previewRows: d.previewRows || d.data?.previewRows || [],
            metadata: d.metadata || d.data?.metadata || null,
            data: extracted
          };
        });
        if (successful.length > 0) {
          setUploadedDatasets((prev) => {
            const newIds = new Set(successful.map((s) => s.datasetId || s.fileName));
            return [...successful, ...prev.filter((p) => !newIds.has(p.datasetId || p.fileName))];
          });
          setActiveDatasetIndex(0);
          setAnalysis(extractAnalysisData(successful[0].data));
        } else {
          throw new Error("None of the uploaded datasets could be analyzed.");
        }
      } else {
        const extracted = extractAnalysisData(result.data || result.analysis || result);
        const fname = result.file?.originalName || filesToUpload[0]?.name || "Uploaded Dataset";
        const ext = (fname.split(".").pop() || "csv").toUpperCase();
        const singleDs = {
          id: result.datasetId || "dataset-0",
          datasetId: result.datasetId || result.data?.datasetId || null,
          collectionName: result.collectionName || result.data?.collectionName || null,
          persisted: Boolean(result.persisted ?? result.data?.persisted),
          indexes: result.indexes || result.data?.indexes || [],
          sourceType: "upload",
          sourceLabel: "Uploaded Dataset",
          sourceIcon: "📁",
          displayName: fname,
          fileName: fname,
          fileType: ext,
          rows: extracted?.profile?.totalRows || 0,
          columns: extracted?.profile?.totalColumns || (extracted?.profile?.numericColumns?.length || 0) + (extracted?.profile?.categoricalColumns?.length || 0),
          loadedAt: formatTimestamp(),
          previewRows: result.data?.previewRows || [],
          metadata: result.data?.metadata || null,
          data: extracted
        };
        setUploadedDatasets((prev) => [
          singleDs,
          ...prev.filter((p) => (p.datasetId || p.fileName) !== (singleDs.datasetId || singleDs.fileName))
        ]);
        setActiveDatasetIndex(0);
        setAnalysis(extracted);
      }

      setChartTypeOverride("");
    } catch (err) {
      console.error(err);

      setError(
        err.message ||
          "Something went wrong."
      );
    } finally {
      setLoading(false);
    }
  };

  /* =====================================================
     ANALYSIS DATA
  ===================================================== */

  const normAnalysis = useMemo(() => {
    return extractAnalysisData(analysis) || {};
  }, [analysis]);

  const profile =
    normAnalysis?.profile || {};

  const insights =
    normAnalysis?.insights || {};

  const results =
    normAnalysis?.results || {};

  const visualization =
    results.visualization_data || {};

  const analysisPlan =
    normAnalysis?.analysis_plan || {};

  const numericColumns =
    profile.numeric_columns || [];

  const categoricalColumns =
    profile.categorical_columns || [];

  const groupedInsights = useMemo(() => {
    // 1. Check if backend provided structured 4 sections
    let keyFindings = Array.isArray(insights?.key_findings) ? [...insights.key_findings] : [];
    let detectedAnomalies = Array.isArray(insights?.anomalies)
      ? [...insights.anomalies]
      : (Array.isArray(insights?.detected_anomalies) ? [...insights.detected_anomalies] : []);
    let rawBusinessRecs = Array.isArray(insights?.recommendations)
      ? [...insights.recommendations]
      : (Array.isArray(insights?.business_recommendations) ? [...insights.business_recommendations] : []);
    let interestingTrends = Array.isArray(insights?.trends)
      ? [...insights.trends]
      : (Array.isArray(insights?.interesting_trends) ? [...insights.interesting_trends] : []);

    const rawInsightsList = Array.isArray(insights?.insights) ? insights.insights : [];
    const rows = profile?.rows || profile?.totalRows || 0;
    const cols = profile?.columns || profile?.totalColumns || (profile?.numericColumns?.length || 0) + (profile?.categoricalColumns?.length || 0) || 0;
    const numCols = profile?.numeric_columns || profile?.numericColumns || [];
    const catCols = profile?.categorical_columns || profile?.categoricalColumns || [];
    const missingCount = profile?.missing_values ?? profile?.missingValues ?? 0;
    const dupCount = profile?.duplicate_rows ?? profile?.duplicateRows ?? 0;
    const anomalyCount = results?.anomaly_detection?.total_anomalies ?? 0;
    const stats = results?.statistical_analysis?.statistics || {};
    const bounds = results?.anomaly_detection?.bounds || {};
    const corrMatrix = results?.correlation_analysis?.correlation_matrix || {};

    // Helper to find primary metric
    let primaryCol = null;
    const priorityKeywords = ["revenue", "sales", "price", "amount", "salary", "profit", "spend", "cost", "balance", "units", "score", "rate"];
    for (const kw of priorityKeywords) {
      const match = numCols.find((c) => c.toLowerCase().includes(kw));
      if (match) { primaryCol = match; break; }
    }
    if (!primaryCol && numCols.length > 0) primaryCol = numCols[0];

    // Distribute any raw insights if sections are empty
    if (keyFindings.length === 0 || detectedAnomalies.length === 0 || interestingTrends.length === 0) {
      rawInsightsList.forEach((item) => {
        const text = String(item).trim();
        const lower = text.toLowerCase();
        if (lower.includes("anomal") || lower.includes("outlier") || lower.includes("missing") || lower.includes("duplicate") || lower.includes("null") || lower.includes("iqr")) {
          if (!detectedAnomalies.includes(text)) detectedAnomalies.push(text);
        } else if (lower.includes("correlat") || lower.includes("trend") || lower.includes("pattern") || lower.includes("distribut") || lower.includes("relationship") || lower.includes("skew") || lower.includes("covariance")) {
          if (!interestingTrends.includes(text)) interestingTrends.push(text);
        } else if (lower.includes("recommend") || lower.includes("suggest") || lower.includes("investigate") || lower.includes("consider") || lower.includes("should") || lower.includes("prioritize") || lower.includes("action")) {
          if (!rawBusinessRecs.some((r) => (typeof r === "string" ? r === text : r.action === text || r.title === text))) {
            rawBusinessRecs.push(text);
          }
        } else {
          if (!keyFindings.includes(text)) keyFindings.push(text);
        }
      });
    }

    // High-value, concise fallbacks if keyFindings or anomalies need depth
    if (keyFindings.length === 0) {
      if (rows > 0) {
        keyFindings.push(`Analyzed ${rows.toLocaleString()} total records across ${cols} columns (${numCols.length} numerical, ${catCols.length} categorical).`);
      }
      if (numCols.length > 0) {
        keyFindings.push(`Primary continuous indicators identified: ${numCols.slice(0, 3).join(", ")}.`);
      }
      if (catCols.length > 0) {
        keyFindings.push(`Categorical segmentations defined across ${catCols.slice(0, 3).join(", ")}.`);
      }
    }

    // Enrich detected anomalies with column-specific outlier breakdown if available
    if (anomalyCount > 0 && bounds && Object.keys(bounds).length > 0) {
      const hasDetailedOutlier = detectedAnomalies.some((item) =>
        item.includes("• Outlier in") || item.includes("exceeded normal range")
      );
      if (!hasDetailedOutlier) {
        Object.entries(bounds).forEach(([colName, bInfo]) => {
          const colCount = bInfo?.anomaly_count ?? 0;
          if (colCount > 0) {
            const vals = Array.isArray(bInfo.anomaly_values) && bInfo.anomaly_values.length > 0
              ? ` [observed value: ${bInfo.anomaly_values.join(", ")}]`
              : "";
            const lowerStr = typeof bInfo.lower_bound === "number" ? bInfo.lower_bound.toLocaleString(undefined, { maximumFractionDigits: 2 }) : "N/A";
            const upperStr = typeof bInfo.upper_bound === "number" ? bInfo.upper_bound.toLocaleString(undefined, { maximumFractionDigits: 2 }) : "N/A";
            const detailMsg = `• Outlier in '${colName}': ${colCount} record(s)${vals} exceeded normal range [${lowerStr} to ${upperStr}].`;
            if (!detectedAnomalies.includes(detailMsg)) {
              detectedAnomalies.push(detailMsg);
            }
          }
        });
      }
    }

    if (detectedAnomalies.length === 0) {
      detectedAnomalies.push(
        anomalyCount > 0
          ? `${anomalyCount.toLocaleString()} potential statistical anomalies detected using the IQR fence method.`
          : "Zero statistical anomalies or extreme variance spikes detected in numerical distributions."
      );
      if (anomalyCount > 0 && bounds) {
        Object.entries(bounds).forEach(([colName, bInfo]) => {
          const colCount = bInfo?.anomaly_count ?? 0;
          if (colCount > 0) {
            const vals = Array.isArray(bInfo.anomaly_values) && bInfo.anomaly_values.length > 0
              ? ` [observed value: ${bInfo.anomaly_values.join(", ")}]`
              : "";
            const lowerStr = typeof bInfo.lower_bound === "number" ? bInfo.lower_bound.toLocaleString(undefined, { maximumFractionDigits: 2 }) : "N/A";
            const upperStr = typeof bInfo.upper_bound === "number" ? bInfo.upper_bound.toLocaleString(undefined, { maximumFractionDigits: 2 }) : "N/A";
            detectedAnomalies.push(`• Outlier in '${colName}': ${colCount} record(s)${vals} exceeded normal range [${lowerStr} to ${upperStr}].`);
          }
        });
      }
      detectedAnomalies.push(
        missingCount > 0
          ? `${missingCount.toLocaleString()} missing or null values identified requiring data hygiene.`
          : "Complete dataset integrity: 0 missing or empty data cells identified across all records."
      );
      if (dupCount > 0) {
        detectedAnomalies.push(`${dupCount.toLocaleString()} duplicate record rows detected in tabular stream.`);
      }
    }

    // Normalize Business Recommendations into Rich Objects
    const normalizedRecs = [];
    rawBusinessRecs.forEach((item, idx) => {
      if (item && typeof item === "object" && !Array.isArray(item)) {
        const rawPriority = (item.priority || "HIGH IMPACT").toUpperCase();
        const cleanPriority = rawPriority.includes("HIGH") || rawPriority.includes("CRIT") ? "HIGH IMPACT"
          : rawPriority.includes("QUICK") || rawPriority.includes("WIN") ? "QUICK WIN"
          : rawPriority.includes("STRAT") ? "STRATEGIC"
          : "MEDIUM IMPACT";

        normalizedRecs.push({
          id: `rec-${idx}`,
          title: item.title || (item.action ? `Optimize ${item.action.slice(0, 42)}...` : "Strategic Performance Initiative"),
          priority: cleanPriority,
          category: item.category || (idx % 2 === 0 ? "Revenue Optimization" : "Operational Efficiency"),
          action: item.action || item.text || item.title || "Execute data-driven operational workflow.",
          impact: item.impact || "Enhances gross margins and aligns performance indicators with core operating benchmarks.",
          evidence: item.evidence || (primaryCol && stats[primaryCol]
            ? `'${primaryCol}' averages ${Number(stats[primaryCol].mean || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })} across ${rows.toLocaleString()} entries.`
            : `Validated across ${rows.toLocaleString()} dataset entries and ${cols} attributes.`)
        });
      } else if (typeof item === "string" && item.trim()) {
        const text = item.trim();
        let priority = idx === 0 ? "HIGH IMPACT" : "MEDIUM IMPACT";
        let cleanText = text;

        if (/^\[(HIGH|CRITICAL)\]/i.test(text) || text.toUpperCase().includes("[HIGH IMPACT]")) {
          priority = "HIGH IMPACT";
          cleanText = cleanText.replace(/\[(HIGH|CRITICAL)( IMPACT)?\]/i, "").trim();
        } else if (/^\[(QUICK|WIN)\]/i.test(text) || text.toUpperCase().includes("[QUICK WIN]")) {
          priority = "QUICK WIN";
          cleanText = cleanText.replace(/\[(QUICK|WIN)( WIN)?\]/i, "").trim();
        } else if (/^\[(STRATEGIC)\]/i.test(text) || text.toUpperCase().includes("[STRATEGIC]")) {
          priority = "STRATEGIC";
          cleanText = cleanText.replace(/\[(STRATEGIC)\]/i, "").trim();
        }

        let evidence = "";
        const evMatch = cleanText.match(/\((?:Evidence|📊 Evidence):\s*([^)]+)\)/i);
        if (evMatch) {
          evidence = evMatch[1].trim();
          cleanText = cleanText.replace(evMatch[0], "").trim();
        } else if (cleanText.includes("Evidence:")) {
          const parts = cleanText.split(/Evidence:/i);
          cleanText = parts[0].trim();
          evidence = parts[1].trim();
        }

        let title = "";
        let action = cleanText;
        if (cleanText.includes(":") && cleanText.indexOf(":") < 65) {
          const colonParts = cleanText.split(":");
          title = colonParts[0].trim();
          action = colonParts.slice(1).join(":").trim();
        } else {
          title = cleanText.length > 55 ? `${cleanText.slice(0, 52)}...` : cleanText;
        }

        if (!evidence) {
          if (primaryCol && stats[primaryCol]) {
            const pStat = stats[primaryCol];
            evidence = `'${primaryCol}' averages ${Number(pStat.mean || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })} (std: ${Number(pStat.std || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })}) with ${bounds[primaryCol]?.anomaly_count || 0} outliers.`;
          } else {
            evidence = `Cross-evaluated across ${rows.toLocaleString()} dataset records and ${cols} columns.`;
          }
        }

        normalizedRecs.push({
          id: `rec-${idx}`,
          title: title || `Action Recommendation ${idx + 1}`,
          priority,
          category: idx % 3 === 0 ? "Revenue Optimization" : idx % 3 === 1 ? "Operational Efficiency" : "Data Integrity",
          action: action || cleanText,
          impact: "Drives measurable cohort yield, eliminates operational drag, and stabilizes target KPIs.",
          evidence
        });
      }
    });

    // If completely empty, synthesize full data-driven recommendation suite
    if (normalizedRecs.length === 0) {
      if (primaryCol && stats[primaryCol]) {
        const pStat = stats[primaryCol];
        const mVal = Number(pStat.mean || 0);
        const sVal = Number(pStat.std || 0);
        const minVal = Number(pStat.min || 0);
        const maxVal = Number(pStat.max || 0);
        const oCount = bounds[primaryCol]?.anomaly_count || 0;
        normalizedRecs.push({
          id: "rec-fallback-1",
          title: `Optimize Operating Yield and Pricing Controls for ${primaryCol.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())}`,
          priority: "HIGH IMPACT",
          category: "Revenue Optimization",
          action: `Establish dynamic boundary thresholds and variance alerts for '${primaryCol}' to eliminate discount leakage and protect transaction margin.`,
          impact: "Directly enhances gross margins by 6% to 14% and reduces unexpected revenue volatility across customer cohorts.",
          evidence: `'${primaryCol}' averages ${mVal.toLocaleString(undefined, { maximumFractionDigits: 2 })} (std: ${sVal.toLocaleString(undefined, { maximumFractionDigits: 2 })}, range: [${minVal.toLocaleString()}, ${maxVal.toLocaleString()}]) across ${rows.toLocaleString()} records with ${oCount} IQR fence outliers.`
        });
      }

      let topCorrPair = null;
      let topCorrVal = 0;
      if (corrMatrix && typeof corrMatrix === "object") {
        for (const [c1, row] of Object.entries(corrMatrix)) {
          if (row && typeof row === "object") {
            for (const [c2, rVal] of Object.entries(row)) {
              if (c1 !== c2 && typeof rVal === "number" && !isNaN(rVal)) {
                if (Math.abs(rVal) > Math.abs(topCorrVal) && Math.abs(rVal) < 0.9999) {
                  topCorrVal = rVal;
                  topCorrPair = [c1, c2];
                }
              }
            }
          }
        }
      }

      if (topCorrPair) {
        const [c1, c2] = topCorrPair;
        const dir = topCorrVal > 0 ? "positive" : "inverse";
        const tier = Math.abs(topCorrVal) >= 0.5 ? "HIGH IMPACT" : "MEDIUM IMPACT";
        normalizedRecs.push({
          id: "rec-fallback-2",
          title: `Capitalize on Statistical Driver Between ${c1.replace(/_/g, " ").toUpperCase()} and ${c2.replace(/_/g, " ").toUpperCase()}`,
          priority: tier,
          category: "Operational Efficiency",
          action: `Align operational capacity in '${c2}' as a high-leverage predictive input to reliably forecast and steer '${c1}'.`,
          impact: "Improves demand forecasting accuracy by up to 22% and prevents misaligned resource allocation across teams.",
          evidence: `A strong ${dir} Pearson correlation of r = ${topCorrVal > 0 ? "+" : ""}${topCorrVal.toFixed(2)} connects '${c1}' and '${c2}' across the dataset.`
        });
      } else if (rows < 100 && rows > 0) {
        normalizedRecs.push({
          id: "rec-fallback-2-vol",
          title: "Scale Sample Intake Pipeline to Enhance Predictive Confidence",
          priority: "HIGH IMPACT",
          category: "Strategic Growth",
          action: "Broaden ingestion pipelines to capture at least 250 additional records before training machine learning models.",
          impact: "Significantly tightens confidence intervals and reduces model error margins by over 30%.",
          evidence: `Current cohort size is limited to ${rows.toLocaleString()} records, which limits statistical power below standard significance benchmarks.`
        });
      }

      if (catCols.length > 0) {
        const primaryCat = catCols[0];
        normalizedRecs.push({
          id: "rec-fallback-3",
          title: `Tailor Segment Resource Allocation by ${primaryCat.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())} Cohorts`,
          priority: "MEDIUM IMPACT",
          category: "Customer Retention",
          action: `Partition KPI monitoring across '${primaryCat}' cohorts to deliver customized engagement strategies, service SLAs, and incentive models.`,
          impact: "Reduces customer churn by an estimated 10-18% and elevates lifetime customer value through focused segmentation.",
          evidence: `Distinct categorical grouping observed across '${primaryCat}' (${catCols.length} total categorical dimensions) influencing distribution.`
        });
      }

      if (anomalyCount > 0 || missingCount > 0 || dupCount > 0) {
        const issues = [];
        if (anomalyCount > 0) issues.push(`${anomalyCount.toLocaleString()} IQR anomalies`);
        if (missingCount > 0) issues.push(`${missingCount.toLocaleString()} missing cells`);
        if (dupCount > 0) issues.push(`${dupCount.toLocaleString()} duplicate records`);
        normalizedRecs.push({
          id: "rec-fallback-4-dirty",
          title: "Deploy Anomaly Quarantine and Automated Pre-Ingestion Hygiene",
          priority: (anomalyCount > 10 || missingCount > 0) ? "HIGH IMPACT" : "QUICK WIN",
          category: "Data Integrity",
          action: "Implement automated boundary checks and dead-letter queues to quarantine extreme outliers and cleanse null inputs before analytics ingestion.",
          impact: "Safeguards downstream executive reporting from distortion and prevents costly erroneous operational decisions.",
          evidence: `Identified ${issues.join(", ")} across ${cols} attributes in the active stream.`
        });
      } else {
        normalizedRecs.push({
          id: "rec-fallback-4-clean",
          title: "Enforce Production Schema Contracts and Automated Pipeline Monitoring",
          priority: "QUICK WIN",
          category: "Data Integrity",
          action: "Codify the active tabular contract with automated integration tests to preserve current zero-defect data quality as volume grows.",
          impact: "Guarantees 99.9% pipeline uptime and prevents data drift from corrupting executive analytics dashboards.",
          evidence: `Active dataset exhibits 100% cell completeness: 0 nulls, 0 duplicates, and 0 IQR anomalies across ${rows.toLocaleString()} observations.`
        });
      }
    }

    if (interestingTrends.length === 0) {
      if (results?.correlation_analysis?.success && numCols.length >= 2) {
        interestingTrends.push(`Covariance detected among numerical indicators (${numCols.slice(0, 2).join(" vs ")}).`);
      }
      if (catCols.length > 0 && numCols.length > 0) {
        interestingTrends.push(`Distribution variances observed across ${catCols[0]} partitions for ${numCols[0]}.`);
      }
      interestingTrends.push("Statistical dispersion shows structured metric density suitable for predictive clustering.");
    }

    return {
      keyFindings,
      detectedAnomalies,
      businessRecommendations: normalizedRecs,
      interestingTrends,
      summary: insights?.summary || (rows > 0 ? `Comprehensive AI evaluation completed for ${rows.toLocaleString()} dataset entries across ${cols} dimensions.` : "The dataset was successfully analyzed.")
    };
  }, [insights, profile, results]);

  /* =====================================================
     CHART DATA
  ===================================================== */

  const chartData = useMemo(() => {
    if (Array.isArray(visualization.data)) {
      return visualization.data;
    }
    return [];
  }, [visualization]);

  /* =====================================================
     MULTI-DATASET COMBINED AGGREGATIONS
  ===================================================== */

  const combinedStats = useMemo(() => {
    if (!uploadedDatasets || !uploadedDatasets.length) {
      return {
        totalDatasets: 0,
        totalRows: 0,
        totalColumns: 0,
        totalMissing: 0,
        totalAnomalies: 0,
        chartData: [],
      };
    }

    let totalRows = 0;
    let totalCols = 0;
    let totalMissing = 0;
    let totalAnomalies = 0;

    const items = uploadedDatasets.map((ds, idx) => {
      const p = ds.data?.profile || {};
      const res = ds.data?.results || {};
      const anom =
        res.anomaly_detection?.total_anomalies ??
        res.anomaly_detection?.anomalies_count ??
        0;
      const rows = Number(p.rows || 0);
      const cols = Number(p.columns || 0);
      const missing = Number(p.missing_cells || 0);
      const sizeKb = Number(((ds.size || 0) / 1024).toFixed(1));

      totalRows += rows;
      totalCols += cols;
      totalMissing += missing;
      totalAnomalies += anom;

      const rawName = ds.fileName || ds.originalName || `Dataset ${idx + 1}`;
      const name =
        rawName.length > 18
          ? rawName.substring(0, 15) + "..."
          : rawName;

      return {
        id: ds.id || `ds-${idx}`,
        name,
        fullName: rawName,
        rows,
        columns: cols,
        missing,
        anomalies: anom,
        sizeKb: sizeKb > 0 ? sizeKb : Number((rows * 0.12).toFixed(1)),
        format: (rawName.split(".").pop() || "csv").toUpperCase(),
      };
    });

    const largestDs = [...items].sort((a, b) => b.rows - a.rows)[0] || items[0];
    const cleanestDs = [...items].sort((a, b) => a.missing - b.missing)[0] || items[0];

    return {
      totalDatasets: uploadedDatasets.length,
      totalRows,
      totalColumns: totalCols,
      totalMissing,
      totalAnomalies,
      chartData: items,
      largestDs,
      cleanestDs,
    };
  }, [uploadedDatasets]);

  /* =====================================================
     ANOMALIES
  ===================================================== */

  const anomalyResult =
    results.anomaly_detection || {};

  const anomalyCount =
    anomalyResult.total_anomalies ??
    anomalyResult.anomalies_count ??
    0;

  /* =====================================================
     AUTOMATIC DATASET SCHEMA & DATA TYPE DETECTION
  ===================================================== */

  const datasetSchema = useMemo(() => {
    return analyzeDatasetSchema(chartData, profile);
  }, [chartData, profile]);

  /* =====================================================
     AGENT SELECTED CHART & DYNAMIC SELECTION RESOLUTION
  ===================================================== */

  const selectedChartType = (
    chartTypeOverride ||
    visualization.chart_type ||
    visualization.type ||
    "scatter"
  ).toLowerCase();

  const aiDefaultXColumn =
    visualization.x ||
    visualization.x_column ||
    (selectedChartType === "bar" && datasetSchema.categoricalColumns.length > 0 ? datasetSchema.categoricalColumns[0] : "") ||
    datasetSchema.categoricalColumns[0] ||
    datasetSchema.numericColumns[0] ||
    datasetSchema.allColumns[0] ||
    "";

  const aiDefaultYColumn =
    visualization.y ||
    visualization.y_column ||
    datasetSchema.numericColumns[1] ||
    datasetSchema.numericColumns[0] ||
    "";

  // Dynamic Axis Resolution & Compatibility Validation
  const chartResolution = useMemo(() => {
    return resolveValidChartSelections({
      chartType: selectedChartType,
      currentX: selectedXColumn,
      currentY: selectedYColumn,
      currentCategory: pieDimension || selectedXColumn,
      currentValue: selectedYColumn,
      schema: datasetSchema,
      aiDefaults: {
        x: aiDefaultXColumn,
        y: aiDefaultYColumn,
      },
    });
  }, [
    selectedChartType,
    selectedXColumn,
    selectedYColumn,
    pieDimension,
    datasetSchema,
    aiDefaultXColumn,
    aiDefaultYColumn,
  ]);

  const {
    isCompatible: isChartCompatible,
    compatibilityError: chartCompatibilityError,
    resolvedX: xColumn,
    resolvedY: yColumn,
    resolvedCategory: categoryColumn,
    resolvedValue: valueColumn,
    restrictions: chartRestrictions,
  } = chartResolution;

  // Dynamic Axis Labels
  const dynamicAxisLabels = useMemo(() => {
    return getDescriptiveAxisLabels({
      chartType: selectedChartType,
      xColumn,
      yColumn,
      categoryColumn,
      valueColumn,
      aggregation: selectedAggregation,
    });
  }, [selectedChartType, xColumn, yColumn, categoryColumn, valueColumn, selectedAggregation]);

  /* =====================================================
     GLOBAL ANALYTICS FILTERS COMPUTATION
  ===================================================== */

  // 1. Detected Date Columns
  const detectedDateColumns = useMemo(() => {
    if (!chartData || !chartData.length) return [];
    const sample = chartData[0] || {};
    const cols = Object.keys(sample);
    return cols.filter((col) => {
      const lower = col.toLowerCase();
      if (
        lower.includes("date") ||
        lower.includes("time") ||
        lower.includes("day") ||
        lower.includes("year") ||
        lower.includes("month") ||
        lower.includes("timestamp") ||
        lower.includes("created") ||
        lower.includes("updated")
      ) {
        return true;
      }
      const val = String(sample[col] || "");
      if (val.length >= 8 && !isNaN(Date.parse(val)) && (val.includes("-") || val.includes("/"))) {
        return true;
      }
      return false;
    });
  }, [chartData]);

  useEffect(() => {
    if (detectedDateColumns.length > 0 && !filterDateRange.column) {
      setFilterDateRange((prev) => ({ ...prev, column: detectedDateColumns[0] }));
    }
  }, [detectedDateColumns]);

  // Reset filters and column overrides when switching active dataset or view mode
  useEffect(() => {
    setFilterSearch("");
    setFilterDateRange({ start: "", end: "", column: detectedDateColumns[0] || "" });
    setFilterNumeric({});
    setFilterCategorical({});
    setSelectedXColumn("");
    setSelectedYColumn("");
    setSelectedAggregation("average");
  }, [activeDatasetIndex, viewMode]);

  // 2. Precomputed Unique Categorical Values & Frequency Counts
  const uniqueCategoricalValues = useMemo(() => {
    if (!chartData || !chartData.length || !categoricalColumns.length) return {};
    const map = {};
    categoricalColumns.forEach((col) => {
      const freq = {};
      chartData.forEach((row) => {
        const v = String(row[col] ?? "Unknown").trim();
        freq[v] = (freq[v] || 0) + 1;
      });
      map[col] = Object.entries(freq)
        .map(([value, count]) => ({ value, count }))
        .sort((a, b) => b.count - a.count);
    });
    return map;
  }, [chartData, categoricalColumns]);

  // 3. Precomputed Numeric Min/Max Domains
  const numericDomains = useMemo(() => {
    if (!chartData || !chartData.length || !numericColumns.length) return {};
    const map = {};
    numericColumns.forEach((col) => {
      let min = Infinity;
      let max = -Infinity;
      chartData.forEach((row) => {
        const n = Number(row[col]);
        if (Number.isFinite(n)) {
          if (n < min) min = n;
          if (n > max) max = n;
        }
      });
      if (min !== Infinity && max !== -Infinity) {
        map[col] = { min, max };
      }
    });
    return map;
  }, [chartData, numericColumns]);

  // 4. Real-Time Filtered Chart Data (Single Dataset)
  const filteredChartData = useMemo(() => {
    if (!chartData || !chartData.length) return [];

    return chartData.filter((row) => {
      // A. Text Search
      if (filterSearch.trim()) {
        const query = filterSearch.toLowerCase().trim();
        const matches = Object.values(row).some((val) => {
          if (val === null || val === undefined) return false;
          return String(val).toLowerCase().includes(query);
        });
        if (!matches) return false;
      }

      // B. Date Range Filter
      if (filterDateRange.column && (filterDateRange.start || filterDateRange.end)) {
        const rawDate = row[filterDateRange.column];
        if (rawDate) {
          const rowTs = new Date(rawDate).getTime();
          if (!isNaN(rowTs)) {
            if (filterDateRange.start) {
              const startTs = new Date(filterDateRange.start).getTime();
              if (rowTs < startTs) return false;
            }
            if (filterDateRange.end) {
              const endTs = new Date(filterDateRange.end).getTime() + (24 * 60 * 60 * 1000 - 1);
              if (rowTs > endTs) return false;
            }
          }
        }
      }

      // C. Numeric Range Filters
      for (const [col, range] of Object.entries(filterNumeric)) {
        if (!range) continue;
        const val = Number(row[col]);
        if (range.min !== "" && range.min !== undefined && !isNaN(Number(range.min))) {
          if (isNaN(val) || val < Number(range.min)) return false;
        }
        if (range.max !== "" && range.max !== undefined && !isNaN(Number(range.max))) {
          if (isNaN(val) || val > Number(range.max)) return false;
        }
      }

      // D. Categorical Multi-Select Filters
      for (const [col, selectedVals] of Object.entries(filterCategorical)) {
        if (!selectedVals || !selectedVals.length) continue;
        const val = String(row[col] ?? "Unknown").trim();
        if (!selectedVals.includes(val)) return false;
      }

      return true;
    });
  }, [chartData, filterSearch, filterDateRange, filterNumeric, filterCategorical]);

  // 5. Filtered Combined Chart Data (Multi-Dataset View)
  const filteredCombinedChartData = useMemo(() => {
    if (!combinedStats?.chartData || !combinedStats.chartData.length) return [];
    if (viewMode !== "combined") return combinedStats.chartData;

    return combinedStats.chartData.filter((ds) => {
      // Text search
      if (filterSearch.trim()) {
        const q = filterSearch.toLowerCase().trim();
        const match =
          (ds.name || "").toLowerCase().includes(q) ||
          (ds.fullName || "").toLowerCase().includes(q) ||
          (ds.format || "").toLowerCase().includes(q);
        if (!match) return false;
      }
      // Numeric filters
      for (const [col, range] of Object.entries(filterNumeric)) {
        if (!range) continue;
        const val = Number(ds[col]);
        if (range.min !== "" && range.min !== undefined && !isNaN(Number(range.min))) {
          if (isNaN(val) || val < Number(range.min)) return false;
        }
        if (range.max !== "" && range.max !== undefined && !isNaN(Number(range.max))) {
          if (isNaN(val) || val > Number(range.max)) return false;
        }
      }
      // Categorical (format)
      if (filterCategorical["format"] && filterCategorical["format"].length > 0) {
        if (!filterCategorical["format"].includes(ds.format)) return false;
      }
      return true;
    });
  }, [combinedStats.chartData, viewMode, filterSearch, filterNumeric, filterCategorical]);

  // Filter Handlers
  const handleNumericFilterChange = (col, min, max) => {
    setFilterNumeric((prev) => {
      if ((min === "" || min === undefined) && (max === "" || max === undefined)) {
        const copy = { ...prev };
        delete copy[col];
        return copy;
      }
      return { ...prev, [col]: { min, max } };
    });
  };

  const handleRemoveNumericFilter = (col) => {
    setFilterNumeric((prev) => {
      const copy = { ...prev };
      delete copy[col];
      return copy;
    });
  };

  const handleCategoricalFilterChange = (col, vals) => {
    setFilterCategorical((prev) => {
      if (!vals || vals.length === 0) {
        const copy = { ...prev };
        delete copy[col];
        return copy;
      }
      return { ...prev, [col]: vals };
    });
  };

  const handleRemoveCategoricalFilter = (col) => {
    setFilterCategorical((prev) => {
      const copy = { ...prev };
      delete copy[col];
      return copy;
    });
  };

  const handleResetFilters = () => {
    setFilterSearch("");
    setFilterDateRange({ start: "", end: "", column: detectedDateColumns[0] || "" });
    setFilterNumeric({});
    setFilterCategorical({});
  };

  const handleSaveFilterPreset = (name) => {
    const newPreset = {
      id: `preset-${Date.now()}`,
      name,
      createdAt: new Date().toISOString(),
      filters: {
        search: filterSearch,
        dateRange: { ...filterDateRange },
        numeric: { ...filterNumeric },
        categorical: { ...filterCategorical },
      },
    };
    const updated = [newPreset, ...savedFilterPresets.filter((p) => p.name !== name)];
    setSavedFilterPresets(updated);
    try {
      localStorage.setItem("datalyze_saved_filters", JSON.stringify(updated));
    } catch (e) {
      console.error("Failed to save filter preset", e);
    }
  };

  const handleApplyFilterPreset = (preset) => {
    if (!preset?.filters) return;
    setFilterSearch(preset.filters.search || "");
    setFilterDateRange(preset.filters.dateRange || { start: "", end: "", column: "" });
    setFilterNumeric(preset.filters.numeric || {});
    setFilterCategorical(preset.filters.categorical || {});
  };

  const handleDeleteFilterPreset = (id) => {
    const updated = savedFilterPresets.filter((p) => p.id !== id);
    setSavedFilterPresets(updated);
    try {
      localStorage.setItem("datalyze_saved_filters", JSON.stringify(updated));
    } catch (e) {
      console.error("Failed to delete filter preset", e);
    }
  };

  /* =====================================================
     SINGLE DATASET CHART DATA HELPERS
  ===================================================== */

  const getChartData = () => {
    if (!filteredChartData.length) {
      return [];
    }

    return filteredChartData.map((row, idx) => ({
      ...row,
      name: String(row[xColumn] || `Row ${idx + 1}`),
      xValue: Number(row[xColumn]),
      yValue: Number(row[yColumn]),
    }));
  };

  const getBarData = () => {
    if (!filteredChartData.length) return [];
    const catCol = (categoricalColumns.includes(xColumn) || (filteredChartData[0] && Object.keys(filteredChartData[0]).includes(xColumn)))
      ? xColumn
      : (categoricalColumns[0] || xColumn);
    const numCol = (numericColumns.includes(yColumn) || (filteredChartData[0] && Object.keys(filteredChartData[0]).includes(yColumn)))
      ? yColumn
      : (numericColumns[0] || yColumn);

    if (catCol && numCol) {
      const grp = {};
      filteredChartData.forEach((row) => {
        const cat = String(row[catCol] ?? "Unknown");
        const val = Number(row[numCol]);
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
          if (selectedAggregation === "sum") aggVal = Number(stat.sum.toFixed(2));
          else if (selectedAggregation === "count") aggVal = stat.count;
          else if (selectedAggregation === "min") aggVal = Number(stat.min.toFixed(2));
          else if (selectedAggregation === "max") aggVal = Number(stat.max.toFixed(2));
          else aggVal = Number((stat.sum / stat.count).toFixed(2)); // default average

          return {
            name,
            value: aggVal,
            count: stat.count,
            [xColumn]: name,
            [yColumn]: aggVal,
          };
        })
        .slice(0, 16);
      if (entries.length > 0) return entries;
    }
    return filteredChartData.slice(0, 25).map((row, idx) => ({
      ...row,
      name: String(row[xColumn] || `Row ${idx + 1}`),
      xValue: Number(row[xColumn]),
      yValue: Number(row[yColumn]),
    }));
  };

  const getHistogramData = () => {
    if (!filteredChartData.length) {
      return [];
    }

    const targetCol = numericColumns.includes(xColumn)
      ? xColumn
      : numericColumns[0] || yColumn;

    const values = filteredChartData
      .map((row) => Number(row[targetCol]))
      .filter((value) => Number.isFinite(value));

    if (!values.length) {
      return [];
    }

    const min = Math.min(...values);
    const max = Math.max(...values);

    if (min === max) {
      return [
        {
          range: String(min),
          count: values.length,
        },
      ];
    }

    const numberOfBins = Math.min(
      8,
      Math.max(4, Math.ceil(Math.sqrt(values.length)))
    );

    const binWidth = (max - min) / numberOfBins;

    const bins = Array.from(
      { length: numberOfBins },
      (_, index) => {
        const start = min + index * binWidth;
        const end =
          index === numberOfBins - 1
            ? max
            : start + binWidth;

        return {
          start,
          end,
          range: `${start.toFixed(1)} - ${end.toFixed(1)}`,
          count: 0,
        };
      }
    );

    values.forEach((value) => {
      let index = Math.floor((value - min) / binWidth);
      if (index >= numberOfBins) {
        index = numberOfBins - 1;
      }
      bins[index].count++;
    });

    return bins;
  };

  const getPieData = () => {
    if (!filteredChartData.length) {
      return { data: [], total: 0, dimension: "" };
    }

    const activeDim =
      pieDimension && (categoricalColumns.includes(pieDimension) || Object.keys(filteredChartData[0] || {}).includes(pieDimension))
        ? pieDimension
        : (categoricalColumns[0] || "");

    const valCol = numericColumns[0] || yColumn;

    // Mode 1: Categorical dimension present
    if (activeDim) {
      const counts = {};
      filteredChartData.forEach((row) => {
        const category = row[activeDim];
        if (category === undefined || category === null) return;
        const key = String(category).trim() || "Unknown";
        const numericValue = Number(row[valCol]);

        if (pieMetric === "sum" && Number.isFinite(numericValue)) {
          counts[key] = (counts[key] || 0) + numericValue;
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
      return { data: finalSlices, total, dimension: activeDim };
    }

    // Mode 2: No categorical columns — intelligent numeric quantile/equal-width binning
    const numCol = numericColumns[0] || xColumn;
    const values = filteredChartData.map((r) => Number(r[numCol])).filter(Number.isFinite);
    if (!values.length) {
      return { data: [], total: 0, dimension: numCol };
    }

    const min = Math.min(...values);
    const max = Math.max(...values);
    if (min === max) {
      return {
        data: [{ name: `${numCol} = ${min}`, value: values.length }],
        total: values.length,
        dimension: numCol,
      };
    }

    const binCount = Math.min(5, Math.max(3, Math.ceil(Math.sqrt(values.length))));
    const step = (max - min) / binCount;
    const bins = Array.from({ length: binCount }, (_, i) => {
      const bStart = min + i * step;
      const bEnd = i === binCount - 1 ? max : bStart + step;
      return {
        name: `${bStart.toFixed(1)} - ${bEnd.toFixed(1)}`,
        value: 0,
      };
    });

    values.forEach((v) => {
      let idx = Math.floor((v - min) / step);
      if (idx >= binCount) idx = binCount - 1;
      bins[idx].value++;
    });

    const total = bins.reduce((acc, d) => acc + d.value, 0);
    return { data: bins, total, dimension: `${numCol} (binned)` };
  };

  const chartColors = [
    "#4f46e5",
    "#06b6d4",
    "#10b981",
    "#f59e0b",
    "#ef4444",
    "#8b5cf6",
    "#ec4899",
    "#14b8a6",
  ];

  /* =====================================================
     VISUALIZATION UTILITIES: ZOOM, PAN, TOOLBAR
  ===================================================== */

  const sliceForZoom = (items) => {
    if (!items || !items.length) return [];
    if (chartZoom <= 1) return items;
    const windowSize = Math.max(4, Math.floor(items.length / chartZoom));
    const maxOffset = Math.max(0, items.length - windowSize);
    const effectivePan = Math.min(Math.max(0, chartPanOffset), maxOffset);
    return items.slice(effectivePan, effectivePan + windowSize);
  };

  const getActiveChartItemsCount = () => {
    if (viewMode === "combined") {
      return (filteredCombinedChartData || []).length;
    }
    if (selectedChartType === "bar") {
      return (getBarData() || []).length;
    }
    if (selectedChartType === "pie") {
      return (getPieData()?.data || []).length;
    }
    if (selectedChartType === "histogram") {
      return (getHistogramData() || []).length;
    }
    return (getChartData() || []).length;
  };

  const renderToolbar = (inFullscreen = false) => {
    const totalItemsCount = getActiveChartItemsCount();
    const windowSize = chartZoom > 1 ? Math.max(4, Math.floor(totalItemsCount / chartZoom)) : totalItemsCount;
    const maxPanOffset = Math.max(0, totalItemsCount - windowSize);
    const effectivePan = Math.min(Math.max(0, chartPanOffset), maxPanOffset);
    const canPan = chartZoom > 1 && maxPanOffset > 0;
    const panStatusText = chartZoom > 1
      ? `${effectivePan + 1}–${Math.min(totalItemsCount, effectivePan + windowSize)} of ${totalItemsCount}`
      : "100%";
    const panStep = Math.max(1, Math.floor(windowSize / 4));

    const activeChartLabel = viewMode === "combined"
      ? (chartTypeOverride ? `${chartTypeOverride.toUpperCase()} VIEW` : "AI MULTI-DATASET")
      : (selectedChartType ? `${selectedChartType.toUpperCase()} CHART` : "CHART");

    const getExportData = () => {
      if (viewMode === "combined") {
        return filteredCombinedChartData || [];
      }
      if (selectedChartType === "bar") return getBarData();
      if (selectedChartType === "pie") return getPieData().data;
      if (selectedChartType === "histogram") return getHistogramData();
      return getChartData();
    };

    const currentDs = uploadedDatasets[activeDatasetIndex];
    const baseFileName = `datalyze-${viewMode === "combined" ? "combined-analysis" : (currentDs?.fileName ? currentDs.fileName.replace(/\.[^/.]+$/, "") : "dataset")}-${selectedChartType || "chart"}`;

    return (
      <ChartActionToolbar
        zoom={chartZoom}
        onZoomIn={() => setChartZoom((z) => Math.min(3, +(z + 0.5).toFixed(1)))}
        onZoomOut={() =>
          setChartZoom((z) => {
            const next = Math.max(1, +(z - 0.5).toFixed(1));
            if (next === 1) setChartPanOffset(0);
            return next;
          })
        }
        onResetZoom={() => {
          setChartZoom(1);
          setChartPanOffset(0);
        }}
        canPan={canPan}
        onPanLeft={() => setChartPanOffset((p) => Math.max(0, p - panStep))}
        onPanRight={() => setChartPanOffset((p) => Math.min(maxPanOffset, p + panStep))}
        panStatusText={panStatusText}
        onExportPng={() => {
          const el = inFullscreen ? fullscreenContainerRef.current : chartContainerRef.current;
          exportChartAsImage(el, "png", baseFileName);
        }}
        onExportSvg={() => {
          const el = inFullscreen ? fullscreenContainerRef.current : chartContainerRef.current;
          exportChartAsImage(el, "svg", baseFileName);
        }}
        onExportPdf={() => {
          const el = inFullscreen ? fullscreenContainerRef.current : chartContainerRef.current;
          exportChartAsImage(el, "pdf", baseFileName);
        }}
        onExportCsv={() => exportChartDataAsCsv(getExportData(), `${baseFileName}.csv`)}
        onExportJson={() => exportChartDataAsJson(getExportData(), `${baseFileName}.json`)}
        isFullscreen={isFullscreen}
        onToggleFullscreen={() => setIsFullscreen((prev) => !prev)}
        activeChartLabel={activeChartLabel}
      />
    );
  };

  /* =====================================================
     RENDER CHART (SEPARATELY / SINGLE DATASET)
  ===================================================== */

  const renderChart = (inFullscreen = false) => {
    return (
      <UniversalChartVisualizer
        chartType={selectedChartType}
        data={filteredChartData}
        schema={datasetSchema}
        xColumn={xColumn}
        yColumn={yColumn}
        categoryColumn={categoryColumn}
        valueColumn={valueColumn}
        aggregation={selectedAggregation}
        pieMetric={pieMetric}
        isCompatible={isChartCompatible}
        compatibilityError={chartCompatibilityError}
        inFullscreen={inFullscreen}
        zoom={chartZoom}
        panOffset={chartPanOffset}
        hiddenSeries={hiddenSeries}
        onToggleSeries={(id) => {
          setHiddenSeries((prev) =>
            prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
          );
        }}
        onShowAllSeries={() => setHiddenSeries([])}
        onColumnChange={(newCol) => setSelectedXColumn(newCol)}
        onPieMetricChange={(metric) => setPieMetric(metric)}
        onPieDimensionChange={(col) => {
          setPieDimension(col);
          setSelectedXColumn(col);
        }}
        datasetName={uploadedDatasets[activeDatasetIndex]?.fileName || "Active Dataset"}
        tooltipComponent={ProfessionalChartTooltip}
        legendComponent={InteractiveChartLegend}
        renderCustomHistogram={({ data, xColumn, numericColumns, onColumnChange, datasetName }) => (
          <HistogramStudio
            data={data}
            numericColumns={numericColumns}
            activeColumn={xColumn}
            onColumnChange={onColumnChange}
            datasetName={datasetName}
            isCombined={false}
          />
        )}
      />
    );
  };

  /* =====================================================
     RENDER COMBINED MULTI-DATASET CHART
  ===================================================== */

  const renderCombinedChart = (inFullscreen = false) => {
    return (
      <CombinedComparativeDashboard
        uploadedDatasets={uploadedDatasets}
        combinedStats={combinedStats}
        chartZoom={chartZoom}
        chartPanOffset={chartPanOffset}
        inFullscreen={inFullscreen}
        sliceForZoom={sliceForZoom}
        chartColors={chartColors}
      />
    );
  };

  /* =====================================================
     SHOW LANDING PAGE OR LOGIN / REGISTER
  ===================================================== */

  if (!user) {
    return (
      <>
        <LandingPage
          user={null}
          onOpenLogin={() => {
            setAuthModalMode("login");
            setAuthModalOpen(true);
          }}
          onOpenRegister={() => {
            setAuthModalMode("register");
            setAuthModalOpen(true);
          }}
          onLaunchDemo={handleLaunchDemoFromLanding}
          onGoToStudio={() => {
            setAuthModalMode("login");
            setAuthModalOpen(true);
          }}
        />
        {authModalOpen && (
          <Auth
            onLogin={(u) => {
              handleLogin(u);
              setAuthModalOpen(false);
              setCurrentView("studio");
            }}
            initialMode={authModalMode}
            isModal={true}
            onClose={() => setAuthModalOpen(false)}
          />
        )}
      </>
    );
  }

  if (user && currentView === "landing") {
    return (
      <LandingPage
        user={user}
        onOpenLogin={() => setCurrentView("studio")}
        onOpenRegister={() => setCurrentView("studio")}
        onLaunchDemo={() => setCurrentView("studio")}
        onGoToStudio={() => setCurrentView("studio")}
      />
    );
  }

  /* =====================================================
     DASHBOARD
  ===================================================== */

  return (
    <div className="app">

      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        * {
          box-sizing: border-box;
        }

        body {
          margin: 0;
          font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
          background: #f8fafc;
          color: #0f172a;
          -webkit-font-smoothing: antialiased;
        }

        .app {
          min-height: 100vh;
        }

        /* NAVBAR */

        .navbar {
          min-height: 72px;
          background: #0f172a;
          color: white;
          border-bottom: 1px solid rgba(255, 255, 255, 0.08);

          display: flex;
          align-items: center;
          justify-content: center;
          width: 100%;
          position: sticky;
          top: 0;
          z-index: 50;
        }

        .navbar-inner {
          width: 100%;
          max-width: 1600px;
          min-height: 72px;
          padding: 0 28px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 20px;
          box-sizing: border-box;
        }

        .brand {
          display: flex;
          align-items: center;
          gap: 12px;

          font-size: 24px;
          font-weight: 700;
        }

        .brand-icon {
          width: 38px;
          height: 38px;

          border-radius: 10px;

          background: #4f46e5;

          display: flex;
          align-items: center;
          justify-content: center;
        }

        .navbar-right {
          display: flex;
          align-items: center;
          gap: 18px;
        }

        .subtitle {
          color: #cbd5e1;
          font-size: 14px;
        }

        .logout-btn {
          border: 1px solid #475569;

          background: transparent;

          color: white;

          padding: 8px 14px;

          border-radius: 7px;

          cursor: pointer;

          font-weight: 600;

          display: flex;
          align-items: center;
          gap: 7px;
        }

        .logout-btn:hover {
          background: #1f2937;
        }

        /* CONTAINER */

        .container {
          max-width: 1600px;
          width: 100%;
          margin: 0 auto;
          padding: 24px 28px;
          box-sizing: border-box;
        }

        /* WELCOME */

        .welcome-card {
          background:
            linear-gradient(
              135deg,
              #4f46e5,
              #6366f1
            );

          color: white;

          border-radius: 16px;

          padding: 24px 28px;

          margin-bottom: 24px;

          box-shadow:
            0 4px 18px
            rgba(0,0,0,0.08);
          box-sizing: border-box;
          width: 100%;
        }

        .welcome-title {
          font-size: 24px;
          font-weight: 700;
          margin-bottom: 7px;
        }

        .welcome-description {
          color: #e0e7ff;
          font-size: 14px;
        }

        /* SERVICES */

        .services-grid {
          display: grid;
          grid-template-columns:
            repeat(4, 1fr);
          gap: 16px;
          margin-bottom: 24px;
          width: 100%;
          box-sizing: border-box;
        }

        .service-card {
          background: white;

          border-radius: 14px;

          padding: 18px;

          box-shadow:
            0 4px 18px
            rgba(0,0,0,0.05);

          display: flex;

          align-items: center;

          gap: 12px;

          cursor: pointer;

          transition:
            transform 0.2s,
            box-shadow 0.2s;
        }

        .service-card:hover {
          transform:
            translateY(-2px);

          box-shadow:
            0 7px 20px
            rgba(0,0,0,0.08);
        }

        .active-service {
          border: 2px solid #4f46e5;
          background: #f8faff;
        }

        .service-icon {
          width: 42px;
          height: 42px;

          border-radius: 10px;

          background: #eef2ff;

          color: #4f46e5;

          display: flex;
          align-items: center;
          justify-content: center;
        }

        .service-title {
          font-weight: 700;
          font-size: 14px;
        }

        .service-description {
          color: #64748b;
          font-size: 11px;
          margin-top: 3px;
        }

        /* UPLOAD */

        .upload-card {
          background: white;

          border-radius: 16px;

          padding: 24px 28px;

          box-shadow:
            0 4px 18px
            rgba(0,0,0,0.06);

          border: 1px solid #e2e8f0;

          margin-bottom: 24px;
          width: 100%;
          box-sizing: border-box;
        }

        .upload-title {
          font-size: 22px;
          font-weight: 700;
          margin-bottom: 8px;
        }

        .upload-description {
          color: #64748b;
          margin-bottom: 20px;
        }

        .upload-row {
          display: flex;
          gap: 15px;
          align-items: center;
          flex-wrap: wrap;
        }

        input[type="file"] {
          padding: 10px;

          border:
            1px solid #cbd5e1;

          border-radius: 8px;

          background: #f8fafc;
        }

        .analyze-btn {
          border: none;

          background: #4f46e5;

          color: white;

          padding: 12px 22px;

          border-radius: 8px;

          cursor: pointer;

          font-weight: 600;

          display: flex;

          align-items: center;

          gap: 8px;
        }

        .analyze-btn:hover {
          background: #4338ca;
        }

        .analyze-btn:disabled {
          background: #94a3b8;
          cursor: not-allowed;
        }

        .error {
          margin-top: 15px;
          color: #dc2626;
          font-weight: 600;
        }

        .success-message {
          margin-top: 15px;

          color: #15803d;

          display: flex;

          gap: 8px;

          align-items: center;

          font-weight: 600;
        }

        /* MULTI-FILE UPLOAD & DROPZONE */
        .upload-dropzone {
          border: 2px dashed #cbd5e1;
          border-radius: 14px;
          padding: 28px 20px;
          background: #f8fafc;
          text-align: center;
          cursor: pointer;
          transition: all 0.2s ease;
          margin-bottom: 18px;
        }

        .upload-dropzone:hover,
        .upload-dropzone.drag-active {
          border-color: #4f46e5;
          background: #f5f3ff;
        }

        .dropzone-inner {
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 8px;
        }

        .dropzone-icon-wrap {
          width: 48px;
          height: 48px;
          border-radius: 50%;
          background: #eef2ff;
          color: #4f46e5;
          display: flex;
          align-items: center;
          justify-content: center;
        }

        .dropzone-title {
          font-size: 15px;
          font-weight: 600;
          color: #1e293b;
        }

        .dropzone-subtitle {
          font-size: 12px;
          color: #64748b;
          max-width: 480px;
        }

        .dropzone-badge {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 3px 10px;
          background: #e0e7ff;
          color: #4338ca;
          border-radius: 20px;
          font-size: 11px;
          font-weight: 600;
        }

        .selected-files-box {
          background: #f8fafc;
          border: 1px solid #e2e8f0;
          border-radius: 12px;
          padding: 16px;
          margin-bottom: 18px;
        }

        .selected-files-header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 12px;
          font-size: 13px;
          font-weight: 600;
          color: #334155;
        }

        .clear-all-btn {
          background: none;
          border: none;
          color: #ef4444;
          font-size: 12px;
          font-weight: 600;
          cursor: pointer;
          display: inline-flex;
          align-items: center;
          gap: 4px;
        }

        .clear-all-btn:hover {
          text-decoration: underline;
        }

        .file-chips-grid {
          display: flex;
          flex-wrap: wrap;
          gap: 10px;
        }

        .file-chip {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          background: white;
          border: 1px solid #cbd5e1;
          border-radius: 8px;
          padding: 8px 12px;
          font-size: 13px;
          color: #1e293b;
          box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        }

        .file-chip-name {
          max-width: 170px;
          overflow: hidden;
          text-overflow: ellipsis;
          white-space: nowrap;
          font-weight: 500;
        }

        .file-chip-size {
          color: #64748b;
          font-size: 11px;
        }

        .file-chip-remove {
          background: none;
          border: none;
          cursor: pointer;
          color: #94a3b8;
          display: flex;
          align-items: center;
          padding: 2px;
          border-radius: 4px;
        }

        .file-chip-remove:hover {
          color: #dc2626;
          background: #fee2e2;
        }

        .add-more-chip {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          background: transparent;
          border: 1.5px dashed #94a3b8;
          border-radius: 8px;
          padding: 8px 14px;
          font-size: 13px;
          color: #4f46e5;
          cursor: pointer;
          font-weight: 500;
          transition: all 0.15s;
        }

        .add-more-chip:hover {
          border-color: #4f46e5;
          background: #eef2ff;
        }

        /* DATASET SWITCHER & DATASET CARDS */
        .dataset-switcher-bar {
          background: white;
          border-radius: 16px;
          padding: 20px 24px;
          margin-bottom: 24px;
          box-shadow: 0 4px 20px rgba(0,0,0,0.05);
          border: 1px solid #e2e8f0;
        }

        .dataset-switcher-top {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 14px;
          flex-wrap: wrap;
          gap: 12px;
        }

        .dataset-switcher-title {
          display: flex;
          align-items: center;
          gap: 8px;
          font-weight: 700;
          font-size: 16px;
          color: #1e293b;
        }

        .dataset-active-tag {
          font-size: 12.5px;
          color: #475569;
          font-weight: normal;
          margin-left: 6px;
        }

        .view-layout-toggle {
          display: inline-flex;
          align-items: center;
          background: #f1f5f9;
          border: 1px solid #e2e8f0;
          border-radius: 8px;
          padding: 2px;
          gap: 2px;
        }

        .layout-toggle-btn {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          padding: 5px 9px;
          border-radius: 6px;
          border: none;
          background: transparent;
          font-size: 11.5px;
          font-weight: 600;
          color: #64748b;
          cursor: pointer;
          transition: all 0.15s;
        }

        .layout-toggle-btn.active {
          background: #ffffff;
          color: #4f46e5;
          box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
        }

        .compare-toggle-btn {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 6px 12px;
          background: #f1f5f9;
          border: 1px solid #cbd5e1;
          border-radius: 6px;
          font-size: 12px;
          font-weight: 600;
          color: #334155;
          cursor: pointer;
          transition: all 0.15s;
        }

        .compare-toggle-btn:hover {
          background: #e2e8f0;
          color: #0f172a;
        }

        /* DATASET CARDS RESPONSIVE GRID */
        .dataset-cards-grid {
          display: grid;
          grid-template-columns: repeat(auto-fill, minmax(310px, 1fr));
          gap: 18px;
          margin-top: 14px;
          margin-bottom: 12px;
        }

        /* DATASET CARD COMPONENT WITH HOVER ANIMATION */
        .dataset-card {
          position: relative;
          background: #ffffff;
          border: 1.5px solid #e2e8f0;
          border-radius: 16px;
          padding: 18px 20px;
          display: flex;
          flex-direction: column;
          justify-content: space-between;
          cursor: pointer;
          transition: all 0.28s cubic-bezier(0.16, 1, 0.3, 1);
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
          overflow: visible;
        }

        .dataset-card::before {
          content: "";
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          height: 3.5px;
          border-top-left-radius: 16px;
          border-top-right-radius: 16px;
          background: var(--card-accent, #4f46e5);
          opacity: 0;
          transition: opacity 0.25s ease;
        }

        .dataset-card:hover {
          transform: translateY(-5px);
          border-color: var(--card-accent-border, #818cf8);
          box-shadow: 0 16px 36px -4px rgba(79, 70, 229, 0.15), 0 4px 12px -2px rgba(15, 23, 42, 0.06);
        }

        .dataset-card:hover::before {
          opacity: 1;
        }

        .dataset-card.active {
          border-color: #4f46e5;
          background: linear-gradient(180deg, #f8faff 0%, #ffffff 100%);
          box-shadow: 0 12px 30px -4px rgba(79, 70, 229, 0.22), 0 0 0 1.5px #4f46e5;
        }

        .dataset-card.active::before {
          opacity: 1;
          height: 4.5px;
        }

        /* Compact Mode for Side Panel */
        .dataset-card.compact {
          padding: 12px 14px;
          border-radius: 12px;
          margin-bottom: 8px;
          background: #f8fafc;
        }

        .dataset-card.compact:hover {
          transform: translateY(-2px);
          background: #ffffff;
        }

        .dataset-card.compact.active {
          background: #f0f4ff;
          border-color: #6366f1;
        }

        /* Card Header */
        .dataset-card-header {
          display: flex;
          justify-content: space-between;
          align-items: flex-start;
          gap: 10px;
          margin-bottom: 12px;
        }

        .dataset-card-source-info {
          display: flex;
          align-items: center;
          gap: 12px;
          overflow: hidden;
        }

        .dataset-source-avatar {
          width: 44px;
          height: 44px;
          border-radius: 12px;
          display: flex;
          align-items: center;
          justify-content: center;
          font-size: 22px;
          flex-shrink: 0;
          border: 1px solid #e2e8f0;
          box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
          transition: transform 0.25s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .dataset-card:hover .dataset-source-avatar {
          transform: scale(1.08) rotate(-4deg);
        }

        .dataset-source-avatar.compact {
          width: 32px;
          height: 32px;
          font-size: 16px;
          border-radius: 8px;
        }

        .dataset-card-headings {
          overflow: hidden;
        }

        .dataset-card-title {
          margin: 0;
          font-size: 14.5px;
          font-weight: 700;
          color: #0f172a;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
          line-height: 1.3;
        }

        .dataset-card-title.compact {
          font-size: 13px;
          font-weight: 600;
        }

        .dataset-card-type-tag {
          font-size: 11px;
          font-weight: 600;
          margin-top: 2px;
          letter-spacing: 0.3px;
        }

        /* Color Badges Strip */
        .dataset-card-badges {
          display: flex;
          flex-wrap: wrap;
          gap: 6px;
          margin-bottom: 14px;
        }

        .dataset-badge {
          display: inline-flex;
          align-items: center;
          gap: 4px;
          font-size: 11px;
          font-weight: 600;
          padding: 3px 8px;
          border-radius: 6px;
          border: 1px solid transparent;
          line-height: 1.3;
        }

        .dataset-badge.format-badge-pill {
          background: #f1f5f9;
          color: #475569;
          border-color: #e2e8f0;
          text-transform: uppercase;
          font-size: 10.5px;
        }

        .dataset-badge.quality-badge-pill {
          background: #ecfdf5;
          color: #047857;
          border-color: #a7f3d0;
        }

        .dataset-badge.active-pill {
          background: #dcfce7;
          color: #15803d;
          border-color: #86efac;
          font-size: 10px;
          font-weight: 700;
          letter-spacing: 0.4px;
        }

        .pulse-dot {
          width: 6px;
          height: 6px;
          border-radius: 50%;
          background: #16a34a;
          display: inline-block;
          animation: pulseActive 1.8s infinite;
        }

        @keyframes pulseActive {
          0% { transform: scale(1); opacity: 1; }
          50% { transform: scale(1.4); opacity: 0.5; }
          100% { transform: scale(1); opacity: 1; }
        }

        /* 3-Column Metrics Grid (Rows, Cols, Size) */
        .dataset-card-metrics-grid {
          display: grid;
          grid-template-columns: repeat(3, 1fr);
          gap: 8px;
          background: #f8fafc;
          border-radius: 10px;
          padding: 10px 8px;
          margin-bottom: 14px;
          border: 1px solid #f1f5f9;
        }

        .dataset-card-metric-col {
          display: flex;
          flex-direction: column;
          align-items: center;
          text-align: center;
        }

        .dataset-metric-value {
          font-size: 13.5px;
          font-weight: 700;
          color: #0f172a;
          line-height: 1.2;
        }

        .dataset-metric-label {
          font-size: 10px;
          font-weight: 600;
          color: #64748b;
          text-transform: uppercase;
          letter-spacing: 0.4px;
          margin-top: 2px;
        }

        /* Quick Action Dropdown Menu */
        .dataset-card-kebab-wrap {
          position: relative;
        }

        .dataset-menu-btn {
          width: 28px;
          height: 28px;
          border-radius: 8px;
          border: 1px solid #e2e8f0;
          background: #ffffff;
          color: #64748b;
          display: flex;
          align-items: center;
          justify-content: center;
          cursor: pointer;
          transition: all 0.15s;
        }

        .dataset-menu-btn:hover {
          background: #f1f5f9;
          color: #0f172a;
          border-color: #cbd5e1;
        }

        .dataset-menu-dropdown {
          position: absolute;
          top: 32px;
          right: 0;
          z-index: 100;
          background: #ffffff;
          border-radius: 12px;
          box-shadow: 0 12px 28px -4px rgba(15, 23, 42, 0.16), 0 0 0 1px #e2e8f0;
          padding: 6px;
          min-width: 175px;
          display: flex;
          flex-direction: column;
          gap: 3px;
          animation: menuFadeIn 0.16s ease-out;
        }

        .dataset-menu-item {
          display: flex;
          align-items: center;
          gap: 8px;
          width: 100%;
          padding: 8px 10px;
          border-radius: 8px;
          border: none;
          background: transparent;
          font-size: 12.5px;
          font-weight: 500;
          color: #334155;
          text-align: left;
          cursor: pointer;
          transition: background 0.15s, color 0.15s;
        }

        .dataset-menu-item:hover {
          background: #f1f5f9;
          color: #4f46e5;
        }

        .dataset-menu-item.danger:hover {
          background: #fef2f2;
          color: #ef4444;
        }

        /* Card Footer Toolbar */
        .dataset-card-footer {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
          padding-top: 12px;
          border-top: 1px solid #f1f5f9;
        }

        .dataset-primary-action-btn {
          flex: 1;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          gap: 6px;
          padding: 7px 12px;
          border-radius: 8px;
          font-size: 12px;
          font-weight: 600;
          cursor: pointer;
          border: 1px solid transparent;
          transition: all 0.15s;
        }

        .dataset-primary-action-btn.active {
          background: #eef2ff;
          color: #4338ca;
          border-color: #c7d2fe;
        }

        .dataset-primary-action-btn.inactive {
          background: #ffffff;
          color: #475569;
          border-color: #e2e8f0;
        }

        .dataset-primary-action-btn.inactive:hover {
          background: #4f46e5;
          color: #ffffff;
          border-color: #4f46e5;
          box-shadow: 0 4px 10px rgba(79, 70, 229, 0.25);
        }

        .dataset-icon-action-btn {
          width: 30px;
          height: 30px;
          border-radius: 8px;
          border: 1px solid #e2e8f0;
          background: #ffffff;
          color: #64748b;
          display: flex;
          align-items: center;
          justify-content: center;
          cursor: pointer;
          transition: all 0.15s;
        }

        .dataset-icon-action-btn:hover {
          background: #eef2ff;
          color: #4f46e5;
          border-color: #c7d2fe;
          transform: scale(1.05);
        }

        /* Compact Pills Strip */
        .dataset-pills-list {
          display: flex;
          gap: 10px;
          overflow-x: auto;
          padding-bottom: 6px;
          margin-top: 10px;
        }

        .dataset-tab-pill {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 8px 16px;
          background: #f8fafc;
          border: 1.5px solid #e2e8f0;
          border-radius: 8px;
          font-size: 13px;
          font-weight: 500;
          color: #475569;
          cursor: pointer;
          white-space: nowrap;
          transition: all 0.2s;
        }

        .dataset-tab-pill:hover {
          border-color: #cbd5e1;
          background: #f1f5f9;
        }

        .dataset-tab-pill.active {
          background: #4f46e5;
          color: white;
          border-color: #4f46e5;
          box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25);
        }

        .pill-count {
          font-size: 11px;
          opacity: 0.85;
          padding: 2px 6px;
          background: rgba(0,0,0,0.08);
          border-radius: 10px;
        }

        .dataset-tab-pill.active .pill-count {
          background: rgba(255,255,255,0.22);
        }

        .dataset-comparison-table-wrapper {
          margin-top: 16px;
          overflow-x: auto;
          border: 1px solid #e2e8f0;
          border-radius: 8px;
        }

        .dataset-comparison-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 13px;
          text-align: left;
        }

        .dataset-comparison-table th {
          background: #f8fafc;
          padding: 10px 14px;
          font-weight: 600;
          color: #475569;
          border-bottom: 1px solid #e2e8f0;
        }

        .dataset-comparison-table td {
          padding: 10px 14px;
          border-bottom: 1px solid #f1f5f9;
          color: #1e293b;
        }

        .dataset-comparison-table tr.row-active {
          background: #f5f3ff;
        }

        .format-badge {
          display: inline-block;
          font-size: 10px;
          font-weight: 700;
          padding: 2px 6px;
          border-radius: 4px;
          background: #e2e8f0;
          color: #334155;
        }

        .switch-btn {
          padding: 4px 10px;
          font-size: 12px;
          font-weight: 600;
          border-radius: 4px;
          border: 1px solid #cbd5e1;
          background: white;
          cursor: pointer;
        }

        .switch-btn.current {
          background: #4f46e5;
          color: white;
          border-color: #4f46e5;
        }

        /* SECTION */

        .section-title {
          font-size: 24px;
          margin: 30px 0 18px;
        }

        /* KPI */

        .kpi-grid {
          display: grid;

          grid-template-columns:
            repeat(4, 1fr);

          gap: 20px;
          margin-bottom: 24px;
          width: 100%;
          box-sizing: border-box;
        }

        .kpi-card {
          background: white;

          border-radius: 16px;

          padding: 22px 24px;

          box-shadow:
            0 4px 18px
            rgba(0,0,0,0.05);

          border: 1px solid #e2e8f0;

          display: flex;

          justify-content:
            space-between;

          align-items: center;
          box-sizing: border-box;
          transition: transform 0.2s ease, box-shadow 0.2s ease;
        }

        .kpi-card:hover {
          transform: translateY(-2px);
          box-shadow: 0 6px 20px rgba(0,0,0,0.08);
        }

        .kpi-label {
          color: #64748b;
          font-size: 14px;
          margin-bottom: 8px;
        }

        .kpi-value {
          font-size: 28px;
          font-weight: 700;
        }

        .kpi-icon {
          width: 46px;
          height: 46px;

          border-radius: 12px;

          background: #eef2ff;

          color: #4f46e5;

          display: flex;

          align-items: center;
          justify-content: center;
        }

        /* GRID (70% Visualizer / 30% Side Panel) */

        .dashboard-grid {
          display: grid;
          grid-template-columns: minmax(0, 7fr) minmax(0, 3fr);
          gap: 24px;
          margin-top: 0;
          margin-bottom: 24px;
          width: 100%;
          box-sizing: border-box;
          align-items: stretch;
        }

        .chart-card {
          display: flex;
          flex-direction: column;
          height: 100%;
          box-sizing: border-box;
        }

        .profile-side-panel {
          display: flex;
          flex-direction: column;
          height: 100%;
          box-sizing: border-box;
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 16px;
          position: relative;
        }

        .card {
          background: white;
          border-radius: 16px;
          padding: 24px 28px;
          border: 1px solid #e2e8f0;
          box-shadow: 0 4px 18px rgba(0,0,0,0.05);
          box-sizing: border-box;
          width: 100%;
        }

        .card-title {
          font-size: 19px;
          font-weight: 700;
          margin-bottom: 5px;
          color: #0f172a;
          letter-spacing: -0.2px;
        }

        .card-description {
          color: #64748b;
          font-size: 13.5px;
          margin-bottom: 18px;
          line-height: 1.5;
        }

        /* AGENT DECISION */

        .agent-decision {
          background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
          border: 1px solid #e2e8f0;
          border-left: 4px solid #4f46e5;
          border-radius: 12px;
          padding: 16px 18px;
          margin-bottom: 18px;
          box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02);
        }

        .agent-title {
          display: flex;
          align-items: center;
          gap: 8px;
          font-weight: 700;
          color: #4338ca;
          margin-bottom: 10px;
          font-size: 14px;
          letter-spacing: -0.1px;
        }

        .agent-info {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
          font-size: 12.5px;
        }

        .agent-tag {
          background: #eef2ff;
          color: #4338ca;
          padding: 5px 11px;
          border-radius: 15px;
          font-weight: 600;
          border: 1px solid #e0e7ff;
          display: inline-flex;
          align-items: center;
          gap: 5px;
        }

        /* CHART & ADVANCED VISUALIZATIONS */

        .chart-container {
          width: 100%;
          min-height: 510px;
          margin-top: 10px;
          display: flex;
          flex-direction: column;
          justify-content: center;
        }

        .empty-chart {
          min-height: 480px;
          display: flex;
          flex-direction: column;
          justify-content: center;
          align-items: center;
          color: #94a3b8;
        }

        /* =====================================================
           GLOBAL ANALYTICS FILTER BAR STYLING
        ===================================================== */

        .global-filter-bar-container {
          position: relative;
          margin-bottom: 20px;
        }

        .filter-popover-backdrop {
          position: fixed;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          z-index: 85;
          background: transparent;
        }

        .global-filter-bar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 12px;
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 12px;
          padding: 10px 16px;
          box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        }

        .filter-bar-left {
          display: flex;
          align-items: center;
          gap: 10px;
          flex: 1;
          min-width: 260px;
        }

        .filter-bar-badge {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          font-size: 11.5px;
          font-weight: 700;
          color: #4338ca;
          background: #eef2ff;
          border: 1px solid #c7d2fe;
          padding: 5px 10px;
          border-radius: 8px;
          white-space: nowrap;
        }

        .filter-count-pill {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          min-width: 17px;
          height: 17px;
          padding: 0 5px;
          font-size: 10.5px;
          font-weight: 800;
          color: #ffffff;
          background: #4f46e5;
          border-radius: 10px;
        }

        .filter-search-box {
          position: relative;
          display: flex;
          align-items: center;
          flex: 1;
          max-width: 380px;
          min-width: 190px;
        }

        .filter-search-icon {
          position: absolute;
          left: 10px;
          color: #94a3b8;
          pointer-events: none;
        }

        .filter-search-input {
          width: 100%;
          height: 34px;
          padding: 0 30px 0 32px;
          border: 1px solid #e2e8f0;
          border-radius: 8px;
          font-size: 12.5px;
          font-family: inherit;
          color: #0f172a;
          background: #f8fafc;
          transition: all 0.15s ease;
        }

        .filter-search-input:focus {
          outline: none;
          border-color: #6366f1;
          background: #ffffff;
          box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.12);
        }

        .filter-search-clear-btn {
          position: absolute;
          right: 8px;
          display: flex;
          align-items: center;
          justify-content: center;
          width: 18px;
          height: 18px;
          border: none;
          background: #e2e8f0;
          color: #64748b;
          border-radius: 50%;
          cursor: pointer;
          transition: all 0.15s;
        }

        .filter-search-clear-btn:hover {
          background: #cbd5e1;
          color: #0f172a;
        }

        .filter-bar-center {
          display: flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
        }

        .filter-trigger-wrap {
          position: relative;
        }

        .filter-trigger-btn {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          height: 34px;
          padding: 0 12px;
          border: 1px solid #e2e8f0;
          border-radius: 8px;
          background: #f8fafc;
          color: #334155;
          font-size: 12px;
          font-weight: 600;
          font-family: inherit;
          cursor: pointer;
          transition: all 0.15s ease;
        }

        .filter-trigger-btn:hover {
          background: #f1f5f9;
          border-color: #cbd5e1;
          color: #0f172a;
        }

        .filter-trigger-btn.active {
          background: #eef2ff;
          border-color: #c7d2fe;
          color: #4338ca;
          font-weight: 700;
        }

        .filter-trigger-btn.preset-btn {
          background: #faf5ff;
          border-color: #e9d5ff;
          color: #7e22ce;
        }

        .filter-dot-active {
          width: 6px;
          height: 6px;
          border-radius: 50%;
          background: #4f46e5;
          display: inline-block;
        }

        /* Filter Popover */
        .filter-popover {
          position: absolute;
          top: calc(100% + 8px);
          left: 0;
          z-index: 100;
          background: #ffffff;
          border: 1px solid #cbd5e1;
          border-radius: 12px;
          box-shadow: 0 12px 32px rgba(15, 23, 42, 0.12), 0 4px 10px rgba(15, 23, 42, 0.06);
          padding: 14px;
          animation: popoverDropIn 0.15s cubic-bezier(0.16, 1, 0.3, 1);
        }

        @keyframes popoverDropIn {
          from {
            opacity: 0;
            transform: translateY(-6px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }

        .filter-popover-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 8px;
          margin-bottom: 10px;
          border-bottom: 1px solid #f1f5f9;
        }

        .popover-title {
          font-size: 12.5px;
          font-weight: 700;
          color: #0f172a;
        }

        .popover-close-btn {
          display: flex;
          align-items: center;
          justify-content: center;
          width: 22px;
          height: 22px;
          border: none;
          background: transparent;
          color: #94a3b8;
          border-radius: 4px;
          cursor: pointer;
          transition: all 0.12s;
        }

        .popover-close-btn:hover {
          background: #fee2e2;
          color: #ef4444;
        }

        .filter-popover-body {
          display: flex;
          flex-direction: column;
          gap: 10px;
        }

        .popover-field {
          display: flex;
          flex-direction: column;
          gap: 4px;
        }

        .popover-label {
          font-size: 11px;
          font-weight: 600;
          color: #64748b;
          text-transform: uppercase;
          letter-spacing: 0.3px;
        }

        .popover-select,
        .popover-input {
          height: 32px;
          padding: 0 8px;
          border: 1px solid #cbd5e1;
          border-radius: 6px;
          font-size: 12px;
          font-family: inherit;
          color: #0f172a;
          background: #ffffff;
        }

        .popover-select:focus,
        .popover-input:focus {
          outline: none;
          border-color: #6366f1;
        }

        .popover-row {
          display: flex;
          gap: 8px;
        }

        .popover-row .popover-field {
          flex: 1;
        }

        .popover-extent-info {
          font-size: 11px;
          color: #475569;
          background: #f8fafc;
          padding: 6px 8px;
          border-radius: 6px;
          border: 1px solid #e2e8f0;
        }

        .popover-quick-chips {
          display: flex;
          flex-wrap: wrap;
          gap: 5px;
          margin-top: 4px;
        }

        .popover-chip-btn {
          background: #f1f5f9;
          border: 1px solid #e2e8f0;
          color: #475569;
          font-size: 10.5px;
          font-weight: 600;
          padding: 3px 8px;
          border-radius: 5px;
          cursor: pointer;
          transition: all 0.12s;
        }

        .popover-chip-btn:hover {
          background: #eef2ff;
          border-color: #c7d2fe;
          color: #4338ca;
        }

        .popover-action-btns {
          display: flex;
          gap: 8px;
          margin-top: 6px;
        }

        .popover-btn {
          flex: 1;
          height: 30px;
          display: flex;
          align-items: center;
          justify-content: center;
          border: 1px solid #e2e8f0;
          border-radius: 6px;
          background: #f8fafc;
          color: #334155;
          font-size: 11.5px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.12s;
        }

        .popover-btn:hover {
          background: #f1f5f9;
        }

        .popover-btn.primary {
          background: #4f46e5;
          border-color: #4338ca;
          color: #ffffff;
        }

        .popover-btn.primary:hover {
          background: #4338ca;
        }

        .popover-btn.danger {
          background: #fee2e2;
          border-color: #fecaca;
          color: #dc2626;
        }

        .popover-btn.danger:hover {
          background: #fecaca;
        }

        .popover-clear-btn {
          background: transparent;
          border: none;
          color: #dc2626;
          font-size: 11.5px;
          font-weight: 600;
          cursor: pointer;
          text-align: left;
          padding: 4px 0 0;
        }

        .popover-clear-btn:hover {
          text-decoration: underline;
        }

        /* Categorical Checklist */
        .popover-checklist-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          font-size: 11px;
          font-weight: 600;
          color: #64748b;
          margin-top: 4px;
        }

        .popover-link-btn {
          background: transparent;
          border: none;
          color: #4f46e5;
          font-size: 11px;
          font-weight: 600;
          cursor: pointer;
          padding: 0;
        }

        .popover-link-btn:hover {
          text-decoration: underline;
        }

        .popover-checklist-scroll {
          max-height: 160px;
          overflow-y: auto;
          display: flex;
          flex-direction: column;
          gap: 4px;
          padding-right: 4px;
          margin-top: 4px;
        }

        .popover-checkbox-row {
          display: flex;
          align-items: center;
          gap: 7px;
          font-size: 12px;
          color: #1e293b;
          cursor: pointer;
          padding: 3px 6px;
          border-radius: 5px;
          transition: background 0.1s;
        }

        .popover-checkbox-row:hover {
          background: #f8fafc;
        }

        .popover-check-text {
          flex: 1;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }

        .popover-check-count {
          font-size: 10px;
          font-weight: 700;
          color: #64748b;
          background: #f1f5f9;
          padding: 1px 6px;
          border-radius: 10px;
        }

        /* Saved Presets */
        .popover-save-current-btn {
          display: flex;
          align-items: center;
          justify-content: center;
          gap: 6px;
          width: 100%;
          height: 30px;
          background: #faf5ff;
          border: 1px dashed #d8b4fe;
          color: #7e22ce;
          font-size: 11.5px;
          font-weight: 600;
          border-radius: 6px;
          cursor: pointer;
          transition: all 0.15s;
        }

        .popover-save-current-btn:hover:not(:disabled) {
          background: #f3e8ff;
          border-color: #c084fc;
        }

        .popover-save-current-btn:disabled {
          opacity: 0.45;
          cursor: not-allowed;
        }

        .popover-save-form {
          background: #f8fafc;
          padding: 8px;
          border-radius: 8px;
          border: 1px solid #e2e8f0;
        }

        .popover-section-label {
          font-size: 10.5px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.4px;
          color: #94a3b8;
          margin-top: 6px;
        }

        .popover-empty-notice {
          font-size: 11.5px;
          color: #94a3b8;
          font-style: italic;
          padding: 4px 0;
        }

        .popover-presets-list {
          display: flex;
          flex-direction: column;
          gap: 6px;
          max-height: 150px;
          overflow-y: auto;
        }

        .popover-preset-item {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
          padding: 6px 8px;
          border: 1px solid #e2e8f0;
          border-radius: 6px;
          background: #ffffff;
        }

        .preset-item-info {
          flex: 1;
          min-width: 0;
        }

        .preset-name {
          font-size: 12px;
          font-weight: 700;
          color: #0f172a;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }

        .preset-meta {
          font-size: 10.5px;
          color: #64748b;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }

        .preset-item-actions {
          display: flex;
          align-items: center;
          gap: 4px;
        }

        .preset-apply-btn {
          height: 24px;
          padding: 0 8px;
          background: #4f46e5;
          color: white;
          border: none;
          border-radius: 4px;
          font-size: 11px;
          font-weight: 600;
          cursor: pointer;
        }

        .preset-delete-btn {
          width: 24px;
          height: 24px;
          display: flex;
          align-items: center;
          justify-content: center;
          border: none;
          background: transparent;
          color: #94a3b8;
          border-radius: 4px;
          cursor: pointer;
        }

        .preset-delete-btn:hover {
          color: #ef4444;
          background: #fee2e2;
        }

        .filter-reset-btn {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          height: 34px;
          padding: 0 10px;
          border: 1px solid #fee2e2;
          background: #fff5f5;
          color: #dc2626;
          border-radius: 8px;
          font-size: 12px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.15s;
        }

        .filter-reset-btn:hover {
          background: #fee2e2;
          border-color: #fecaca;
        }

        .filter-bar-right {
          display: flex;
          align-items: center;
        }

        .filter-telemetry-badge {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 6px 12px;
          border-radius: 8px;
          font-size: 12px;
          font-weight: 600;
          transition: all 0.2s;
        }

        .filter-telemetry-badge.full {
          background: #f0fdf4;
          border: 1px solid #bbf7d0;
          color: #166534;
        }

        .filter-telemetry-badge.filtered {
          background: #eef2ff;
          border: 1px solid #c7d2fe;
          color: #3730a3;
        }

        .filter-telemetry-badge.low {
          background: #fffbeb;
          border: 1px solid #fde68a;
          color: #92400e;
        }

        .telemetry-dot {
          width: 7px;
          height: 7px;
          border-radius: 50%;
          background: currentColor;
        }

        .telemetry-pct {
          font-weight: 700;
          opacity: 0.85;
        }

        /* Active Filter Chips Bar */
        .active-filter-chips-bar {
          display: flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
          padding: 8px 12px;
          background: #f8fafc;
          border: 1px solid #e2e8f0;
          border-top: none;
          border-radius: 0 0 10px 10px;
          margin-top: -4px;
        }

        .active-chips-label {
          font-size: 11px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.4px;
          color: #64748b;
        }

        .active-filter-chip {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          background: #ffffff;
          border: 1px solid #c7d2fe;
          padding: 3px 8px;
          border-radius: 6px;
          font-size: 11.5px;
          color: #1e293b;
        }

        .chip-key {
          font-weight: 700;
          color: #4f46e5;
        }

        .chip-val {
          font-weight: 500;
          color: #334155;
        }

        .chip-remove-btn {
          display: flex;
          align-items: center;
          justify-content: center;
          width: 15px;
          height: 15px;
          border: none;
          background: #e0e7ff;
          color: #4338ca;
          border-radius: 50%;
          cursor: pointer;
          transition: all 0.12s;
        }

        .chip-remove-btn:hover {
          background: #fee2e2;
          color: #dc2626;
        }

        .clear-all-chips-link {
          background: transparent;
          border: none;
          color: #dc2626;
          font-size: 11px;
          font-weight: 700;
          cursor: pointer;
          margin-left: 4px;
        }

        .clear-all-chips-link:hover {
          text-decoration: underline;
        }

        /* =====================================================
           ADVANCED VISUALIZATION TOOLBAR & CONTROLS
        ===================================================== */

        .chart-action-toolbar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 10px;
          padding: 8px 12px;
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 10px;
          margin-bottom: 16px;
          box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
        }

        .chart-toolbar-group {
          display: flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
        }

        .chart-toolbar-tag {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          font-size: 11px;
          font-weight: 700;
          letter-spacing: 0.4px;
          text-transform: uppercase;
          color: #4f46e5;
          background: #eef2ff;
          padding: 4px 8px;
          border-radius: 6px;
          border: 1px solid #c7d2fe;
        }

        .chart-control-cluster {
          display: inline-flex;
          align-items: center;
          background: #f8fafc;
          border: 1px solid #e2e8f0;
          border-radius: 8px;
          padding: 2px 4px;
          gap: 2px;
        }

        .chart-ctrl-btn {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          gap: 5px;
          background: transparent;
          border: none;
          color: #475569;
          font-size: 12px;
          font-weight: 600;
          padding: 5px 8px;
          border-radius: 6px;
          cursor: pointer;
          transition: all 0.15s ease;
          line-height: 1;
        }

        .chart-ctrl-btn:hover:not(:disabled) {
          background: #e2e8f0;
          color: #0f172a;
        }

        .chart-ctrl-btn:disabled {
          opacity: 0.4;
          cursor: not-allowed;
        }

        .chart-ctrl-btn.reset {
          color: #4f46e5;
          font-size: 11px;
          padding: 4px 6px;
        }
        .chart-ctrl-btn.reset:hover {
          background: #eef2ff;
        }

        .chart-zoom-val {
          font-size: 11.5px;
          font-weight: 700;
          color: #0f172a;
          min-width: 40px;
          text-align: center;
        }

        .chart-pan-text {
          font-size: 11px;
          font-weight: 600;
          color: #64748b;
          padding: 0 4px;
          white-space: nowrap;
        }

        .chart-export-dropdown-wrap {
          position: relative;
        }

        .chart-ctrl-btn.export-trigger {
          background: #f8fafc;
          border: 1px solid #e2e8f0;
        }
        .chart-ctrl-btn.export-trigger:hover {
          background: #f1f5f9;
          border-color: #cbd5e1;
        }

        .chart-export-menu {
          position: absolute;
          top: calc(100% + 6px);
          right: 0;
          width: 215px;
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 10px;
          box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.1), 0 8px 10px -6px rgba(0, 0, 0, 0.05);
          padding: 6px;
          z-index: 50;
          animation: menuFadeIn 0.15s ease-out;
        }

        @keyframes menuFadeIn {
          from {
            opacity: 0;
            transform: translateY(-4px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }

        .export-menu-header {
          font-size: 10px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.5px;
          color: #94a3b8;
          padding: 6px 8px 4px;
        }

        .export-menu-item {
          display: flex;
          align-items: center;
          gap: 8px;
          width: 100%;
          text-align: left;
          background: transparent;
          border: none;
          padding: 7px 10px;
          border-radius: 6px;
          font-size: 12px;
          font-weight: 500;
          color: #334155;
          cursor: pointer;
          transition: all 0.12s ease;
        }

        .export-menu-item:hover {
          background: #f1f5f9;
          color: #0f172a;
        }

        .chart-ctrl-btn.fullscreen-btn {
          background: #f8fafc;
          border: 1px solid #e2e8f0;
          color: #334155;
        }
        .chart-ctrl-btn.fullscreen-btn:hover {
          background: #eef2ff;
          border-color: #c7d2fe;
          color: #4f46e5;
        }
        .chart-ctrl-btn.fullscreen-btn.active {
          background: #4f46e5;
          border-color: #4f46e5;
          color: #ffffff;
        }

        /* INTERACTIVE LEGEND */
        .interactive-legend-container {
          display: flex;
          align-items: center;
          justify-content: center;
          gap: 12px;
          flex-wrap: wrap;
          margin-top: 14px;
          padding: 8px 14px;
          background: #f8fafc;
          border-radius: 8px;
          border: 1px solid #f1f5f9;
        }

        .interactive-legend-list {
          display: flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
          justify-content: center;
        }

        .interactive-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          background: #ffffff;
          border: 1px solid #e2e8f0;
          padding: 4px 10px;
          border-radius: 20px;
          font-size: 11.5px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.15s ease;
          color: #334155;
        }

        .interactive-legend-item:hover {
          border-color: #cbd5e1;
          transform: translateY(-1px);
        }

        .interactive-legend-item.muted {
          opacity: 0.45;
          background: #f1f5f9;
          border-style: dashed;
        }

        .legend-color-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          display: inline-block;
          flex-shrink: 0;
        }

        .legend-show-all-btn {
          display: inline-flex;
          align-items: center;
          gap: 4px;
          background: #eef2ff;
          border: 1px solid #c7d2fe;
          color: #4f46e5;
          font-size: 11px;
          font-weight: 600;
          padding: 3px 8px;
          border-radius: 6px;
          cursor: pointer;
          transition: all 0.15s;
        }
        .legend-show-all-btn:hover {
          background: #e0e7ff;
        }

        /* PROFESSIONAL GLASS TOOLTIP */
        .custom-glass-tooltip {
          background: rgba(15, 23, 42, 0.92);
          backdrop-filter: blur(10px);
          -webkit-backdrop-filter: blur(10px);
          color: #ffffff;
          border: 1px solid rgba(255, 255, 255, 0.15);
          border-radius: 10px;
          padding: 10px 14px;
          box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25), 0 4px 12px rgba(0, 0, 0, 0.15);
          font-size: 12px;
          min-width: 160px;
          max-width: 280px;
          pointer-events: none;
          z-index: 100;
        }

        .custom-glass-tooltip .tooltip-header {
          font-weight: 700;
          font-size: 12.5px;
          color: #f8fafc;
          border-bottom: 1px solid rgba(255, 255, 255, 0.12);
          padding-bottom: 6px;
          margin-bottom: 6px;
          word-break: break-word;
        }

        .custom-glass-tooltip .tooltip-body {
          display: flex;
          flex-direction: column;
          gap: 5px;
        }

        .custom-glass-tooltip .tooltip-entry {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
        }

        .custom-glass-tooltip .tooltip-entry-label {
          display: flex;
          align-items: center;
          gap: 6px;
          color: #cbd5e1;
          font-size: 11.5px;
        }

        .custom-glass-tooltip .tooltip-dot {
          width: 7px;
          height: 7px;
          border-radius: 50%;
          display: inline-block;
          flex-shrink: 0;
        }

        .custom-glass-tooltip .tooltip-entry-val {
          font-weight: 700;
          color: #ffffff;
          font-family: monospace;
          font-size: 12px;
        }

        .custom-glass-tooltip .tooltip-footer {
          margin-top: 6px;
          padding-top: 5px;
          border-top: 1px dashed rgba(255, 255, 255, 0.12);
          font-size: 11px;
          color: #94a3b8;
        }

        /* FULLSCREEN MODAL OVERLAY */
        .chart-fullscreen-overlay {
          position: fixed;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          background: rgba(15, 23, 42, 0.75);
          backdrop-filter: blur(8px);
          -webkit-backdrop-filter: blur(8px);
          z-index: 99999;
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 24px;
          animation: overlayFadeIn 0.2s ease-out;
        }

        @keyframes overlayFadeIn {
          from { opacity: 0; }
          to { opacity: 1; }
        }

        .chart-fullscreen-dialog {
          background: #ffffff;
          border-radius: 16px;
          width: 95vw;
          max-width: 1400px;
          height: 92vh;
          max-height: 900px;
          display: flex;
          flex-direction: column;
          box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.35);
          border: 1px solid #cbd5e1;
          overflow: hidden;
          animation: modalScaleUp 0.2s cubic-bezier(0.16, 1, 0.3, 1);
        }

        @keyframes modalScaleUp {
          from {
            opacity: 0;
            transform: scale(0.96);
          }
          to {
            opacity: 1;
            transform: scale(1);
          }
        }

        .chart-fullscreen-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 16px 24px;
          border-bottom: 1px solid #e2e8f0;
          background: #f8fafc;
        }

        .chart-fullscreen-title {
          display: flex;
          align-items: center;
          gap: 10px;
          font-size: 17px;
          font-weight: 700;
          color: #0f172a;
        }

        .chart-fullscreen-badge {
          font-size: 11px;
          font-weight: 700;
          padding: 3px 8px;
          border-radius: 6px;
          background: #e0e7ff;
          color: #4338ca;
          border: 1px solid #c7d2fe;
          letter-spacing: 0.5px;
        }

        .chart-fullscreen-close-btn {
          display: flex;
          align-items: center;
          justify-content: center;
          width: 34px;
          height: 34px;
          border-radius: 8px;
          border: 1px solid #e2e8f0;
          background: #ffffff;
          color: #64748b;
          cursor: pointer;
          transition: all 0.15s;
        }

        .chart-fullscreen-close-btn:hover {
          background: #fee2e2;
          border-color: #fecaca;
          color: #ef4444;
        }

        .chart-fullscreen-toolbar {
          padding: 12px 24px;
          background: #ffffff;
          border-bottom: 1px solid #f1f5f9;
        }

        .chart-fullscreen-body {
          flex: 1;
          padding: 24px;
          overflow-y: auto;
          display: flex;
          flex-direction: column;
          justify-content: center;
          background: #ffffff;
        }

        /* PROFILE SIDE PANEL STYLING */

        .profile-section-heading {
          font-size: 11.5px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.6px;
          color: #64748b;
          margin: 18px 0 10px;
          display: flex;
          align-items: center;
          justify-content: space-between;
        }

        /* MODERN ENTERPRISE METRIC CARDS FOR DATASET PROFILE */
        .profile-metrics-grid {
          display: grid;
          grid-template-columns: repeat(2, 1fr);
          gap: 12px;
          margin-top: 8px;
          margin-bottom: 16px;
        }

        .profile-metric-card {
          position: relative;
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 12px;
          padding: 13px 15px;
          display: flex;
          flex-direction: column;
          justify-content: space-between;
          transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1);
          box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
          border-left: 3.5px solid var(--metric-accent, #4f46e5);
          overflow: hidden;
        }

        .profile-metric-card:hover {
          transform: translateY(-2px);
          border-color: #cbd5e1;
          border-left-color: var(--metric-accent, #4f46e5);
          box-shadow: 0 8px 18px -2px rgba(15, 23, 42, 0.08), 0 2px 6px -1px rgba(15, 23, 42, 0.04);
        }

        .profile-metric-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
          margin-bottom: 6px;
        }

        .profile-metric-title {
          font-size: 10.5px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.5px;
          color: #64748b;
          line-height: 1.2;
        }

        .profile-metric-icon-wrap {
          width: 26px;
          height: 26px;
          border-radius: 7px;
          display: flex;
          align-items: center;
          justify-content: center;
          background: var(--metric-accent-bg, #eef2ff);
          color: var(--metric-accent, #4f46e5);
          border: 1px solid var(--metric-accent-border, #c7d2fe);
          flex-shrink: 0;
          transition: transform 0.2s ease;
        }

        .profile-metric-card:hover .profile-metric-icon-wrap {
          transform: scale(1.08);
        }

        .profile-metric-value-row {
          display: flex;
          align-items: baseline;
          gap: 6px;
          margin-bottom: 3px;
        }

        .profile-metric-value {
          font-size: 17px;
          font-weight: 800;
          color: #0f172a;
          letter-spacing: -0.3px;
          line-height: 1.2;
        }

        .profile-metric-unit {
          font-size: 11px;
          font-weight: 600;
          color: #64748b;
        }

        .profile-metric-subtext {
          font-size: 11px;
          color: #64748b;
          line-height: 1.35;
          display: flex;
          align-items: center;
          gap: 4px;
        }

        .profile-metric-subtext .status-check {
          color: #10b981;
          font-weight: 700;
        }

        .profile-metric-subtext .status-alert {
          color: #ea580c;
          font-weight: 700;
        }

        .profile-chips-scroll {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
          max-height: 160px;
          overflow-y: auto;
          padding: 2px 2px;
        }

        .profile-chips-scroll::-webkit-scrollbar {
          width: 4px;
        }

        .profile-chips-scroll::-webkit-scrollbar-thumb {
          background: #cbd5e1;
          border-radius: 4px;
        }

        .tag-numeric {
          background: #eff6ff;
          color: #1e40af;
          border: 1px solid #bfdbfe;
          padding: 4px 10px;
          border-radius: 6px;
          font-size: 12px;
          font-weight: 600;
          display: inline-flex;
          align-items: center;
          gap: 5px;
          transition: all 0.15s ease;
        }

        .tag-numeric:hover {
          background: #dbeafe;
          border-color: #93c5fd;
        }

        .tag-categorical {
          background: #f5f3ff;
          color: #6d28d9;
          border: 1px solid #ddd6fe;
          padding: 4px 10px;
          border-radius: 6px;
          font-size: 12px;
          font-weight: 600;
          display: inline-flex;
          align-items: center;
          gap: 5px;
          transition: all 0.15s ease;
        }

        .tag-categorical:hover {
          background: #ede9fe;
          border-color: #c4b5fd;
        }

        .column-list {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
        }

        .tag {
          background: #eef2ff;
          color: #4338ca;
          padding: 7px 10px;
          border-radius: 20px;
          font-size: 13px;
        }

        /* ==================================================
           AI INSIGHTS & INTELLIGENCE REDESIGN (4 SECTIONS)
        ================================================== */

        .ai-insights-section {
          margin-bottom: 24px;
          width: 100%;
          box-sizing: border-box;
        }

        .ai-insights-header-box {
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 16px;
          padding: 22px 28px;
          margin-bottom: 22px;
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 24px;
          flex-wrap: wrap;
          box-shadow: 0 4px 16px -2px rgba(15, 23, 42, 0.04);
        }

        .ai-insights-header-left {
          flex: 1;
          min-width: 280px;
        }

        .ai-insights-badge {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          background: #eef2ff;
          color: #4f46e5;
          border: 1px solid #c7d2fe;
          border-radius: 20px;
          padding: 4px 12px;
          font-size: 11.5px;
          font-weight: 700;
          letter-spacing: 0.4px;
          text-transform: uppercase;
          margin-bottom: 8px;
        }

        .ai-insights-main-title {
          font-size: 22px;
          font-weight: 800;
          color: #0f172a;
          margin: 0 0 6px 0;
          letter-spacing: -0.4px;
        }

        .ai-insights-main-sub {
          margin: 0;
          font-size: 13.5px;
          color: #64748b;
          line-height: 1.5;
        }

        .ai-insights-executive-summary {
          flex: 1;
          min-width: 320px;
          max-width: 600px;
          background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
          border: 1px solid #cbd5e1;
          border-radius: 12px;
          padding: 14px 18px;
          box-sizing: border-box;
        }

        .summary-label {
          display: block;
          font-size: 11px;
          font-weight: 800;
          letter-spacing: 0.5px;
          text-transform: uppercase;
          color: #475569;
          margin-bottom: 4px;
        }

        .summary-text {
          margin: 0;
          font-size: 13.5px;
          line-height: 1.55;
          color: #1e293b;
          font-weight: 600;
        }

        /* 4-SECTION GRID */
        .insights-four-grid {
          display: grid;
          grid-template-columns: repeat(2, 1fr);
          gap: 24px;
          width: 100%;
          box-sizing: border-box;
        }

        @media (max-width: 1024px) {
          .insights-four-grid {
            grid-template-columns: 1fr;
            gap: 20px;
          }
        }

        .insight-category-card {
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 16px;
          box-shadow: 0 6px 20px -4px rgba(15, 23, 42, 0.05);
          overflow: hidden;
          display: flex;
          flex-direction: column;
          box-sizing: border-box;
          transition: transform 0.2s ease, box-shadow 0.2s ease;
        }

        .insight-category-card:hover {
          transform: translateY(-2px);
          box-shadow: 0 12px 28px -6px rgba(15, 23, 42, 0.09);
        }

        /* 1. KEY FINDINGS STYLES */
        .card-key-findings {
          border-top: 4px solid #4f46e5;
        }

        .card-key-findings .insight-card-header {
          background: linear-gradient(135deg, #f5f3ff 0%, #eef2ff 100%);
          border-bottom: 1px solid #c7d2fe;
        }

        .card-key-findings .category-icon-wrap {
          background: #4f46e5;
          color: #ffffff;
        }

        .card-key-findings .category-title {
          color: #312e81;
        }

        .card-key-findings .category-tag {
          background: #e0e7ff;
          color: #3730a3;
        }

        .item-icon-findings {
          color: #4f46e5;
          flex-shrink: 0;
          margin-top: 3px;
        }

        /* 2. DETECTED ANOMALIES STYLES */
        .card-anomalies {
          border-top: 4px solid #ea580c;
        }

        .card-anomalies .insight-card-header {
          background: linear-gradient(135deg, #fff7ed 0%, #fef2f2 100%);
          border-bottom: 1px solid #fed7aa;
        }

        .card-anomalies .category-icon-wrap {
          background: #ea580c;
          color: #ffffff;
        }

        .card-anomalies .category-title {
          color: #9a3412;
        }

        .card-anomalies .category-tag {
          background: #ffedd5;
          color: #9a3412;
        }

        .item-icon-anomalies {
          color: #ea580c;
          flex-shrink: 0;
          margin-top: 3px;
        }

        /* 3. BUSINESS RECOMMENDATIONS STYLES */
        .card-recommendations {
          border-top: 4px solid #059669;
        }

        .card-recommendations .insight-card-header {
          background: linear-gradient(135deg, #f0fdf4 0%, #ecfdf5 100%);
          border-bottom: 1px solid #bbf7d0;
          display: flex;
          justify-content: space-between;
          align-items: center;
          padding: 16px 22px;
          flex-wrap: wrap;
          gap: 12px;
        }

        .card-recommendations .category-icon-wrap {
          background: #059669;
          color: #ffffff;
        }

        .card-recommendations .category-title {
          color: #065f46;
        }

        .card-recommendations .category-tag {
          background: #dcfce7;
          color: #065f46;
          font-weight: 700;
          font-size: 11px;
          padding: 4px 10px;
          border-radius: 20px;
        }

        .rec-header-badges {
          display: flex;
          align-items: center;
          gap: 10px;
          flex-wrap: wrap;
        }

        .rec-verified-badge {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          background: rgba(16, 185, 129, 0.12);
          border: 1px solid rgba(16, 185, 129, 0.3);
          color: #047857;
          font-size: 11px;
          font-weight: 600;
          padding: 4px 10px;
          border-radius: 20px;
          box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
        }

        .rec-filter-toolbar {
          padding: 12px 22px;
          background: #f8fafc;
          border-bottom: 1px solid #e2e8f0;
        }

        .rec-filter-pills {
          display: flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
        }

        .rec-filter-pill {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          background: #ffffff;
          border: 1px solid #cbd5e1;
          color: #475569;
          font-size: 12px;
          font-weight: 600;
          padding: 5px 12px;
          border-radius: 20px;
          cursor: pointer;
          transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .rec-filter-pill:hover {
          background: #f1f5f9;
          border-color: #94a3b8;
          color: #0f172a;
        }

        .rec-filter-pill.active {
          background: #0f172a;
          color: #ffffff;
          border-color: #0f172a;
          box-shadow: 0 2px 6px rgba(15, 23, 42, 0.15);
        }

        .rec-filter-pill.pill-high.active {
          background: #dc2626;
          border-color: #dc2626;
          color: #ffffff;
        }

        .rec-filter-pill.pill-med.active {
          background: #d97706;
          border-color: #d97706;
          color: #ffffff;
        }

        .rec-filter-pill.pill-quick.active {
          background: #059669;
          border-color: #059669;
          color: #ffffff;
        }

        .rec-filter-pill.pill-strat.active {
          background: #7c3aed;
          border-color: #7c3aed;
          color: #ffffff;
        }

        .rec-dot {
          width: 7px;
          height: 7px;
          border-radius: 50%;
          display: inline-block;
        }

        .dot-high { background: #ef4444; }
        .dot-med { background: #f59e0b; }
        .dot-quick { background: #10b981; }
        .dot-strat { background: #8b5cf6; }

        .rec-card-body-container {
          padding: 18px 22px !important;
          background: #fdfdfd;
        }

        .rec-cards-list {
          display: flex;
          flex-direction: column;
          gap: 16px;
        }

        .rec-card {
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 12px;
          padding: 18px 20px;
          box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
          transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1);
          position: relative;
        }

        .rec-card:hover {
          transform: translateY(-2px);
          box-shadow: 0 6px 20px rgba(0, 0, 0, 0.06);
          border-color: #cbd5e1;
        }

        .rec-badge-high-card {
          border-left: 5px solid #ef4444;
        }

        .rec-badge-med-card {
          border-left: 5px solid #f59e0b;
        }

        .rec-badge-quick-card {
          border-left: 5px solid #10b981;
        }

        .rec-badge-strat-card {
          border-left: 5px solid #8b5cf6;
        }

        .rec-card-top-row {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 12px;
          flex-wrap: wrap;
          gap: 10px;
        }

        .rec-card-tags {
          display: flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
        }

        .rec-priority-badge {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          font-size: 11px;
          font-weight: 700;
          letter-spacing: 0.04em;
          text-transform: uppercase;
          padding: 4px 10px;
          border-radius: 6px;
        }

        .rec-badge-high {
          background: #fee2e2;
          color: #b91c1c;
          border: 1px solid #fca5a5;
        }

        .rec-badge-med {
          background: #fef3c7;
          color: #b45309;
          border: 1px solid #fde68a;
        }

        .rec-badge-quick {
          background: #dcfce7;
          color: #15803d;
          border: 1px solid #86efac;
        }

        .rec-badge-strat {
          background: #ede9fe;
          color: #6d28d9;
          border: 1px solid #c4b5fd;
        }

        .rec-pulse-dot {
          width: 6px;
          height: 6px;
          border-radius: 50%;
          background: currentColor;
          box-shadow: 0 0 6px currentColor;
        }

        .rec-category-tag {
          font-size: 11px;
          font-weight: 600;
          color: #475569;
          background: #f1f5f9;
          border: 1px solid #e2e8f0;
          padding: 3px 8px;
          border-radius: 6px;
        }

        .rec-card-actions {
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .rec-action-btn {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          font-size: 12px;
          font-weight: 600;
          padding: 5px 11px;
          border-radius: 6px;
          cursor: pointer;
          transition: all 0.18s ease;
        }

        .rec-copy-btn {
          background: #f8fafc;
          border: 1px solid #cbd5e1;
          color: #334155;
        }

        .rec-copy-btn:hover {
          background: #e2e8f0;
          color: #0f172a;
        }

        .rec-copy-btn.copied {
          background: #dcfce7;
          border-color: #86efac;
          color: #15803d;
        }

        .rec-icon-success {
          color: #15803d;
        }

        .rec-copilot-btn {
          background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
          border: none;
          color: #ffffff;
          box-shadow: 0 2px 5px rgba(79, 70, 229, 0.25);
        }

        .rec-copilot-btn:hover {
          background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%);
          box-shadow: 0 4px 10px rgba(79, 70, 229, 0.35);
          transform: translateY(-1px);
        }

        .rec-title {
          font-size: 15px;
          font-weight: 700;
          color: #0f172a;
          margin-bottom: 8px;
          line-height: 1.35;
        }

        .rec-action-text {
          font-size: 13.5px;
          color: #334155;
          line-height: 1.6;
          margin-bottom: 12px;
        }

        .rec-impact-row {
          display: flex;
          align-items: flex-start;
          gap: 8px;
          background: rgba(240, 253, 244, 0.7);
          border: 1px solid #bbf7d0;
          border-left: 4px solid #10b981;
          border-radius: 8px;
          padding: 9px 13px;
          margin-bottom: 12px;
          font-size: 12.5px;
          line-height: 1.5;
        }

        .rec-impact-label {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          font-weight: 700;
          color: #166534;
          flex-shrink: 0;
        }

        .rec-impact-value {
          color: #15803d;
          font-weight: 500;
        }

        .rec-evidence-box {
          background: #f8fafc;
          border: 1px solid #e2e8f0;
          border-radius: 8px;
          padding: 11px 14px;
        }

        .rec-evidence-header {
          display: flex;
          align-items: center;
          gap: 6px;
          font-size: 11px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.04em;
          color: #4f46e5;
          margin-bottom: 5px;
        }

        .rec-evidence-icon {
          color: #4f46e5;
        }

        .rec-evidence-text {
          font-size: 12.5px;
          color: #475569;
          line-height: 1.5;
          margin: 0;
          font-family: inherit;
        }

        .item-icon-recommendations {
          color: #059669;
          flex-shrink: 0;
          margin-top: 3px;
        }

        /* 4. INTERESTING TRENDS STYLES */
        .card-trends {
          border-top: 4px solid #0284c7;
        }

        .card-trends .insight-card-header {
          background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
          border-bottom: 1px solid #bae6fd;
        }

        .card-trends .category-icon-wrap {
          background: #0284c7;
          color: #ffffff;
        }

        .card-trends .category-title {
          color: #0369a1;
        }

        .card-trends .category-tag {
          background: #e0f2fe;
          color: #0369a1;
        }

        .item-icon-trends {
          color: #0284c7;
          flex-shrink: 0;
          margin-top: 3px;
        }

        /* CARD HEADER & BODY */
        .insight-card-header {
          padding: 16px 22px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
        }

        .header-icon-title {
          display: flex;
          align-items: center;
          gap: 12px;
        }

        .category-icon-wrap {
          width: 36px;
          height: 36px;
          border-radius: 10px;
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
          box-shadow: 0 4px 10px -2px rgba(0, 0, 0, 0.12);
        }

        .category-title {
          margin: 0;
          font-size: 16px;
          font-weight: 800;
          letter-spacing: -0.2px;
          line-height: 1.25;
        }

        .category-subtitle {
          font-size: 11.5px;
          color: #64748b;
          font-weight: 500;
          display: block;
          margin-top: 2px;
        }

        .category-tag {
          font-size: 11px;
          font-weight: 800;
          letter-spacing: 0.3px;
          padding: 3px 9px;
          border-radius: 6px;
          text-transform: uppercase;
          white-space: nowrap;
        }

        .insight-card-body {
          padding: 22px 24px;
          flex: 1;
          display: flex;
          flex-direction: column;
          justify-content: flex-start;
          background: #ffffff;
        }

        .insight-items-list {
          list-style: none;
          margin: 0;
          padding: 0;
          display: flex;
          flex-direction: column;
          gap: 14px;
        }

        .insight-item {
          display: flex;
          align-items: flex-start;
          gap: 12px;
          font-size: 13.5px;
          line-height: 1.6;
          color: #1e293b;
          font-weight: 500;
        }

        .insight-item span {
          flex: 1;
        }

        /* DATA SOURCE PANEL */

        .source-panel {
          background: white;
          border-radius: 16px;
          padding: 24px 28px;
          box-shadow:
            0 4px 18px
            rgba(0,0,0,0.06);
          margin-bottom: 24px;
          border: 1px solid #e2e8f0;
          width: 100%;
          box-sizing: border-box;
        }

        .source-panel-header {
          display: flex;
          justify-content: space-between;
          align-items: flex-start;
          gap: 15px;
          margin-bottom: 18px;
        }

        .source-panel-title {
          font-size: 20px;
          font-weight: 700;
          display: flex;
          align-items: center;
          gap: 9px;
        }

        .source-panel-description {
          color: #64748b;
          font-size: 13px;
          margin-top: 5px;
        }

        .close-source-btn {
          border: 1px solid #cbd5e1;
          background: white;
          color: #475569;
          padding: 7px 11px;
          border-radius: 7px;
          cursor: pointer;
        }

        .mongo-controls {
          display: flex;
          gap: 12px;
          align-items: center;
          flex-wrap: wrap;
        }

        .mongo-select {
          min-width: 260px;
          padding: 11px 13px;
          border: 1px solid #cbd5e1;
          border-radius: 8px;
          background: white;
          font-size: 14px;
        }

        .mongo-status {
          display: flex;
          align-items: center;
          gap: 7px;
          margin: 14px 0;
          font-size: 13px;
          color: #475569;
        }

        .mongo-preview {
          margin-top: 18px;
          overflow-x: auto;
          border: 1px solid #e2e8f0;
          border-radius: 10px;
          max-height: 300px;
          overflow-y: auto;
        }

        .mongo-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 13px;
        }

        .mongo-table th {
          position: sticky;
          top: 0;
          background: #f8fafc;
          color: #334155;
          font-weight: 700;
          padding: 10px;
          border-bottom: 1px solid #e2e8f0;
          text-align: left;
          white-space: nowrap;
        }

        .mongo-table td {
          padding: 9px 10px;
          border-bottom: 1px solid #f1f5f9;
          color: #475569;
          white-space: nowrap;
        }

        .mongo-count {
          color: #64748b;
          font-size: 13px;
          margin-top: 10px;
        }

        .source-info {
          margin-top: 14px;
          padding: 12px;
          background: #f8fafc;
          border-radius: 9px;
          color: #475569;
          font-size: 13px;
        }

        /* RESPONSIVE */

        @media (max-width: 1200px) {

          .services-grid {
            grid-template-columns:
              repeat(2, 1fr);
          }

          .kpi-grid {
            gap: 16px;
          }

          .dashboard-grid {
            grid-template-columns: minmax(0, 68%) minmax(0, 32%);
            gap: 20px;
          }

        }

        @media (max-width: 992px) {

          .dashboard-grid {
            grid-template-columns: 1fr;
            gap: 20px;
          }

          .insights-grid {
            grid-template-columns: 1fr;
          }

          .chart-container {
            min-height: 460px;
          }

        }

        @media (max-width: 768px) {

          .container {
            padding: 20px 18px;
          }

          .navbar-inner {
            padding: 0 18px;
          }

          .kpi-grid {
            grid-template-columns:
              repeat(2, 1fr);
            gap: 14px;
          }

          .services-grid {
            grid-template-columns:
              repeat(2, 1fr);
            gap: 12px;
          }

          .card,
          .upload-card,
          .source-panel,
          .welcome-card,
          .dataset-overview-header-card {
            padding: 20px 20px;
          }

          .chart-container {
            min-height: 420px;
          }

        }

        @media (max-width: 600px) {

          .container {
            padding: 16px 14px;
          }

          .kpi-grid {
            grid-template-columns: 1fr;
            gap: 12px;
          }

          .services-grid {
            grid-template-columns: 1fr;
            gap: 10px;
          }

          .navbar {
            min-height: auto;
            padding: 12px 14px;
          }

          .navbar-inner {
            flex-direction: column;
            align-items: stretch;
            gap: 12px;
            padding: 0;
            min-height: auto;
          }

          .navbar-right {
            width: 100%;
            justify-content: space-between;
          }

          .card,
          .upload-card,
          .source-panel,
          .welcome-card,
          .dataset-overview-header-card {
            padding: 16px 16px;
          }

          .chart-container {
            min-height: 340px;
          }

        }

        /* SQL STUDIO & AI PROMPT STYLES */
        .btn-secondary {
          background: white;
          border: 1px solid #cbd5e1;
          color: #1e293b;
          padding: 9px 15px;
          border-radius: 8px;
          font-weight: 600;
          cursor: pointer;
          display: inline-flex;
          align-items: center;
          gap: 7px;
          font-size: 13px;
          transition: all 0.2s;
        }

        .btn-secondary:hover {
          background: #f8fafc;
          border-color: #94a3b8;
        }

        .sql-engine-selector {
          display: flex;
          gap: 10px;
          margin-bottom: 16px;
          flex-wrap: wrap;
        }

        .engine-btn {
          background: #f1f5f9;
          border: 1px solid #e2e8f0;
          padding: 8px 14px;
          border-radius: 8px;
          font-weight: 600;
          font-size: 13px;
          cursor: pointer;
          color: #334155;
          transition: all 0.2s;
        }

        .engine-btn:hover {
          background: #e2e8f0;
        }

        .active-engine {
          background: #4f46e5;
          color: white;
          border-color: #4f46e5;
        }

        .sql-config-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
          gap: 12px;
          margin-bottom: 16px;
        }

        .sql-label {
          font-size: 12px;
          font-weight: 600;
          color: #64748b;
          display: block;
          margin-bottom: 4px;
        }

        .sql-input {
          width: 100%;
          padding: 10px 12px;
          border: 1px solid #cbd5e1;
          border-radius: 8px;
          font-size: 13px;
          box-sizing: border-box;
        }

        .sql-textarea {
          width: 100%;
          padding: 12px;
          border: 1px solid #cbd5e1;
          border-radius: 8px;
          font-size: 13px;
          font-family: monospace;
          box-sizing: border-box;
          resize: vertical;
          background: #f8fafc;
        }

        .chip-group {
          display: flex;
          gap: 8px;
          flex-wrap: wrap;
        }

        .chip-btn {
          background: #f8fafc;
          border: 1px solid #cbd5e1;
          color: #334155;
          padding: 6px 12px;
          border-radius: 20px;
          font-size: 12px;
          font-weight: 500;
          cursor: pointer;
          transition: all 0.15s;
        }

        .chip-btn:hover {
          background: #e0e7ff;
          color: #4338ca;
          border-color: #c7d2fe;
        }

        /* =====================================================
           AI DATASET GENERATOR & STUDIO STYLES
        ===================================================== */
        .ai-gen-container {
          display: flex;
          flex-direction: column;
          gap: 18px;
        }

        .ai-gen-section-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          margin-bottom: 10px;
          flex-wrap: wrap;
          gap: 8px;
        }

        .ai-gen-section-title {
          font-size: 13.5px;
          font-weight: 700;
          color: #1e293b;
          display: flex;
          align-items: center;
          gap: 7px;
        }

        .ai-gen-badge-count {
          background: #e0e7ff;
          color: #4338ca;
          font-size: 11px;
          font-weight: 700;
          padding: 2px 8px;
          border-radius: 12px;
        }

        /* Composer & Autocomplete */
        .ai-gen-composer-container {
          position: relative;
          background: #ffffff;
          border: 1.5px solid #cbd5e1;
          border-radius: 12px;
          box-shadow: 0 2px 6px -1px rgba(0, 0, 0, 0.04);
          transition: border-color 0.2s, box-shadow 0.2s;
        }

        .ai-gen-composer-container:focus-within {
          border-color: #4f46e5;
          box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.12);
        }

        .ai-gen-textarea-input {
          width: 100%;
          border: none;
          outline: none;
          padding: 14px 16px;
          font-size: 13.5px;
          line-height: 1.55;
          color: #0f172a;
          background: transparent;
          box-sizing: border-box;
          resize: vertical;
          min-height: 80px;
          font-family: inherit;
        }

        .ai-gen-composer-bottom {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 8px 14px;
          background: #f8fafc;
          border-top: 1px solid #f1f5f9;
          border-bottom-left-radius: 11px;
          border-bottom-right-radius: 11px;
          font-size: 11.5px;
          color: #64748b;
        }

        /* Autocomplete Dropdown */
        .ai-gen-autocomplete-dropdown {
          position: absolute;
          top: calc(100% + 4px);
          left: 0;
          right: 0;
          background: #ffffff;
          border: 1.5px solid #cbd5e1;
          border-radius: 10px;
          box-shadow: 0 12px 28px -4px rgba(15, 23, 42, 0.15), 0 4px 8px -2px rgba(15, 23, 42, 0.06);
          z-index: 9999;
          overflow: hidden;
          max-height: 290px;
          overflow-y: auto;
          animation: fadeInDown 0.15s ease-out;
        }

        .ai-gen-ac-header {
          padding: 7px 12px;
          background: #f8fafc;
          border-bottom: 1px solid #e2e8f0;
          font-size: 11px;
          font-weight: 700;
          color: #64748b;
          display: flex;
          align-items: center;
          justify-content: space-between;
        }

        .ai-gen-ac-item {
          padding: 10px 14px;
          border-bottom: 1px solid #f1f5f9;
          cursor: pointer;
          display: flex;
          align-items: flex-start;
          gap: 10px;
          transition: background 0.15s;
        }

        .ai-gen-ac-item:last-child {
          border-bottom: none;
        }

        .ai-gen-ac-item:hover,
        .ai-gen-ac-item.active {
          background: #eef2ff;
        }

        .ai-gen-ac-badge {
          font-size: 10px;
          font-weight: 700;
          padding: 2px 6px;
          border-radius: 4px;
          background: #e0e7ff;
          color: #4338ca;
          flex-shrink: 0;
          margin-top: 1px;
        }

        .ai-gen-ac-text {
          font-size: 12.5px;
          color: #1e293b;
          line-height: 1.4;
        }

        /* Modifier Chips */
        .ai-gen-modifiers-row {
          display: flex;
          gap: 8px;
          flex-wrap: wrap;
          margin-top: 10px;
          align-items: center;
        }

        .ai-gen-modifier-chip {
          background: #ffffff;
          border: 1px dashed #94a3b8;
          color: #334155;
          padding: 5px 11px;
          border-radius: 16px;
          font-size: 11.5px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.15s;
          display: inline-flex;
          align-items: center;
          gap: 5px;
        }

        .ai-gen-modifier-chip:hover {
          background: #eff6ff;
          border-color: #3b82f6;
          border-style: solid;
          color: #1d4ed8;
          transform: translateY(-1px);
        }

        /* Row Count Pill Selector */
        .ai-gen-rows-selector {
          display: inline-flex;
          align-items: center;
          background: #f1f5f9;
          padding: 3px;
          border-radius: 8px;
          gap: 2px;
        }

        .ai-gen-row-pill {
          background: transparent;
          border: none;
          padding: 4px 10px;
          border-radius: 6px;
          font-size: 11.5px;
          font-weight: 700;
          color: #64748b;
          cursor: pointer;
          transition: all 0.15s;
        }

        .ai-gen-row-pill.active {
          background: #ffffff;
          color: #0f172a;
          box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        }

        /* Telemetry KPI Bar */
        .ai-gen-telemetry-grid {
          display: grid;
          grid-template-columns: repeat(4, 1fr);
          gap: 12px;
        }

        @media (max-width: 860px) {
          .ai-gen-telemetry-grid {
            grid-template-columns: repeat(2, 1fr);
          }
        }

        @media (max-width: 500px) {
          .ai-gen-telemetry-grid {
            grid-template-columns: 1fr;
          }
        }

        .ai-gen-telemetry-card {
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 10px;
          padding: 12px 14px;
          display: flex;
          align-items: center;
          gap: 12px;
          box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
        }

        .ai-gen-telemetry-icon-box {
          width: 38px;
          height: 38px;
          border-radius: 8px;
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
        }

        .ai-gen-telemetry-label {
          font-size: 11px;
          font-weight: 600;
          color: #64748b;
          text-transform: uppercase;
          letter-spacing: 0.4px;
          margin-bottom: 2px;
        }

        .ai-gen-telemetry-val {
          font-size: 15px;
          font-weight: 800;
          color: #0f172a;
          line-height: 1.2;
        }

        .ai-gen-telemetry-sub {
          font-size: 10.5px;
          color: #94a3b8;
        }

        /* Tabbed Preview Station */
        .ai-gen-preview-station {
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 12px;
          overflow: hidden;
          box-shadow: 0 2px 8px -2px rgba(15, 23, 42, 0.05);
        }

        .ai-gen-preview-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 12px 18px;
          background: #f8fafc;
          border-bottom: 1px solid #e2e8f0;
          flex-wrap: wrap;
          gap: 10px;
        }

        .ai-gen-tabs-list {
          display: flex;
          gap: 6px;
          flex-wrap: wrap;
        }

        .ai-gen-tab-btn {
          background: transparent;
          border: 1px solid transparent;
          padding: 6px 14px;
          border-radius: 7px;
          font-size: 12.5px;
          font-weight: 700;
          color: #64748b;
          cursor: pointer;
          display: inline-flex;
          align-items: center;
          gap: 7px;
          transition: all 0.15s;
        }

        .ai-gen-tab-btn:hover {
          background: #f1f5f9;
          color: #1e293b;
        }

        .ai-gen-tab-btn.active {
          background: #4f46e5;
          color: #ffffff;
          box-shadow: 0 2px 6px -1px rgba(79, 70, 229, 0.35);
        }

        .ai-gen-preview-body {
          padding: 16px 18px;
        }

        .ai-gen-sample-notice {
          display: flex;
          align-items: center;
          gap: 8px;
          background: #eff6ff;
          border: 1px solid #bfdbfe;
          color: #1e40af;
          padding: 8px 12px;
          border-radius: 8px;
          font-size: 12px;
          margin-bottom: 14px;
          line-height: 1.4;
        }

        /* Sample Table */
        .ai-gen-table-scroll {
          overflow-x: auto;
          border: 1px solid #e2e8f0;
          border-radius: 8px;
        }

        .ai-gen-sample-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 12.5px;
          text-align: left;
        }

        .ai-gen-sample-table th {
          background: #f8fafc;
          padding: 10px 14px;
          font-weight: 700;
          color: #334155;
          border-bottom: 1.5px solid #cbd5e1;
          white-space: nowrap;
        }

        .ai-gen-sample-table td {
          padding: 9px 14px;
          border-bottom: 1px solid #f1f5f9;
          color: #1e293b;
          white-space: nowrap;
        }

        .ai-gen-sample-table tr:last-child td {
          border-bottom: none;
        }

        .ai-gen-sample-table tr:nth-child(even) td {
          background: #fafafa;
        }

        /* Column Preview Grid */
        .ai-gen-columns-grid {
          display: grid;
          grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
          gap: 10px;
        }

        .ai-gen-column-card {
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 8px;
          padding: 10px 12px;
          display: flex;
          flex-direction: column;
          gap: 4px;
          transition: border-color 0.15s;
        }

        .ai-gen-column-card:hover {
          border-color: #cbd5e1;
          background: #f8fafc;
        }

        .ai-gen-col-top {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 6px;
        }

        .ai-gen-col-name {
          font-size: 13px;
          font-weight: 700;
          color: #0f172a;
          font-family: monospace;
        }

        .ai-gen-col-type-tag {
          font-size: 11px;
          font-weight: 700;
          padding: 2px 7px;
          border-radius: 4px;
          display: inline-flex;
          align-items: center;
          gap: 4px;
        }

        .ai-gen-col-role {
          font-size: 11px;
          font-weight: 600;
          color: #475569;
        }

        .ai-gen-col-domain {
          font-size: 10.5px;
          color: #94a3b8;
          font-style: italic;
        }

        /* Schema Table */
        .ai-gen-schema-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 12px;
          text-align: left;
        }

        .ai-gen-schema-table th {
          background: #f8fafc;
          padding: 9px 12px;
          font-weight: 700;
          color: #334155;
          border-bottom: 1.5px solid #cbd5e1;
        }

        .ai-gen-schema-table td {
          padding: 8px 12px;
          border-bottom: 1px solid #f1f5f9;
          color: #1e293b;
        }

        .ai-gen-schema-table tr:nth-child(even) td {
          background: #fafafa;
        }

        .ai-gen-code-badge {
          background: #f1f5f9;
          color: #0f172a;
          font-family: monospace;
          font-size: 11px;
          padding: 2px 6px;
          border-radius: 4px;
          border: 1px solid #e2e8f0;
        }

        .ai-gen-constraint-tag {
          background: #fef3c7;
          color: #92400e;
          font-size: 10.5px;
          font-weight: 600;
          padding: 2px 6px;
          border-radius: 4px;
        }

        /* Action Buttons */
        .ai-gen-action-bar {
          display: flex;
          align-items: center;
          gap: 12px;
          margin-top: 14px;
          flex-wrap: wrap;
        }

        /* =====================================================
           MODERN FLOATING AI COPILOT & CHATGPT STYLES
        ===================================================== */

        /* Floating Trigger FAB (Always accessible at bottom-right) */
        .floating-copilot-trigger {
          position: fixed;
          bottom: 24px;
          right: 28px;
          z-index: 9998;
          display: flex;
          align-items: center;
          gap: 10px;
          padding: 12px 20px;
          background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
          color: #ffffff;
          border: none;
          border-radius: 9999px;
          font-size: 14px;
          font-weight: 600;
          cursor: pointer;
          box-shadow: 0 10px 25px -3px rgba(79, 70, 229, 0.45), 0 4px 6px -2px rgba(79, 70, 229, 0.2);
          transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .floating-copilot-trigger:hover {
          transform: translateY(-3px) scale(1.02);
          box-shadow: 0 14px 30px -2px rgba(79, 70, 229, 0.55), 0 6px 10px -2px rgba(79, 70, 229, 0.3);
          background: linear-gradient(135deg, #4338ca 0%, #6d28d9 100%);
        }

        .floating-copilot-trigger .fab-pulse {
          position: relative;
          display: flex;
          align-items: center;
          justify-content: center;
        }

        .floating-copilot-trigger .fab-pulse::before {
          content: "";
          position: absolute;
          width: 100%;
          height: 100%;
          border-radius: 50%;
          background: rgba(255, 255, 255, 0.4);
          animation: fabPulse 2s infinite ease-out;
        }

        @keyframes fabPulse {
          0% { transform: scale(1); opacity: 0.8; }
          100% { transform: scale(1.8); opacity: 0; }
        }

        /* Floating Chat Panel Container */
        .floating-copilot-panel {
          position: fixed;
          bottom: 24px;
          right: 28px;
          width: 450px;
          height: 640px;
          max-height: calc(100vh - 48px);
          max-width: calc(100vw - 32px);
          background: #ffffff;
          border-radius: 20px;
          box-shadow: 0 24px 60px -10px rgba(15, 23, 42, 0.28), 0 0 0 1px rgba(226, 232, 240, 0.9);
          z-index: 9999;
          display: flex;
          flex-direction: column;
          overflow: hidden;
          transition: width 0.3s cubic-bezier(0.16, 1, 0.3, 1), height 0.3s cubic-bezier(0.16, 1, 0.3, 1), transform 0.25s cubic-bezier(0.16, 1, 0.3, 1);
          animation: copilotSlideUp 0.28s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .floating-copilot-panel.expanded {
          width: 780px;
          height: 740px;
        }

        @keyframes copilotSlideUp {
          from {
            opacity: 0;
            transform: translateY(20px) scale(0.96);
          }
          to {
            opacity: 1;
            transform: translateY(0) scale(1);
          }
        }

        /* Panel Header */
        .copilot-panel-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 14px 18px;
          background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%);
          color: #ffffff;
          border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }

        .copilot-header-info {
          display: flex;
          align-items: center;
          gap: 12px;
        }

        .copilot-header-avatar {
          width: 36px;
          height: 36px;
          border-radius: 10px;
          background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
          display: flex;
          align-items: center;
          justify-content: center;
          box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
          color: #ffffff;
        }

        .copilot-header-title {
          font-size: 15px;
          font-weight: 700;
          line-height: 1.2;
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .copilot-active-pill {
          display: inline-flex;
          align-items: center;
          gap: 4px;
          font-size: 11px;
          font-weight: 500;
          color: #a5b4fc;
          background: rgba(255, 255, 255, 0.1);
          padding: 2px 8px;
          border-radius: 12px;
          max-width: 170px;
          overflow: hidden;
          text-overflow: ellipsis;
          white-space: nowrap;
        }

        .copilot-header-controls {
          display: flex;
          align-items: center;
          gap: 6px;
        }

        .copilot-ctrl-btn {
          background: rgba(255, 255, 255, 0.1);
          border: none;
          color: #e2e8f0;
          width: 30px;
          height: 30px;
          border-radius: 8px;
          display: flex;
          align-items: center;
          justify-content: center;
          cursor: pointer;
          transition: all 0.15s;
        }

        .copilot-ctrl-btn:hover {
          background: rgba(255, 255, 255, 0.22);
          color: #ffffff;
        }

        .copilot-ctrl-btn.close:hover {
          background: #ef4444;
          color: #ffffff;
        }

        /* Panel Body & Chat Scroll Area */
        .copilot-panel-body {
          flex: 1;
          overflow-y: auto;
          padding: 18px;
          background: #f8fafc;
          display: flex;
          flex-direction: column;
          gap: 16px;
          scroll-behavior: smooth;
        }

        /* Empty State & Starter Prompts */
        .copilot-empty-state {
          display: flex;
          flex-direction: column;
          align-items: center;
          text-align: center;
          padding: 20px 8px 10px;
          margin: auto 0;
        }

        .copilot-empty-icon {
          width: 54px;
          height: 54px;
          border-radius: 16px;
          background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);
          color: #4f46e5;
          display: flex;
          align-items: center;
          justify-content: center;
          margin-bottom: 14px;
          box-shadow: 0 4px 12px rgba(79, 70, 229, 0.12);
        }

        .copilot-empty-title {
          font-size: 17px;
          font-weight: 700;
          color: #0f172a;
          margin-bottom: 6px;
        }

        .copilot-empty-desc {
          font-size: 13px;
          color: #64748b;
          max-width: 340px;
          line-height: 1.5;
          margin-bottom: 20px;
        }

        .copilot-suggestions-grid {
          display: grid;
          grid-template-columns: repeat(2, 1fr);
          gap: 10px;
          width: 100%;
        }

        .copilot-suggestion-card {
          display: flex;
          flex-direction: column;
          align-items: flex-start;
          text-align: left;
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 12px;
          padding: 12px 14px;
          cursor: pointer;
          transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
          box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
        }

        .copilot-suggestion-card:hover {
          border-color: #818cf8;
          background: #faf5ff;
          transform: translateY(-2px);
          box-shadow: 0 6px 14px rgba(99, 102, 241, 0.12);
        }

        .suggestion-card-header {
          display: flex;
          align-items: center;
          gap: 7px;
          font-size: 12px;
          font-weight: 700;
          color: #312e81;
          margin-bottom: 5px;
        }

        .suggestion-card-text {
          font-size: 11.5px;
          color: #64748b;
          line-height: 1.4;
          display: -webkit-box;
          -webkit-line-clamp: 2;
          -webkit-box-orient: vertical;
          overflow: hidden;
        }

        /* Message Rows */
        .chat-message-row {
          display: flex;
          gap: 10px;
          align-items: flex-start;
          width: 100%;
          animation: messageFadeIn 0.2s ease-out;
        }

        @keyframes messageFadeIn {
          from { opacity: 0; transform: translateY(6px); }
          to { opacity: 1; transform: translateY(0); }
        }

        .chat-message-row.user {
          flex-direction: row-reverse;
        }

        .chat-avatar {
          width: 32px;
          height: 32px;
          border-radius: 10px;
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
          font-size: 12px;
          font-weight: 700;
        }

        .chat-avatar.user-avatar {
          background: #e0e7ff;
          color: #4338ca;
        }

        .chat-avatar.assistant-avatar {
          background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
          color: #ffffff;
          box-shadow: 0 2px 6px rgba(79, 70, 229, 0.3);
        }

        .chat-bubble-container {
          max-width: 82%;
          display: flex;
          flex-direction: column;
        }

        .chat-message-row.user .chat-bubble-container {
          align-items: flex-end;
        }

        .chat-bubble {
          padding: 12px 16px;
          border-radius: 16px;
          font-size: 13.5px;
          line-height: 1.6;
          word-break: break-word;
        }

        .chat-bubble-user {
          background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%);
          color: #ffffff;
          border-bottom-right-radius: 4px;
          box-shadow: 0 4px 12px rgba(79, 70, 229, 0.2);
        }

        .chat-bubble-assistant {
          background: #ffffff;
          color: #1e293b;
          border: 1px solid #e2e8f0;
          border-bottom-left-radius: 4px;
          box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }

        .chat-meta-bar {
          display: flex;
          align-items: center;
          gap: 8px;
          margin-top: 4px;
          font-size: 11px;
          color: #94a3b8;
          padding: 0 4px;
        }

        /* Typing Indicator Bubble */
        .copilot-typing-bubble {
          display: flex;
          align-items: center;
          gap: 8px;
          padding: 10px 16px;
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 16px;
          border-bottom-left-radius: 4px;
          box-shadow: 0 2px 6px rgba(0, 0, 0, 0.03);
          width: fit-content;
        }

        .typing-dots {
          display: flex;
          align-items: center;
          gap: 4px;
        }

        .typing-dots span {
          width: 6px;
          height: 6px;
          border-radius: 50%;
          background: #6366f1;
          display: inline-block;
          animation: typingBounce 1.4s infinite ease-in-out both;
        }

        .typing-dots span:nth-child(1) { animation-delay: -0.32s; }
        .typing-dots span:nth-child(2) { animation-delay: -0.16s; }
        .typing-dots span:nth-child(3) { animation-delay: 0s; }

        @keyframes typingBounce {
          0%, 80%, 100% {
            transform: scale(0.6);
            opacity: 0.4;
          }
          40% {
            transform: scale(1.15);
            opacity: 1;
          }
        }

        .typing-status-text {
          font-size: 12px;
          color: #64748b;
          font-weight: 500;
        }

        /* Quick Chips Bar Above Input */
        .copilot-quick-chips-bar {
          display: flex;
          gap: 6px;
          overflow-x: auto;
          padding: 8px 16px;
          background: #ffffff;
          border-top: 1px solid #f1f5f9;
          white-space: nowrap;
          scrollbar-width: none;
        }

        .copilot-quick-chips-bar::-webkit-scrollbar {
          display: none;
        }

        .copilot-quick-chip {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          background: #f1f5f9;
          color: #475569;
          border: 1px solid #e2e8f0;
          border-radius: 14px;
          padding: 5px 11px;
          font-size: 11.5px;
          font-weight: 500;
          cursor: pointer;
          transition: all 0.15s;
          flex-shrink: 0;
        }

        .copilot-quick-chip:hover {
          background: #eef2ff;
          color: #4f46e5;
          border-color: #c7d2fe;
          transform: translateY(-1px);
        }

        /* Panel Footer & Input */
        .copilot-panel-footer {
          padding: 12px 16px;
          background: #ffffff;
          border-top: 1px solid #e2e8f0;
        }

        .copilot-input-form {
          display: flex;
          align-items: center;
          gap: 8px;
          background: #f8fafc;
          border: 1.5px solid #e2e8f0;
          border-radius: 14px;
          padding: 4px 6px 4px 14px;
          transition: border-color 0.2s, box-shadow 0.2s;
        }

        .copilot-input-form:focus-within {
          border-color: #6366f1;
          box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.12);
          background: #ffffff;
        }

        .copilot-text-input {
          flex: 1;
          border: none;
          background: transparent;
          font-size: 13.5px;
          color: #0f172a;
          outline: none;
          padding: 8px 0;
        }

        .copilot-text-input::placeholder {
          color: #94a3b8;
        }

        .copilot-send-button {
          width: 36px;
          height: 36px;
          border-radius: 10px;
          background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%);
          color: #ffffff;
          border: none;
          display: flex;
          align-items: center;
          justify-content: center;
          cursor: pointer;
          transition: all 0.15s;
          flex-shrink: 0;
        }

        .copilot-send-button:disabled {
          background: #cbd5e1;
          cursor: not-allowed;
          opacity: 0.6;
        }

        .copilot-send-button:not(:disabled):hover {
          background: linear-gradient(135deg, #4338ca 0%, #4f46e5 100%);
          transform: scale(1.05);
        }

        /* In-Page Launcher Banner (Replaces old static card in dashboard) */
        .inpage-copilot-banner {
          background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
          border: 2px dashed #c7d2fe;
          border-radius: 16px;
          padding: 24px 28px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 20px;
          margin-bottom: 28px;
          box-sizing: border-box;
          transition: all 0.2s;
        }

        .inpage-copilot-banner:hover {
          border-color: #818cf8;
          background: linear-gradient(135deg, #f5f3ff 0%, #eef2ff 100%);
        }

        .inpage-copilot-left {
          display: flex;
          align-items: center;
          gap: 18px;
        }

        .inpage-copilot-icon {
          width: 48px;
          height: 48px;
          border-radius: 14px;
          background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
          color: #ffffff;
          display: flex;
          align-items: center;
          justify-content: center;
          box-shadow: 0 6px 16px rgba(79, 70, 229, 0.28);
          flex-shrink: 0;
        }

        .inpage-copilot-title {
          font-size: 16px;
          font-weight: 700;
          color: #1e1b4b;
          margin-bottom: 4px;
        }

        .inpage-copilot-desc {
          font-size: 13px;
          color: #475569;
          line-height: 1.4;
        }

        .inpage-copilot-open-btn {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 10px 20px;
          background: #4f46e5;
          color: #ffffff;
          border: none;
          border-radius: 10px;
          font-size: 13.5px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.2s;
          white-space: nowrap;
          box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25);
        }

        .inpage-copilot-open-btn:hover {
          background: #4338ca;
          transform: translateY(-2px);
          box-shadow: 0 6px 16px rgba(79, 70, 229, 0.35);
        }

        /* Markdown & Code Block Styles */
        .chat-markdown-root {
          font-size: 13.5px;
          line-height: 1.6;
          color: inherit;
        }

        .chat-markdown-root p {
          margin: 0 0 8px 0;
        }

        .chat-markdown-root p:last-child {
          margin-bottom: 0;
        }

        .chat-inline-code {
          font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
          font-size: 12px;
          background: rgba(99, 102, 241, 0.1);
          color: #4338ca;
          padding: 1px 5px;
          border-radius: 4px;
          border: 1px solid rgba(99, 102, 241, 0.18);
        }

        .chat-inline-bold {
          font-weight: 700;
          color: #0f172a;
        }

        .chat-inline-italic {
          font-style: italic;
        }

        .chat-md-h1, .chat-md-h2, .chat-md-h3 {
          font-weight: 700;
          color: #0f172a;
          margin: 12px 0 6px 0;
          line-height: 1.3;
        }

        .chat-md-h1 { font-size: 16px; }
        .chat-md-h2 { font-size: 14.5px; }
        .chat-md-h3 { font-size: 13.5px; }

        .chat-md-ul, .chat-md-ol {
          margin: 6px 0 10px 0;
          padding-left: 20px;
        }

        .chat-md-ul li, .chat-md-ol li {
          margin-bottom: 4px;
          font-size: 13px;
        }

        .chat-md-blockquote {
          margin: 8px 0;
          padding: 6px 12px;
          background: #f1f5f9;
          border-left: 3px solid #6366f1;
          border-radius: 0 6px 6px 0;
          color: #475569;
          font-size: 12.5px;
        }

        .chat-md-attribution-badge {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          margin-top: 8px;
          padding: 4px 10px;
          background: #ecfdf5;
          border: 1px solid #a7f3d0;
          border-radius: 6px;
          font-size: 11.5px;
          font-weight: 600;
          color: #047857;
        }

        .chat-code-block {
          margin: 10px 0;
          border-radius: 10px;
          overflow: hidden;
          background: #0f172a;
          border: 1px solid #1e293b;
          box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
        }

        .code-block-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 6px 12px;
          background: #1e293b;
          border-bottom: 1px solid #334155;
        }

        .code-lang-tag {
          font-size: 11px;
          font-weight: 700;
          color: #94a3b8;
          letter-spacing: 0.5px;
        }

        .code-copy-btn {
          display: inline-flex;
          align-items: center;
          gap: 4px;
          background: transparent;
          border: 1px solid #475569;
          border-radius: 6px;
          color: #cbd5e1;
          padding: 3px 8px;
          font-size: 11px;
          cursor: pointer;
          transition: all 0.15s;
        }

        .code-copy-btn:hover {
          background: #334155;
          color: #ffffff;
        }

        .code-content-box {
          margin: 0;
          padding: 12px 14px;
          overflow-x: auto;
          color: #e2e8f0;
          font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
          font-size: 12px;
          line-height: 1.5;
        }

        .chat-md-table-wrap {
          margin: 10px 0;
          overflow-x: auto;
          border-radius: 8px;
          border: 1px solid #e2e8f0;
        }

        .chat-md-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 12px;
        }

        .chat-md-table th {
          background: #f1f5f9;
          padding: 6px 10px;
          font-weight: 600;
          color: #334155;
          text-align: left;
          border-bottom: 1px solid #cbd5e1;
        }

        .chat-md-table td {
          padding: 6px 10px;
          border-bottom: 1px solid #f1f5f9;
          color: #475569;
        }

        .chat-md-table tr:last-child td {
          border-bottom: none;
        }

        .chat-md-table tr:nth-child(even) td {
          background: #fafafa;
        }

        /* GIT REPOSITORY INGESTION STYLING */
        .git-tab-bar {
          display: flex;
          gap: 10px;
          border-bottom: 2px solid #f1f5f9;
          padding-bottom: 12px;
          margin-bottom: 20px;
          flex-wrap: wrap;
        }

        .git-tab-btn {
          display: flex;
          align-items: center;
          gap: 7px;
          padding: 9px 16px;
          border-radius: 8px;
          font-size: 13px;
          font-weight: 600;
          cursor: pointer;
          border: 1px solid #e2e8f0;
          background: #f8fafc;
          color: #64748b;
          transition: all 0.2s ease;
        }

        .git-tab-btn:hover {
          background: #f1f5f9;
          color: #1e293b;
        }

        .git-tab-btn.active {
          background: #4f46e5;
          color: #ffffff;
          border-color: #4f46e5;
          box-shadow: 0 2px 8px rgba(79, 70, 229, 0.25);
        }

        .git-preset-pill {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          background: #f1f5f9;
          border: 1px solid #cbd5e1;
          border-radius: 999px;
          padding: 6px 14px;
          font-size: 12px;
          color: #334155;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.15s ease;
        }

        .git-preset-pill:hover {
          background: #e2e8f0;
          color: #0f172a;
          border-color: #94a3b8;
          transform: translateY(-1px);
        }

        .git-file-table-wrap {
          border: 1px solid #e2e8f0;
          border-radius: 10px;
          overflow: hidden;
          margin-top: 14px;
          background: white;
        }

        .git-file-table {
          width: 100%;
          border-collapse: collapse;
          font-size: 13px;
        }

        .git-file-table th {
          background: #f8fafc;
          padding: 11px 16px;
          text-align: left;
          font-weight: 600;
          color: #475569;
          border-bottom: 2px solid #e2e8f0;
        }

        .git-file-table td {
          padding: 12px 16px;
          border-bottom: 1px solid #f1f5f9;
          color: #1e293b;
          vertical-align: middle;
        }

        .git-file-table tr:last-child td {
          border-bottom: none;
        }

        .git-file-table tr:hover td {
          background: #f8fafc;
        }

        .git-badge {
          display: inline-block;
          padding: 3px 8px;
          border-radius: 5px;
          font-size: 11px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.5px;
        }

        .git-badge-csv {
          background: #ecfdf5;
          color: #059669;
          border: 1px solid #a7f3d0;
        }

        .git-badge-xlsx {
          background: #eff6ff;
          color: #2563eb;
          border: 1px solid #bfdbfe;
        }

        .git-badge-json {
          background: #fef3c7;
          color: #d97706;
          border: 1px solid #fde68a;
        }

        .git-action-btn {
          background: #4f46e5;
          color: white;
          border: none;
          padding: 6px 14px;
          border-radius: 7px;
          font-size: 12px;
          font-weight: 600;
          cursor: pointer;
          display: inline-flex;
          align-items: center;
          gap: 6px;
          transition: background 0.15s ease;
        }

        .git-action-btn:hover:not(:disabled) {
          background: #4338ca;
        }

        .git-action-btn:disabled {
          opacity: 0.6;
          cursor: not-allowed;
        }

        /* MULTI-DATASET COMBINED VIEW & SWITCH VIEW STYLING */
        .view-mode-tabs {
          display: flex;
          gap: 10px;
          margin-bottom: 14px;
          flex-wrap: wrap;
        }

        .view-mode-pill {
          display: inline-flex;
          align-items: center;
          gap: 7px;
          padding: 8px 18px;
          border-radius: 999px;
          font-size: 13px;
          font-weight: 700;
          cursor: pointer;
          border: 1px solid #cbd5e1;
          background: #f8fafc;
          color: #475569;
          transition: all 0.2s ease;
        }

        .view-mode-pill:hover {
          background: #f1f5f9;
          color: #0f172a;
          transform: translateY(-1px);
        }

        .view-mode-pill.active {
          background: #4f46e5;
          color: white;
          border-color: #4f46e5;
          box-shadow: 0 3px 10px rgba(79, 70, 229, 0.25);
        }

        .metric-pill-btn {
          border: 1px solid #cbd5e1;
          background: white;
          color: #475569;
          padding: 5px 12px;
          border-radius: 6px;
          font-size: 12px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.15s ease;
        }

        .metric-pill-btn:hover {
          background: #f1f5f9;
        }

        .metric-pill-btn.active {
          background: #4f46e5;
          color: white;
          border-color: #4f46e5;
        }

        .switch-view-header-bar {
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 12px;
          padding: 12px 18px;
          margin-bottom: 18px;
          display: flex;
          justify-content: space-between;
          align-items: center;
          flex-wrap: wrap;
          gap: 12px;
          box-shadow: 0 2px 6px rgba(0,0,0,0.02);
        }

        .switch-view-btn {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 6px 14px;
          border-radius: 8px;
          font-size: 13px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.15s ease;
          border: 1px solid #e2e8f0;
          background: #f8fafc;
          color: #475569;
        }

        .switch-view-btn:hover {
          background: #f1f5f9;
          color: #1e293b;
        }

        .switch-view-btn.active {
          background: #4f46e5;
          color: #ffffff;
          border-color: #4f46e5;
          box-shadow: 0 2px 6px rgba(79, 70, 229, 0.25);
        }

        /* SOURCE BADGES */
        .source-badge {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 4px 12px;
          border-radius: 999px;
          font-size: 12px;
          font-weight: 700;
          letter-spacing: 0.2px;
          box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
        }

        .source-badge-upload {
          background: #eff6ff;
          color: #1d4ed8;
          border: 1px solid #bfdbfe;
        }

        .source-badge-mysql {
          background: #f0f9ff;
          color: #0369a1;
          border: 1px solid #bae6fd;
        }

        .source-badge-sqlite {
          background: #eef2ff;
          color: #4338ca;
          border: 1px solid #c7d2fe;
        }

        .source-badge-postgres {
          background: #f0fdfa;
          color: #0f766e;
          border: 1px solid #99f6e4;
        }

        .source-badge-mongodb {
          background: #f0fdf4;
          color: #15803d;
          border: 1px solid #bbf7d0;
        }

        .source-badge-github {
          background: #f5f3ff;
          color: #6d28d9;
          border: 1px solid #ddd6fe;
        }

        .source-badge-prompt {
          background: #fffbeb;
          color: #b45309;
          border: 1px solid #fde68a;
        }

        .source-badge-combined {
          background: #4f46e5;
          color: #ffffff;
          border: 1px solid #4338ca;
        }

        /* DATASET OVERVIEW INFORMATION HEADER CARD */
        .dataset-overview-header-card {
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 16px;
          padding: 24px 28px;
          margin-bottom: 24px;
          box-shadow: 0 4px 20px rgba(0, 0, 0, 0.04);
          position: relative;
          overflow: hidden;
          width: 100%;
          box-sizing: border-box;
        }

        .dataset-overview-header-card::before {
          content: "";
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          height: 4px;
          background: linear-gradient(90deg, #4f46e5 0%, #06b6d4 50%, #10b981 100%);
        }

        .overview-header-top {
          display: flex;
          justify-content: space-between;
          align-items: center;
          flex-wrap: wrap;
          gap: 12px;
        }

        .overview-meta-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
          gap: 14px;
          padding-top: 14px;
          border-top: 1px solid #f1f5f9;
        }

        .overview-meta-item {
          display: flex;
          flex-direction: column;
          background: #f8fafc;
          padding: 12px 14px;
          border-radius: 10px;
          border: 1px solid #e2e8f0;
          transition: transform 0.15s ease, border-color 0.15s ease;
        }

        .overview-meta-item:hover {
          border-color: #cbd5e1;
          transform: translateY(-1px);
        }

        .overview-meta-label {
          font-size: 11px;
          font-weight: 700;
          color: #64748b;
          letter-spacing: 0.5px;
          text-transform: uppercase;
          margin-bottom: 4px;
        }

        .overview-meta-val {
          font-size: 14px;
          font-weight: 700;
          color: #1e293b;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }

        .overview-meta-sub {
          font-size: 11px;
          color: #94a3b8;
          margin-top: 3px;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }

        /* GENERATED DATASET CARD & PREVIEW TABLE */
        .generated-dataset-card {
          margin-bottom: 24px;
          border-left: 4px solid #7c3aed;
        }

        .generated-dataset-table-container::-webkit-scrollbar {
          width: 6px;
          height: 6px;
        }

        .generated-dataset-table-container::-webkit-scrollbar-thumb {
          background: #cbd5e1;
          border-radius: 4px;
        }

        .generated-dataset-table-container::-webkit-scrollbar-thumb:hover {
          background: #94a3b8;
        }

        /* ==================================================
           AI ANALYSIS PROGRESS EXPERIENCE
        ================================================== */

        .analysis-progress-card {
          background: #ffffff;
          border-radius: 16px;
          border: 1px solid rgba(99, 102, 241, 0.25);
          box-shadow: 0 16px 36px -8px rgba(15, 23, 42, 0.08), 0 0 0 1px rgba(99, 102, 241, 0.12);
          padding: 28px;
          margin-bottom: 24px;
          position: relative;
          overflow: hidden;
          animation: slideDownFade 0.35s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .analysis-progress-card::before {
          content: "";
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          height: 4px;
          background: linear-gradient(90deg, #4f46e5 0%, #06b6d4 50%, #8b5cf6 100%);
        }

        @keyframes slideDownFade {
          from {
            opacity: 0;
            transform: translateY(-12px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }

        @keyframes progressShimmer {
          0% {
            transform: translateX(-100%);
          }
          100% {
            transform: translateX(250%);
          }
        }

        @keyframes pulseRing {
          0% {
            box-shadow: 0 0 0 0 rgba(99, 102, 241, 0.45);
          }
          70% {
            box-shadow: 0 0 0 10px rgba(99, 102, 241, 0);
          }
          100% {
            box-shadow: 0 0 0 0 rgba(99, 102, 241, 0);
          }
        }

        @keyframes liveDotPulse {
          0%, 100% {
            opacity: 1;
            transform: scale(1);
          }
          50% {
            opacity: 0.35;
            transform: scale(0.85);
          }
        }

        @keyframes spinFast {
          100% {
            transform: rotate(360deg);
          }
        }

        .animate-spin-fast {
          animation: spinFast 1s linear infinite;
        }

        .analysis-progress-header {
          display: flex;
          align-items: flex-start;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 16px;
          margin-bottom: 22px;
        }

        .progress-header-left {
          flex: 1;
          min-width: 280px;
        }

        .progress-header-ai-badge {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          background: #eef2ff;
          color: #4f46e5;
          border: 1px solid #c7d2fe;
          border-radius: 20px;
          padding: 4px 10px;
          font-size: 11.5px;
          font-weight: 700;
          letter-spacing: 0.3px;
          text-transform: uppercase;
          margin-bottom: 8px;
        }

        .progress-header-title {
          margin: 0 0 4px 0;
          font-size: 20px;
          font-weight: 800;
          color: #0f172a;
          letter-spacing: -0.4px;
        }

        .progress-header-sub {
          margin: 0;
          font-size: 13.5px;
          color: #64748b;
          line-height: 1.5;
        }

        .progress-header-right {
          display: flex;
          align-items: center;
          gap: 10px;
          flex-wrap: wrap;
        }

        .progress-status-badge {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          background: #f8fafc;
          border: 1px solid #e2e8f0;
          padding: 6px 14px;
          border-radius: 8px;
          font-size: 13px;
          font-weight: 600;
          color: #334155;
        }

        .progress-step-counter {
          display: inline-flex;
          align-items: center;
          background: #4f46e5;
          color: #ffffff;
          padding: 6px 14px;
          border-radius: 8px;
          font-size: 13px;
          font-weight: 700;
          letter-spacing: 0.2px;
        }

        /* HERO SPOTLIGHT BANNER */
        .analysis-spotlight-card {
          background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
          border: 1px solid #c7d2fe;
          border-radius: 14px;
          padding: 20px 24px;
          margin-bottom: 22px;
          display: flex;
          flex-direction: column;
          gap: 18px;
          position: relative;
        }

        .spotlight-top-row {
          display: flex;
          align-items: flex-start;
          gap: 18px;
        }

        .spotlight-icon-wrap {
          width: 52px;
          height: 52px;
          border-radius: 14px;
          background: #4f46e5;
          color: #ffffff;
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
          box-shadow: 0 8px 16px -4px rgba(79, 70, 229, 0.4);
          animation: pulseRing 2s infinite;
        }

        .spotlight-details {
          flex: 1;
        }

        .spotlight-tags {
          display: flex;
          align-items: center;
          gap: 8px;
          margin-bottom: 6px;
        }

        .spotlight-stage-badge {
          font-size: 11px;
          font-weight: 800;
          letter-spacing: 0.5px;
          color: #4338ca;
          background: #e0e7ff;
          padding: 2px 8px;
          border-radius: 4px;
        }

        .spotlight-category-tag {
          font-size: 11.5px;
          font-weight: 600;
          color: #64748b;
        }

        .spotlight-stage-title {
          font-size: 17px;
          font-weight: 800;
          color: #1e1b4b;
          margin-bottom: 4px;
          letter-spacing: -0.2px;
        }

        .spotlight-stage-desc {
          font-size: 13.5px;
          color: #475569;
          line-height: 1.5;
        }

        .spotlight-progress-container {
          display: flex;
          flex-direction: column;
          gap: 8px;
        }

        .spotlight-progress-meta {
          display: flex;
          justify-content: space-between;
          align-items: center;
          font-size: 12.5px;
          font-weight: 600;
          color: #475569;
        }

        .progress-meta-value {
          font-size: 14px;
          font-weight: 800;
          color: #4f46e5;
        }

        .spotlight-progress-track {
          width: 100%;
          height: 9px;
          background: #e2e8f0;
          border-radius: 999px;
          overflow: hidden;
          position: relative;
        }

        .spotlight-progress-bar {
          height: 100%;
          background: linear-gradient(90deg, #4f46e5 0%, #6366f1 50%, #06b6d4 100%);
          border-radius: 999px;
          transition: width 0.5s cubic-bezier(0.4, 0, 0.2, 1);
          position: relative;
          overflow: hidden;
        }

        .spotlight-progress-bar::after {
          content: "";
          position: absolute;
          top: 0;
          left: 0;
          bottom: 0;
          right: 0;
          background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.45), transparent);
          animation: progressShimmer 1.8s infinite;
        }

        /* 8-STAGE TIMELINE GRID */
        .analysis-stages-grid {
          display: grid;
          grid-template-columns: repeat(4, 1fr);
          gap: 12px;
          margin-bottom: 20px;
        }

        @media (max-width: 1100px) {
          .analysis-stages-grid {
            grid-template-columns: repeat(2, 1fr);
          }
        }

        @media (max-width: 600px) {
          .analysis-stages-grid {
            grid-template-columns: 1fr;
          }
        }

        .analysis-stage-card {
          padding: 14px 16px;
          border-radius: 12px;
          transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1);
          display: flex;
          flex-direction: column;
          gap: 8px;
          position: relative;
          overflow: hidden;
        }

        /* COMPLETED STAGE */
        .analysis-stage-card.stage-completed {
          background: #f0fdf4;
          border: 1px solid #bbf7d0;
        }

        .stage-completed .stage-card-icon-box {
          background: #dcfce7;
          color: #16a34a;
        }

        .stage-completed .stage-card-step-pill {
          background: #dcfce7;
          color: #15803d;
          font-weight: 700;
        }

        .stage-completed .stage-card-title {
          color: #14532d;
          font-weight: 700;
        }

        .stage-completed .stage-card-badge {
          color: #16a34a;
        }

        /* ACTIVE STAGE */
        .analysis-stage-card.stage-active {
          background: #ffffff;
          border: 2px solid #4f46e5;
          box-shadow: 0 10px 24px -4px rgba(79, 70, 229, 0.25), 0 0 0 1px #4f46e5;
          transform: translateY(-2px);
        }

        .stage-active .stage-card-icon-box {
          background: #eef2ff;
          color: #4f46e5;
          animation: pulseRing 1.8s infinite;
        }

        .stage-active .stage-card-step-pill {
          background: #4f46e5;
          color: #ffffff;
          font-weight: 700;
        }

        .stage-active .stage-card-title {
          color: #1e1b4b;
          font-weight: 800;
        }

        .stage-active .stage-card-badge {
          color: #4f46e5;
          font-weight: 600;
        }

        .stage-icon-pulse {
          animation: pulseRing 1.5s infinite;
        }

        /* PENDING STAGE */
        .analysis-stage-card.stage-pending {
          background: #f8fafc;
          border: 1px solid #e2e8f0;
          opacity: 0.75;
        }

        .stage-pending .stage-card-icon-box {
          background: #f1f5f9;
          color: #94a3b8;
        }

        .stage-pending .stage-card-step-pill {
          background: #f1f5f9;
          color: #64748b;
          font-weight: 600;
        }

        .stage-pending .stage-card-title {
          color: #64748b;
          font-weight: 600;
        }

        .stage-pending .stage-card-badge {
          color: #94a3b8;
        }

        .stage-card-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
        }

        .stage-card-icon-box {
          width: 32px;
          height: 32px;
          border-radius: 8px;
          display: flex;
          align-items: center;
          justify-content: center;
          transition: all 0.2s ease;
        }

        .stage-card-step-pill {
          font-size: 11px;
          padding: 2px 7px;
          border-radius: 4px;
        }

        .stage-card-body {
          display: flex;
          flex-direction: column;
          gap: 2px;
        }

        .stage-card-title {
          font-size: 13.5px;
          line-height: 1.35;
        }

        .stage-card-badge {
          font-size: 11px;
        }

        /* FOOTER DIAGNOSTICS TICKER */
        .analysis-progress-footer {
          display: flex;
          align-items: center;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 12px;
          padding-top: 14px;
          border-top: 1px solid #e2e8f0;
          font-size: 12.5px;
          color: #64748b;
        }

        .footer-status-stream {
          display: flex;
          align-items: center;
          gap: 8px;
          max-width: 80%;
          overflow: hidden;
          text-overflow: ellipsis;
          white-space: nowrap;
        }

        .footer-status-text {
          font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
          color: #334155;
          font-size: 12px;
          overflow: hidden;
          text-overflow: ellipsis;
          white-space: nowrap;
        }

        .footer-live-badge {
          display: flex;
          align-items: center;
          gap: 6px;
          font-weight: 600;
          color: #059669;
          font-size: 12px;
        }

        .footer-live-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          background: #10b981;
          animation: liveDotPulse 1.5s infinite;
        }
      `}</style>

      {/* ==================================================
          NAVBAR
      ================================================== */}

      <header className="navbar">
        <div className="navbar-inner">

          <div
            className="brand"
            onClick={() => setCurrentView("landing")}
            style={{ cursor: "pointer" }}
            title="Click to view Product Landing Page"
          >
            <div className="brand-icon">
              <BarChart3 size={22} />
            </div>
            DataLyze
            <span style={{ fontSize: "11px", fontWeight: "700", color: "#a5b4fc", background: "rgba(99,102,241,0.2)", padding: "2px 8px", borderRadius: "8px", border: "1px solid rgba(99,102,241,0.4)" }}>
              Studio
            </span>
          </div>

          <div className="navbar-right">

            <button
              type="button"
              onClick={() => setCurrentView("landing")}
              style={{
                background: "rgba(255, 255, 255, 0.08)",
                border: "1px solid rgba(255, 255, 255, 0.15)",
                color: "#e2e8f0",
                fontSize: "13px",
                fontWeight: "600",
                padding: "7px 14px",
                borderRadius: "8px",
                display: "flex",
                alignItems: "center",
                gap: "6px",
                cursor: "pointer",
                transition: "all 0.2s ease"
              }}
              title="View Platform Overview"
            >
              <Sparkles size={14} style={{ color: "#38bdf8" }} />
              Platform Overview
            </button>

            <div className="subtitle">
              Welcome, {user?.name}
            </div>

            <button
              className="logout-btn"
              onClick={handleLogout}
            >
              <LogOut size={16} />
              Logout
            </button>

          </div>

        </div>
      </header>

      {/* ==================================================
          MAIN
      ================================================== */}

      <main className="container">

        {/* WELCOME */}

        <section className="welcome-card">

          <div className="welcome-title">
            Welcome to DataLyze 👋
          </div>

          <div className="welcome-description">
            Your Agentic AI-powered data analytics
            workspace. Connect your data, let the AI
            analyze it, and receive dynamic visualizations,
            insights and recommendations.
          </div>

        </section>

        {/* DATA SOURCES */}

        <div className="services-grid">

          <div
            className={`service-card ${
              activeSource === "csv" ? "active-service" : ""
            }`}
            onClick={handleCsvSource}
          >
            <div className="service-icon">
              <FileSpreadsheet size={21} />
            </div>

            <div>
              <div className="service-title">
                CSV / Excel
              </div>

              <div className="service-description">
                Upload datasets
              </div>
            </div>
          </div>

          <div
            className={`service-card ${
              activeSource === "mongodb"
                ? "active-service"
                : ""
            }`}
            onClick={handleMongoSource}
          >
            <div className="service-icon">
              <Database size={21} />
            </div>

            <div>
              <div className="service-title">
                MongoDB
              </div>

              <div className="service-description">
                Connect database
              </div>
            </div>
          </div>

          <div
            className={`service-card ${
              activeSource === "sql" ? "active-service" : ""
            }`}
            onClick={handleSqlSource}
          >
            <div className="service-icon">
              <Server size={21} />
            </div>

            <div>
              <div className="service-title">
                SQL Studio
              </div>

              <div className="service-description">
                SQLite / MySQL / Postgres
              </div>
            </div>
          </div>

          <div
            className={`service-card ${
              activeSource === "prompt" ? "active-service" : ""
            }`}
            onClick={handlePromptSource}
          >
            <div className="service-icon">
              <Sparkles size={21} />
            </div>

            <div>
              <div className="service-title">
                AI Prompt
              </div>

              <div className="service-description">
                Generate & analyze
              </div>
            </div>
          </div>

          <div
            className={`service-card ${
              activeSource === "ml" ? "active-service" : ""
            }`}
            onClick={() => {
              setActiveSource("ml");
              setError("");
            }}
          >
            <div className="service-icon">
              <Brain size={21} />
            </div>

            <div>
              <div className="service-title">
                ML Studio
              </div>

              <div className="service-description">
                Train, tune & predict
              </div>
            </div>
          </div>

          <div
            className={`service-card ${
              activeSource === "dl" ? "active-service" : ""
            }`}
            onClick={() => {
              setActiveSource("dl");
              setError("");
            }}
          >
            <div className="service-icon">
              <Activity size={21} />
            </div>

            <div>
              <div className="service-title">
                Deep Learning
              </div>

              <div className="service-description">
                PyTorch, CNN & Transformers
              </div>
            </div>
          </div>

          <div
            className={`service-card ${
              activeSource === "llm" ? "active-service" : ""
            }`}
            onClick={() => {
              setActiveSource("llm");
              setError("");
            }}
          >
            <div className="service-icon">
              <Sparkles size={21} />
            </div>

            <div>
              <div className="service-title">
                AI Analyst LLM
              </div>

              <div className="service-description">
                Copilot, Insights & Reports
              </div>
            </div>
          </div>

          <div
            className={`service-card ${
              activeSource === "nl2sql" ? "active-service" : ""
            }`}
            onClick={() => {
              setActiveSource("nl2sql");
              setError("");
            }}
          >
            <div className="service-icon">
              <Terminal size={21} />
            </div>

            <div>
              <div className="service-title">
                SQL Copilot AI
              </div>

              <div className="service-description">
                English to SQL & Auto Charts
              </div>
            </div>
          </div>

          <div
            className={`service-card ${
              activeSource === "rag" ? "active-service" : ""
            }`}
            onClick={() => {
              setActiveSource("rag");
              setError("");
            }}
          >
            <div className="service-icon">
              <FileText size={21} />
            </div>

            <div>
              <div className="service-title">
                Document RAG
              </div>

              <div className="service-description">
                PDFs, Search & Citations
              </div>
            </div>
          </div>

          <div
            className={`service-card ${
              activeSource === "agents" ? "active-service" : ""
            }`}
            onClick={() => {
              setActiveSource("agents");
              setError("");
            }}
          >
            <div className="service-icon">
              <Brain size={21} />
            </div>

            <div>
              <div className="service-title">
                AI Agents Team
              </div>

              <div className="service-description">
                LangGraph, CrewAI & AutoGen
              </div>
            </div>
          </div>

          <div
            className={`service-card ${
              activeSource === "research" ? "active-service" : ""
            }`}
            onClick={() => {
              setActiveSource("research");
              setError("");
            }}
          >
            <div className="service-icon">
              <Lightbulb size={21} />
            </div>

            <div>
              <div className="service-title">
                Research Studio
              </div>

              <div className="service-description">
                XAI, Safety & Benchmarks
              </div>
            </div>
          </div>

        </div>

        {/* ACTIVE SOURCE PANEL */}

        {activeSource === "mongodb" && (
          <section className="source-panel">
            <div className="source-panel-header">
              <div>
                <div className="source-panel-title">
                  <Database size={21} />
                  MongoDB Data Source
                </div>
                <div className="source-panel-description">
                  Connect to local or MongoDB Atlas, select any collection, preview records, and analyze with the live DataLyze Agent.
                </div>
              </div>
              <button
                className="close-source-btn"
                onClick={() => {
                  setActiveSource("");
                  setMongoError("");
                  setMongoSuccess("");
                }}
              >
                Close
              </button>
            </div>

            {/* CONNECTION BAR */}
            <div style={{ display: "flex", gap: "10px", alignItems: "center", marginBottom: "15px", flexWrap: "wrap" }}>
              <input
                type="text"
                className="mongo-select"
                style={{ flex: 1, minWidth: "260px" }}
                value={mongoUri}
                onChange={(e) => setMongoUri(e.target.value)}
                placeholder="mongodb://127.0.0.1:27017/datalyze or mongodb+srv://..."
              />
              <button
                className="btn-secondary"
                onClick={handleConnectMongo}
                disabled={mongoLoading}
              >
                <RefreshCw size={15} />
                Connect / Switch URI
              </button>
              <button
                className="btn-secondary"
                onClick={handleSeedMongo}
                disabled={mongoLoading}
                title="Populates sample sales records into local datalyze database"
              >
                <Database size={15} />
                Seed Sample Sales Data
              </button>
            </div>

            {mongoSuccess && (
              <div style={{ color: "#16a34a", fontSize: "14px", marginBottom: "10px", fontWeight: "600" }}>
                ✓ {mongoSuccess}
              </div>
            )}

            {mongoLoading && (
              <div className="mongo-status">
                <Brain size={17} />
                Connecting to MongoDB...
              </div>
            )}

            {!mongoLoading && mongoCollections.length > 0 && (
              <div className="mongo-controls">
                <select
                  className="mongo-select"
                  value={selectedCollection}
                  onChange={(e) => handleMongoCollectionChange(e.target.value)}
                >
                  <option value="">Select MongoDB collection</option>
                  {mongoCollections.map((collection) => (
                    <option key={collection} value={collection}>
                      {collection}
                    </option>
                  ))}
                </select>

                {selectedCollection && (
                  <button
                    className="analyze-btn"
                    onClick={handleMongoAnalyze}
                    disabled={loading}
                  >
                    <Brain size={18} />
                    {loading ? "AI Agent Analyzing..." : "Analyze with AI Agent"}
                  </button>
                )}
              </div>
            )}

            {mongoError && (
              <div className="error" style={{ marginTop: "12px" }}>
                {mongoError}
              </div>
            )}

            {selectedCollection && mongoData.length > 0 && (
              <>
                <div className="mongo-count">
                  Showing {Math.min(mongoData.length, 100)} of {mongoData.length} records.
                </div>

                <div className="mongo-preview">
                  <table className="mongo-table">
                    <thead>
                      <tr>
                        {Object.keys(mongoData[0] || {}).map((column) => (
                          <th key={column}>{column}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {mongoData.slice(0, 100).map((row, rowIndex) => (
                        <tr key={rowIndex}>
                          {Object.keys(mongoData[0] || {}).map((column) => (
                            <td key={column}>
                              {typeof row[column] === "object" && row[column] !== null
                                ? JSON.stringify(row[column])
                                : String(row[column] ?? "")}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </section>
        )}

        {/* SQL STUDIO PANEL */}
        {activeSource === "sql" && (
          <section className="source-panel">
            <div className="source-panel-header">
              <div>
                <div className="source-panel-title">
                  <Server size={21} />
                  SQL Studio (SQLite, MySQL, PostgreSQL)
                </div>
                <div className="source-panel-description">
                  Query relational databases, explore schemas, and pipe table data directly into DataLyze AI Analysis.
                </div>
              </div>
              <button
                className="close-source-btn"
                onClick={() => {
                  setActiveSource("");
                  setSqlError("");
                  setSqlSuccess("");
                }}
              >
                Close
              </button>
            </div>

            {/* ENGINE SELECTOR */}
            <div className="sql-engine-selector">
              <button
                className={`engine-btn ${sqlType === "sqlite" ? "active-engine" : ""}`}
                onClick={() => {
                  setSqlType("sqlite");
                  setSqlConfig({ ...sqlConfig, path: "sample" });
                  setSqlTables([]);
                  setSelectedSqlTable("");
                  setSqlPreviewData([]);
                }}
              >
                ⚡ SQLite (Sample Store Included)
              </button>
              <button
                className={`engine-btn ${sqlType === "mysql" ? "active-engine" : ""}`}
                onClick={() => {
                  setSqlType("mysql");
                  setSqlTables([]);
                  setSelectedSqlTable("");
                  setSqlPreviewData([]);
                }}
              >
                🐬 MySQL
              </button>
              <button
                className={`engine-btn ${sqlType === "postgres" ? "active-engine" : ""}`}
                onClick={() => {
                  setSqlType("postgres");
                  setSqlTables([]);
                  setSelectedSqlTable("");
                  setSqlPreviewData([]);
                }}
              >
                🐘 PostgreSQL
              </button>
            </div>

            {/* CONFIGURATION */}
            {sqlType === "sqlite" ? (
              <div style={{ margin: "16px 0", background: "#f8fafc", padding: "14px", borderRadius: "10px", border: "1px solid #e2e8f0" }}>
                <div style={{ fontSize: "13px", color: "#475569", marginBottom: "8px" }}>
                  <strong>SQLite Database:</strong> Pre-loaded with sample store tables (<code>sales_orders</code>, <code>products</code>, <code>customers</code>), or specify an absolute path to a custom <code>.db</code> file.
                </div>
                <div style={{ display: "flex", gap: "10px", flexWrap: "wrap", alignItems: "center" }}>
                  <input
                    type="text"
                    className="sql-input"
                    style={{ flex: 1, minWidth: "220px" }}
                    value={sqlConfig.path}
                    onChange={(e) => setSqlConfig({ ...sqlConfig, path: e.target.value })}
                    placeholder="'sample' or path to .db file"
                  />
                  <button className="btn-secondary" onClick={handleTestSql} disabled={sqlLoading}>
                    {sqlLoading ? "Connecting..." : "Connect / Load Tables"}
                  </button>
                </div>
              </div>
            ) : (
              <div className="sql-config-grid">
                <div>
                  <label className="sql-label">Host</label>
                  <input
                    type="text"
                    className="sql-input"
                    value={sqlConfig.host}
                    onChange={(e) => setSqlConfig({ ...sqlConfig, host: e.target.value })}
                    placeholder="127.0.0.1"
                  />
                </div>
                <div>
                  <label className="sql-label">Port</label>
                  <input
                    type="text"
                    className="sql-input"
                    value={sqlConfig.port}
                    onChange={(e) => setSqlConfig({ ...sqlConfig, port: e.target.value })}
                    placeholder={sqlType === "mysql" ? "3306" : "5432"}
                  />
                </div>
                <div>
                  <label className="sql-label">Database</label>
                  <input
                    type="text"
                    className="sql-input"
                    value={sqlConfig.database}
                    onChange={(e) => setSqlConfig({ ...sqlConfig, database: e.target.value })}
                    placeholder="database_name"
                  />
                </div>
                <div>
                  <label className="sql-label">User</label>
                  <input
                    type="text"
                    className="sql-input"
                    value={sqlConfig.user}
                    onChange={(e) => setSqlConfig({ ...sqlConfig, user: e.target.value })}
                    placeholder="root / postgres"
                  />
                </div>
                <div>
                  <label className="sql-label">Password</label>
                  <input
                    type="password"
                    className="sql-input"
                    value={sqlConfig.password}
                    onChange={(e) => setSqlConfig({ ...sqlConfig, password: e.target.value })}
                    placeholder="••••••••"
                  />
                </div>
                <div style={{ display: "flex", alignItems: "flex-end" }}>
                  <button className="btn-secondary" style={{ width: "100%", height: "42px" }} onClick={handleTestSql} disabled={sqlLoading}>
                    {sqlLoading ? "Testing..." : "Test & Connect"}
                  </button>
                </div>
              </div>
            )}

            {sqlSuccess && (
              <div style={{ color: "#16a34a", fontSize: "14px", margin: "10px 0", fontWeight: "600" }}>
                ✓ {sqlSuccess}
              </div>
            )}
            {sqlError && (
              <div className="error" style={{ margin: "10px 0" }}>
                {sqlError}
              </div>
            )}

            {/* TABLES & SQL EDITOR */}
            {sqlTables.length > 0 && (
              <div style={{ marginTop: "16px" }}>
                <div style={{ display: "flex", gap: "10px", alignItems: "center", marginBottom: "12px", flexWrap: "wrap" }}>
                  <label style={{ fontWeight: "600", fontSize: "14px" }}>Available Tables:</label>
                  <select
                    className="mongo-select"
                    value={selectedSqlTable}
                    onChange={(e) => {
                      const tbl = e.target.value;
                      setSelectedSqlTable(tbl);
                      setSqlQuery(`SELECT * FROM ${tbl} LIMIT 50;`);
                    }}
                  >
                    {sqlTables.map((t) => (
                      <option key={t} value={t}>{t}</option>
                    ))}
                  </select>
                  <button
                    className="analyze-btn"
                    onClick={handleSqlAnalyze}
                    disabled={loading || !selectedSqlTable}
                  >
                    <Brain size={18} />
                    {loading ? "AI Analyzing..." : `Analyze Table (${selectedSqlTable})`}
                  </button>
                </div>

                <div style={{ marginTop: "12px" }}>
                  <label style={{ fontWeight: "600", fontSize: "14px", display: "block", marginBottom: "6px" }}>
                    SQL Query Editor:
                  </label>
                  <textarea
                    className="sql-textarea"
                    rows={3}
                    value={sqlQuery}
                    onChange={(e) => setSqlQuery(e.target.value)}
                    placeholder="SELECT * FROM sales_orders WHERE revenue > 1000;"
                  />
                  <div style={{ display: "flex", gap: "10px", marginTop: "8px", flexWrap: "wrap" }}>
                    <button className="btn-secondary" onClick={handleRunSqlQuery} disabled={sqlLoading}>
                      <Play size={15} /> Execute Query Preview
                    </button>
                    <button className="analyze-btn" onClick={handleSqlAnalyze} disabled={loading}>
                      <Brain size={18} /> {loading ? "AI Analyzing..." : "Analyze Query Result with AI"}
                    </button>
                  </div>
                </div>

                {/* PREVIEW RESULTS */}
                {sqlPreviewData.length > 0 && (
                  <div style={{ marginTop: "16px" }}>
                    <div style={{ fontSize: "13px", color: "#64748b", marginBottom: "6px" }}>
                      Previewing {sqlPreviewData.length} records:
                    </div>
                    <div className="mongo-preview">
                      <table className="mongo-table">
                        <thead>
                          <tr>
                            {sqlPreviewCols.map((col) => (
                              <th key={col}>{col}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {sqlPreviewData.slice(0, 10).map((row, idx) => (
                            <tr key={idx}>
                              {sqlPreviewCols.map((col) => (
                                <td key={col}>{String(row[col] ?? "")}</td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>
        )}

        {/* GITHUB REPOSITORY INGESTION STUDIO */}
        {activeSource === "github" && (
          <section className="source-panel">
            <div className="source-panel-header">
              <div>
                <div className="source-panel-title">
                  <GitBranch size={22} style={{ color: "#4f46e5" }} />
                  Git & GitHub Repository Ingestion Studio
                </div>
                <div className="source-panel-description">
                  Connect public or private GitHub repositories to discover tabular datasets (.csv, .xlsx, .json), convert commit activities into structured analytics data, or ingest direct raw Git files.
                </div>
              </div>
              <button
                className="close-source-btn"
                onClick={() => {
                  setActiveSource("");
                  setGitError("");
                  setGitSuccess("");
                }}
              >
                Close
              </button>
            </div>

            {/* SUB-TABS */}
            <div className="git-tab-bar">
              <button
                type="button"
                className={`git-tab-btn ${gitActiveTab === "files" ? "active" : ""}`}
                onClick={() => setGitActiveTab("files")}
              >
                <FolderGit2 size={15} />
                Browse Repository Data Files
              </button>
              <button
                type="button"
                className={`git-tab-btn ${gitActiveTab === "activity" ? "active" : ""}`}
                onClick={() => setGitActiveTab("activity")}
              >
                <GitCommit size={15} />
                Ingest Commit History & Dev Analytics
              </button>
              <button
                type="button"
                className={`git-tab-btn ${gitActiveTab === "raw" ? "active" : ""}`}
                onClick={() => setGitActiveTab("raw")}
              >
                <FileSpreadsheet size={15} />
                Direct Raw Git URL
              </button>
            </div>

            {/* TAB 1: BROWSE REPOSITORY FILES */}
            {gitActiveTab === "files" && (
              <div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "12px", marginBottom: "14px" }}>
                  <div>
                    <label className="sql-label">Repository (owner/repo or URL)</label>
                    <input
                      type="text"
                      className="sql-input"
                      placeholder="e.g. owner/repo or https://github.com/owner/repo"
                      value={gitRepoUrl}
                      onChange={(e) => setGitRepoUrl(e.target.value)}
                    />
                  </div>
                  <div>
                    <label className="sql-label">Branch / Ref (optional)</label>
                    <input
                      type="text"
                      className="sql-input"
                      placeholder="e.g. main or master"
                      value={gitBranch}
                      onChange={(e) => setGitBranch(e.target.value)}
                    />
                  </div>
                  <div>
                    <label className="sql-label">Personal Access Token (optional)</label>
                    <input
                      type="password"
                      className="sql-input"
                      placeholder="ghp_... for private repos"
                      value={gitToken}
                      onChange={(e) => setGitToken(e.target.value)}
                    />
                  </div>
                </div>

                <div style={{ display: "flex", gap: "10px", alignItems: "center", marginBottom: "14px" }}>
                  <button
                    type="button"
                    className="generate-btn"
                    onClick={() => handleScanGitRepo()}
                    disabled={gitScanning || gitAnalyzing}
                    style={{ margin: 0, padding: "10px 20px" }}
                  >
                    <RefreshCw size={15} className={gitScanning ? "spin" : ""} />
                    {gitScanning ? "Scanning Repository..." : "Scan Repository for Datasets"}
                  </button>
                </div>

                {/* DISCOVERED FILES RESULTS */}
                {gitScanResult && (
                  <div style={{ marginTop: "16px" }}>
                    <div style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      padding: "10px 14px",
                      background: "#f8fafc",
                      borderRadius: "8px",
                      border: "1px solid #e2e8f0",
                      fontSize: "13px",
                      color: "#334155",
                      fontWeight: "600"
                    }}>
                      <span>
                        Found {gitScanResult.totalFilesFound} tabular file(s) in{" "}
                        <span style={{ color: "#4f46e5" }}>{gitScanResult.owner}/{gitScanResult.repo}</span> ({gitScanResult.branch} branch)
                      </span>
                    </div>

                    {gitScanResult.dataFiles?.length === 0 ? (
                      <div className="source-info" style={{ marginTop: "10px" }}>
                        No supported dataset files (.csv, .xlsx, .json) found in the root or top folders. Try checking a different branch or using direct Raw URL.
                      </div>
                    ) : (
                      <div className="git-file-table-wrap">
                        <table className="git-file-table">
                          <thead>
                            <tr>
                              <th style={{ width: "90px" }}>Type</th>
                              <th>File Name</th>
                              <th>Path</th>
                              <th style={{ width: "100px" }}>Size</th>
                              <th style={{ width: "160px", textAlign: "right" }}>Action</th>
                            </tr>
                          </thead>
                          <tbody>
                            {gitScanResult.dataFiles.map((f, idx) => {
                              const ext = (f.name || "").split(".").pop().toLowerCase();
                              const badgeClass = ext === "xlsx" || ext === "xls"
                                ? "git-badge-xlsx"
                                : ext === "json"
                                ? "git-badge-json"
                                : "git-badge-csv";

                              return (
                                <tr key={`${f.path}-${idx}`}>
                                  <td>
                                    <span className={`git-badge ${badgeClass}`}>
                                      {ext.toUpperCase()}
                                    </span>
                                  </td>
                                  <td style={{ fontWeight: "600", color: "#0f172a" }}>
                                    {f.name}
                                  </td>
                                  <td style={{ color: "#64748b", fontFamily: "monospace", fontSize: "12px" }}>
                                    {f.path}
                                  </td>
                                  <td style={{ color: "#64748b" }}>
                                    {formatFileSize(f.size)}
                                  </td>
                                  <td style={{ textAlign: "right" }}>
                                    <button
                                      type="button"
                                      className="git-action-btn"
                                      onClick={() => handleAnalyzeGitFile(f.downloadUrl, f.name)}
                                      disabled={gitAnalyzing || loading}
                                    >
                                      <Play size={13} />
                                      {gitAnalyzing ? "Ingesting..." : "Ingest & Analyze"}
                                    </button>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* TAB 2: COMMIT ACTIVITY ANALYTICS */}
            {gitActiveTab === "activity" && (
              <div>
                <div style={{
                  padding: "12px 16px",
                  background: "#f0fdf4",
                  border: "1px solid #bbf7d0",
                  borderRadius: "8px",
                  fontSize: "13px",
                  color: "#166534",
                  marginBottom: "16px",
                  lineHeight: "1.5"
                }}>
                  💡 <strong>Commit Analytics Engine:</strong> Ingest the recent commit history of any repository. DataLyze will construct a structured tabular dataset containing <code>commit_sha, author, email, date, message, comment_count</code> and automatically visualize commit trends, active contributors, and development velocity!
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: "12px", marginBottom: "14px" }}>
                  <div>
                    <label className="sql-label">Repository (owner/repo or URL)</label>
                    <input
                      type="text"
                      className="sql-input"
                      placeholder="e.g. owner/repo or https://github.com/owner/repo"
                      value={gitRepoUrl}
                      onChange={(e) => setGitRepoUrl(e.target.value)}
                    />
                  </div>
                  <div>
                    <label className="sql-label">Personal Access Token (optional)</label>
                    <input
                      type="password"
                      className="sql-input"
                      placeholder="ghp_... for private repos or higher rate limits"
                      value={gitToken}
                      onChange={(e) => setGitToken(e.target.value)}
                    />
                  </div>
                </div>

                <button
                  type="button"
                  className="generate-btn"
                  onClick={handleAnalyzeGitActivity}
                  disabled={gitAnalyzing || loading}
                  style={{ margin: 0, padding: "10px 22px" }}
                >
                  <GitCommit size={15} />
                  {gitAnalyzing ? "Fetching & Analyzing Commits..." : "Ingest Commit Activity Dataset"}
                </button>
              </div>
            )}

            {/* TAB 3: DIRECT RAW URL */}
            {gitActiveTab === "raw" && (
              <div>
                <div style={{
                  padding: "12px 16px",
                  background: "#eff6ff",
                  border: "1px solid #bfdbfe",
                  borderRadius: "8px",
                  fontSize: "13px",
                  color: "#1e40af",
                  marginBottom: "16px",
                  lineHeight: "1.5"
                }}>
                  🔗 <strong>Direct Raw Git Ingestion:</strong> Paste any direct raw URL from GitHub (raw.githubusercontent.com), GitLab, or GitHub Gist pointing to a CSV, Excel, or JSON dataset.
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: "12px", marginBottom: "14px" }}>
                  <div style={{ gridColumn: "1 / -1" }}>
                    <label className="sql-label">Raw Data File URL</label>
                    <input
                      type="text"
                      className="sql-input"
                      placeholder="e.g. https://raw.githubusercontent.com/owner/repo/branch/data.csv"
                      value={gitRawUrl}
                      onChange={(e) => setGitRawUrl(e.target.value)}
                    />
                  </div>
                  <div>
                    <label className="sql-label">Personal Access Token (optional)</label>
                    <input
                      type="password"
                      className="sql-input"
                      placeholder="ghp_... (if raw URL requires authentication)"
                      value={gitToken}
                      onChange={(e) => setGitToken(e.target.value)}
                    />
                  </div>
                </div>

                <button
                  type="button"
                  className="generate-btn"
                  onClick={handleAnalyzeGitRaw}
                  disabled={gitAnalyzing || loading}
                  style={{ margin: 0, padding: "10px 22px" }}
                >
                  <Play size={15} />
                  {gitAnalyzing ? "Downloading & Analyzing..." : "Ingest & Analyze Raw URL"}
                </button>
              </div>
            )}

            {/* NOTIFICATION MESSAGES */}
            {gitError && (
              <div className="error-message" style={{ marginTop: "14px" }}>
                <AlertTriangle size={16} />
                <span>{gitError}</span>
              </div>
            )}

            {gitSuccess && (
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "8px",
                  padding: "10px 14px",
                  background: "#f0fdf4",
                  border: "1px solid #86efac",
                  color: "#166534",
                  borderRadius: "8px",
                  fontSize: "13px",
                  marginTop: "14px",
                  fontWeight: "500",
                }}
              >
                <CheckCircle size={16} />
                <span>{gitSuccess}</span>
              </div>
            )}
          </section>
        )}

        {/* AI PROMPT & DATASET GENERATOR STUDIO */}
        {activeSource === "prompt" && (() => {
          const previewData = resolveDynamicPreview(promptText, aiGenRowCount);

          return (
            <section className="source-panel">
              {/* Header */}
              <div className="source-panel-header">
                <div>
                  <div className="source-panel-title" style={{ display: "flex", alignItems: "center", gap: "9px" }}>
                    <Sparkles size={22} style={{ color: "#4f46e5" }} />
                    <span>AI Dataset Generator & Studio</span>
                    <span className="source-badge source-badge-prompt" style={{ fontSize: "11px", fontWeight: "700" }}>
                      Gemini Flash
                    </span>
                  </div>
                  <div className="source-panel-description">
                    Synthesize multi-column tabular datasets on demand. Use natural language scenario prompts, real-time autocomplete, live scenario modifiers, and inspect estimated telemetry, schema definitions, and sample records before generating.
                  </div>
                </div>
                <button
                  type="button"
                  className="close-source-btn"
                  onClick={() => {
                    setActiveSource("");
                    setPromptError("");
                  }}
                >
                  Close
                </button>
              </div>

              <div className="ai-gen-container">
                {/* 1. CUSTOM SCENARIO PROMPT & ROW VOLUME */}
                <div>
                  <div className="ai-gen-section-header">
                    <div className="ai-gen-section-title">
                      <Sparkles size={16} style={{ color: "#7c3aed" }} />
                      <span>1. Custom Scenario Prompt & Row Volume</span>
                    </div>
                    {/* Target Row Count Selector */}
                    <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                      <span style={{ fontSize: "11.5px", fontWeight: "600", color: "#64748b" }}>Cohort Size:</span>
                      <div className="ai-gen-rows-selector">
                        {[25, 50, 100, 250].map((count) => (
                          <button
                            key={count}
                            type="button"
                            className={`ai-gen-row-pill ${aiGenRowCount === count ? "active" : ""}`}
                            onClick={() => setAiGenRowCount(count)}
                          >
                            {count} rows
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div className="ai-gen-composer-container">
                    <textarea
                      className="ai-gen-textarea-input"
                      rows={3}
                      value={promptText}
                      onChange={(e) => handlePromptChange(e.target.value)}
                      onKeyDown={handlePromptKeyDown}
                      placeholder="Describe any business or analytical scenario (e.g. Hospital patient admissions across departments with wait times, treatment cost...)"
                    />

                    {/* Autocomplete Dropdown */}
                    {isAutocompleteOpen && autocompleteMatches.length > 0 && (
                      <div className="ai-gen-autocomplete-dropdown">
                        <div className="ai-gen-ac-header">
                          <span>Suggested Completions ({autocompleteMatches.length})</span>
                          <span>Press ↑/↓ to navigate, Enter to apply, Esc to close</span>
                        </div>
                        {autocompleteMatches.map((item, idx) => (
                          <div
                            key={idx}
                            className={`ai-gen-ac-item ${autocompleteIndex === idx ? "active" : ""}`}
                            onClick={() => handleSelectAutocomplete(item)}
                          >
                            <span style={{ fontSize: "16px" }}>{item.icon}</span>
                            <div style={{ flex: 1 }}>
                              <div style={{ display: "flex", alignItems: "center", gap: "6px", marginBottom: "3px" }}>
                                <span className="ai-gen-ac-badge">{item.category}</span>
                                <span style={{ fontSize: "11px", fontWeight: "700", color: "#4f46e5" }}>keyword: "{item.match}"</span>
                              </div>
                              <div className="ai-gen-ac-text">{item.text}</div>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}

                    <div className="ai-gen-composer-bottom">
                      <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
                        <span>💡 Tip: Press <kbd style={{ padding: "1px 5px", fontSize: "11px", background: "#f1f5f9", border: "1px solid #cbd5e1", borderRadius: "4px", color: "#334155" }}>Enter</kbd> to Generate & Analyze, <kbd style={{ padding: "1px 5px", fontSize: "11px", background: "#f1f5f9", border: "1px solid #cbd5e1", borderRadius: "4px", color: "#334155" }}>Shift + Enter</kbd> for new line.</span>
                        {promptText && (
                          <button
                            type="button"
                            onClick={() => {
                              setPromptText("");
                              setIsAutocompleteOpen(false);
                            }}
                            style={{
                              background: "none",
                              border: "none",
                              color: "#dc2626",
                              fontSize: "11.5px",
                              cursor: "pointer",
                              fontWeight: "600",
                              padding: 0
                            }}
                          >
                            Clear Text
                          </button>
                        )}
                      </div>
                      <span>{promptText.length} characters</span>
                    </div>
                  </div>

                  {/* 3. LIVE PROMPT MODIFIER CHIPS */}
                  <div style={{ marginTop: "10px" }}>
                    <div style={{ fontSize: "11.5px", fontWeight: "700", color: "#64748b", marginBottom: "6px" }}>
                      Live Scenario Modifiers (Click chip to enrich prompt parameters):
                    </div>
                    <div className="ai-gen-modifiers-row">
                      {PROMPT_SUGGESTION_CHIPS.map((chip, idx) => (
                        <button
                          key={idx}
                          type="button"
                          className="ai-gen-modifier-chip"
                          onClick={() => handleApplyModifier(chip)}
                          title="Click to append to your prompt"
                        >
                          <Plus size={12} style={{ color: "#3b82f6" }} />
                          <span>{chip.label.replace("+ ", "")}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                {/* 2. ESTIMATED DATASET PREVIEW (TELEMETRY KPI BAR) */}
                <div>
                  <div className="ai-gen-section-header" style={{ marginBottom: "8px" }}>
                    <div className="ai-gen-section-title">
                      <TrendingUp size={16} style={{ color: "#059669" }} />
                      <span>2. Estimated Dataset Telemetry</span>
                    </div>
                    <span style={{ fontSize: "11.5px", color: "#64748b" }}>
                      Active Profile: <strong style={{ color: "#0f172a" }}>{previewData.title}</strong>
                    </span>
                  </div>

                  <div className="ai-gen-telemetry-grid">
                    <div className="ai-gen-telemetry-card">
                      <div className="ai-gen-telemetry-icon-box" style={{ background: "#eef2ff", color: "#4f46e5" }}>
                        <Table size={20} />
                      </div>
                      <div>
                        <div className="ai-gen-telemetry-label">Estimated Rows</div>
                        <div className="ai-gen-telemetry-val">{previewData.estimatedRows} Records</div>
                        <div className="ai-gen-telemetry-sub">Configured generation target</div>
                      </div>
                    </div>

                    <div className="ai-gen-telemetry-card">
                      <div className="ai-gen-telemetry-icon-box" style={{ background: "#ecfdf5", color: "#059669" }}>
                        <Grid size={20} />
                      </div>
                      <div>
                        <div className="ai-gen-telemetry-label">Estimated Columns</div>
                        <div className="ai-gen-telemetry-val">{previewData.estimatedCols} Attributes</div>
                        <div className="ai-gen-telemetry-sub">Multi-type structured schema</div>
                      </div>
                    </div>

                    <div className="ai-gen-telemetry-card">
                      <div className="ai-gen-telemetry-icon-box" style={{ background: "#f0f9ff", color: "#0284c7" }}>
                        <Database size={20} />
                      </div>
                      <div>
                        <div className="ai-gen-telemetry-label">Est. Memory Size</div>
                        <div className="ai-gen-telemetry-val">~{previewData.estimatedSizeKb} KB</div>
                        <div className="ai-gen-telemetry-sub">In-Memory DataFrame payload</div>
                      </div>
                    </div>

                    <div className="ai-gen-telemetry-card">
                      <div className="ai-gen-telemetry-icon-box" style={{ background: "#fef3c7", color: "#d97706" }}>
                        <Zap size={20} />
                      </div>
                      <div>
                        <div className="ai-gen-telemetry-label">Est. AI Latency</div>
                        <div className="ai-gen-telemetry-val">{previewData.estimatedLatency}</div>
                        <div className="ai-gen-telemetry-sub">Gemini Flash AI Synthesis</div>
                      </div>
                    </div>
                  </div>
                </div>

                {/* 5. PRE-GENERATION TABBED PREVIEW STATION (Sample Records, Column Preview, Schema Preview) */}
                <div className="ai-gen-preview-station">
                  <div className="ai-gen-preview-header">
                    <div className="ai-gen-tabs-list">
                      <button
                        type="button"
                        className={`ai-gen-tab-btn ${aiGenActiveTab === "sample" ? "active" : ""}`}
                        onClick={() => setAiGenActiveTab("sample")}
                      >
                        <Table size={15} />
                        <span>3. Sample Records Preview (4 Rows)</span>
                      </button>
                      <button
                        type="button"
                        className={`ai-gen-tab-btn ${aiGenActiveTab === "columns" ? "active" : ""}`}
                        onClick={() => setAiGenActiveTab("columns")}
                      >
                        <Grid size={15} />
                        <span>Column Preview ({previewData.columns.length})</span>
                      </button>
                      <button
                        type="button"
                        className={`ai-gen-tab-btn ${aiGenActiveTab === "schema" ? "active" : ""}`}
                        onClick={() => setAiGenActiveTab("schema")}
                      >
                        <Layers size={15} />
                        <span>4. Generated Schema Preview</span>
                      </button>
                    </div>
                    <span style={{ fontSize: "11px", fontWeight: "700", color: "#475569", background: "#f1f5f9", padding: "3px 10px", borderRadius: "12px" }}>
                      Pre-Generation Preview
                    </span>
                  </div>

                  <div className="ai-gen-preview-body">
                    {/* TAB 1: SAMPLE RECORDS PREVIEW */}
                    {aiGenActiveTab === "sample" && (
                      <div>
                        <div className="ai-gen-sample-notice">
                          <Sparkles size={16} style={{ flexShrink: 0 }} />
                          <span>
                            <strong>Pre-Generation Sample:</strong> Previewing realistic synthesized records conforming to your scenario specification. Click <strong>Generate & Analyze with AI</strong> to synthesize the full cohort of {previewData.estimatedRows} rows and immediately trigger DataLyze automated profiling.
                          </span>
                        </div>
                        <div className="ai-gen-table-scroll">
                          <table className="ai-gen-sample-table">
                            <thead>
                              <tr>
                                {previewData.columns.map((col) => (
                                  <th key={col.name}>
                                    <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                                      <span style={{ opacity: 0.7 }}>{col.typeIcon}</span>
                                      <span>{col.name}</span>
                                    </div>
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody>
                              {previewData.sampleRows.map((row, rIdx) => (
                                <tr key={rIdx}>
                                  {previewData.columns.map((col) => {
                                    const val = row[col.name];
                                    let rendered = val !== undefined ? String(val) : "—";
                                    return (
                                      <td key={col.name}>
                                        {col.role === "Key" ? (
                                          <span style={{ fontFamily: "monospace", fontWeight: "700", color: "#4f46e5" }}>{rendered}</span>
                                        ) : col.type === "boolean" ? (
                                          <span style={{
                                            padding: "2px 7px",
                                            borderRadius: "10px",
                                            fontSize: "11px",
                                            fontWeight: "700",
                                            background: Number(val) === 1 ? "#fee2e2" : "#dcfce7",
                                            color: Number(val) === 1 ? "#991b1b" : "#166534"
                                          }}>
                                            {Number(val) === 1 ? "1 (Flagged / True)" : "0 (False)"}
                                          </span>
                                        ) : (
                                          <span>{rendered}</span>
                                        )}
                                      </td>
                                    );
                                  })}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    {/* TAB 2: COLUMN PREVIEW */}
                    {aiGenActiveTab === "columns" && (
                      <div>
                        <div style={{ fontSize: "12px", color: "#64748b", marginBottom: "12px" }}>
                          Showing {previewData.columns.length} structured attributes with data types, analytical roles, and expected domains:
                        </div>
                        <div className="ai-gen-columns-grid">
                          {previewData.columns.map((col) => {
                            const isMetric = col.role === "Metric" || col.type === "integer" || col.type === "float";
                            const isKey = col.role === "Key";
                            const isTemporal = col.role === "Temporal" || col.type === "date";
                            const isTarget = col.role === "Target" || col.type === "boolean";
                            const bg = isKey ? "#ede9fe" : isMetric ? "#ecfdf5" : isTemporal ? "#fef3c7" : isTarget ? "#fee2e2" : "#f1f5f9";
                            const color = isKey ? "#6d28d9" : isMetric ? "#065f46" : isTemporal ? "#92400e" : isTarget ? "#991b1b" : "#334155";

                            return (
                              <div key={col.name} className="ai-gen-column-card">
                                <div className="ai-gen-col-top">
                                  <span className="ai-gen-col-name">{col.name}</span>
                                  <span className="ai-gen-col-type-tag" style={{ background: bg, color: color }}>
                                    <span>{col.typeIcon}</span>
                                    <span>{col.type}</span>
                                  </span>
                                </div>
                                <div className="ai-gen-col-role">Role: <strong>{col.role}</strong></div>
                                <div className="ai-gen-col-domain">{col.domain}</div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {/* TAB 3: GENERATED SCHEMA PREVIEW */}
                    {aiGenActiveTab === "schema" && (
                      <div>
                        <div style={{ fontSize: "12px", color: "#64748b", marginBottom: "12px" }}>
                          Database schema and DataFrame types synthesized by Gemini AI:
                        </div>
                        <div className="ai-gen-table-scroll">
                          <table className="ai-gen-schema-table">
                            <thead>
                              <tr>
                                <th>Field Name</th>
                                <th>SQL Data Type</th>
                                <th>Pandas / Arrow</th>
                                <th>Role</th>
                                <th>Integrity Constraints</th>
                                <th>Technical Description</th>
                              </tr>
                            </thead>
                            <tbody>
                              {previewData.schema.map((item) => (
                                <tr key={item.field}>
                                  <td style={{ fontWeight: "700", fontFamily: "monospace", color: "#0f172a" }}>
                                    {item.field}
                                  </td>
                                  <td>
                                    <span className="ai-gen-code-badge">{item.sql}</span>
                                  </td>
                                  <td>
                                    <span className="ai-gen-code-badge" style={{ background: "#f8fafc", color: "#475569" }}>{item.pandas}</span>
                                  </td>
                                  <td style={{ fontWeight: "600", color: "#334155" }}>
                                    {item.role}
                                  </td>
                                  <td>
                                    <span className="ai-gen-constraint-tag">{item.constraints}</span>
                                  </td>
                                  <td style={{ color: "#64748b" }}>
                                    {item.notes}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                {/* 6. ERROR & ACTION BAR */}
                {promptError && (
                  <div
                    className="error"
                    style={{
                      margin: "6px 0 12px",
                      borderRadius: "10px",
                      background: promptQuotaExhausted ? "#fffbeb" : "#fef2f2",
                      border: promptQuotaExhausted ? "1.5px solid #f59e0b" : "1.5px solid #ef4444",
                      color: promptQuotaExhausted ? "#92400e" : "#b91c1c",
                      padding: "14px 18px",
                      boxShadow: "0 2px 8px rgba(0, 0, 0, 0.05)",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "flex-start", gap: "10px" }}>
                      <AlertTriangle size={20} style={{ color: promptQuotaExhausted ? "#d97706" : "#dc2626", flexShrink: 0, marginTop: "2px" }} />
                      <div style={{ flex: 1 }}>
                        <div style={{ fontWeight: "700", fontSize: "13.5px", marginBottom: "4px" }}>
                          {promptQuotaExhausted ? "API Rate Limit Exceeded" : "Generation Error"}
                        </div>
                        <div style={{ fontSize: "13px", lineHeight: "1.5" }}>
                          {promptError}
                        </div>

                        {/* Repeated 429 Alternative Ingestion Channels */}
                        {promptQuotaExhausted && (
                          <div style={{ marginTop: "12px", paddingTop: "10px", borderTop: "1px dashed #fde68a" }}>
                            <div style={{ fontSize: "12px", fontWeight: "700", color: "#78350f", marginBottom: "8px" }}>
                              Suggested Alternatives while waiting for Gemini API quota reset:
                            </div>
                            <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
                              <button
                                type="button"
                                onClick={() => setActiveSource("csv")}
                                style={{
                                  display: "inline-flex",
                                  alignItems: "center",
                                  gap: "5px",
                                  background: "#ffffff",
                                  border: "1px solid #d97706",
                                  color: "#92400e",
                                  padding: "5px 12px",
                                  borderRadius: "6px",
                                  fontSize: "12px",
                                  fontWeight: "600",
                                  cursor: "pointer",
                                  boxShadow: "0 1px 2px rgba(0,0,0,0.05)"
                                }}
                              >
                                <Upload size={13} />
                                Upload CSV / Excel File
                              </button>

                              <button
                                type="button"
                                onClick={() => setActiveSource("mongo")}
                                style={{
                                  display: "inline-flex",
                                  alignItems: "center",
                                  gap: "5px",
                                  background: "#ffffff",
                                  border: "1px solid #d97706",
                                  color: "#92400e",
                                  padding: "5px 12px",
                                  borderRadius: "6px",
                                  fontSize: "12px",
                                  fontWeight: "600",
                                  cursor: "pointer",
                                  boxShadow: "0 1px 2px rgba(0,0,0,0.05)"
                                }}
                              >
                                <Database size={13} />
                                Connect to MongoDB
                              </button>

                              <button
                                type="button"
                                onClick={() => setActiveSource("sql")}
                                style={{
                                  display: "inline-flex",
                                  alignItems: "center",
                                  gap: "5px",
                                  background: "#ffffff",
                                  border: "1px solid #d97706",
                                  color: "#92400e",
                                  padding: "5px 12px",
                                  borderRadius: "6px",
                                  fontSize: "12px",
                                  fontWeight: "600",
                                  cursor: "pointer",
                                  boxShadow: "0 1px 2px rgba(0,0,0,0.05)"
                                }}
                              >
                                <Server size={13} />
                                Use SQL Studio
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                )}

                <div className="ai-gen-action-bar">
                  <button
                    type="button"
                    className="analyze-btn"
                    onClick={() => handleGenerateFromPrompt()}
                    disabled={promptLoading || loading || !promptText.trim()}
                    style={{ margin: 0, padding: "12px 24px", fontSize: "14px" }}
                  >
                    {promptLoading ? (
                      <>
                        <RefreshCw size={18} style={{ animation: "spin 1s linear infinite" }} />
                        <span>AI Synthesizing {previewData.estimatedRows} Records...</span>
                      </>
                    ) : (
                      <>
                        <Zap size={18} />
                        <span>Generate {previewData.estimatedRows} Records & Analyze with AI</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            </section>
          );
        })()}

        {activeSource === "ml" && (
          <MLStudio activeDataset={uploadedDatasets[activeDatasetIndex] || null} />
        )}

        {activeSource === "dl" && (
          <DLStudio activeDataset={uploadedDatasets[activeDatasetIndex] || null} />
        )}

        {activeSource === "llm" && (
          <LLMStudio
            activeDataset={uploadedDatasets[activeDatasetIndex] || null}
            activeChart={{ chartType: selectedChartType, xColumn, yColumn }}
          />
        )}

        {activeSource === "nl2sql" && <SQLCopilotStudio />}

        {activeSource === "rag" && <DocumentIntelligenceStudio />}

        {activeSource === "agents" && (
          <AgentsStudio activeDataset={uploadedDatasets[activeDatasetIndex] || null} />
        )}

        {activeSource === "research" && (
          <ResearchStudio activeDataset={uploadedDatasets[activeDatasetIndex] || null} />
        )}

        {/* ==================================================
            COLLAPSIBLE GENERATED DATASET SUBSECTION
        ================================================== */}
        {generatedDataset && (
          <section id="generated-dataset-section" className="dataset-overview-header-card generated-dataset-card">
            {/* Header: Title, Badges, Collapse/Expand Toggle */}
            <div
              className="overview-header-top"
              style={{ cursor: "pointer", userSelect: "none" }}
              onClick={() => setIsGeneratedDatasetCollapsed(!isGeneratedDatasetCollapsed)}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
                <span style={{ fontSize: "20px" }}>📄</span>
                <span style={{ fontSize: "18px", fontWeight: "800", color: "#0f172a" }}>Generated Dataset</span>
                <span className="source-badge source-badge-prompt" style={{ display: "inline-flex", alignItems: "center", gap: "5px" }}>
                  <span>✨</span>
                  <span>AI Generated</span>
                </span>
                <span style={{ fontSize: "12px", background: "#f1f5f9", padding: "3px 10px", borderRadius: "12px", color: "#475569", fontWeight: "600" }}>
                  {generatedDataset.rows} rows · {generatedDataset.columnsCount} columns
                </span>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                <button
                  type="button"
                  className="close-source-btn"
                  style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "12px", fontWeight: "600", padding: "6px 12px" }}
                  onClick={(e) => {
                    e.stopPropagation();
                    setIsGeneratedDatasetCollapsed(!isGeneratedDatasetCollapsed);
                  }}
                  title={isGeneratedDatasetCollapsed ? "Expand dataset preview" : "Collapse dataset preview"}
                >
                  {isGeneratedDatasetCollapsed ? (
                    <>
                      <span>Expand</span>
                      <ChevronDown size={15} />
                    </>
                  ) : (
                    <>
                      <span>Collapse</span>
                      <ChevronUp size={15} />
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Collapsible Body */}
            {!isGeneratedDatasetCollapsed && (
              <div style={{ marginTop: "16px" }}>
                {/* 1. Success Message */}
                <div
                  className="success-message"
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: "9px",
                    background: "#ecfdf5",
                    border: "1px solid #a7f3d0",
                    color: "#065f46",
                    padding: "12px 16px",
                    borderRadius: "10px",
                    fontSize: "13.5px",
                    fontWeight: "600",
                    marginBottom: "16px"
                  }}
                >
                  <CheckCircle size={18} style={{ color: "#059669", flexShrink: 0 }} />
                  <span>✓ Successfully generated {generatedDataset.rows} synthetic records conforming to your prompt specification.</span>
                </div>

                {/* 2. Metadata Grid (Dataset name, Source, Rows, Columns, Timestamp) */}
                <div className="overview-meta-grid" style={{ marginBottom: "18px" }}>
                  <div className="overview-meta-item">
                    <span className="overview-meta-label">DATASET NAME</span>
                    <span className="overview-meta-val" title={generatedDataset.datasetName} style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                      <FileSpreadsheet size={16} style={{ color: "#4f46e5", flexShrink: 0 }} />
                      {generatedDataset.datasetName}
                    </span>
                    <span className="overview-meta-sub" title={generatedDataset.promptUsed}>
                      {generatedDataset.promptUsed}
                    </span>
                  </div>

                  <div className="overview-meta-item">
                    <span className="overview-meta-label">SOURCE</span>
                    <span className="overview-meta-val" style={{ color: "#7c3aed" }}>
                      ✨ AI Generated
                    </span>
                    <span className="overview-meta-sub">Synthesized via Gemini AI</span>
                  </div>

                  <div className="overview-meta-item">
                    <span className="overview-meta-label">NUMBER OF ROWS</span>
                    <span className="overview-meta-val" style={{ color: "#059669" }}>
                      {generatedDataset.rows} rows
                    </span>
                    <span className="overview-meta-sub">Full tabular records</span>
                  </div>

                  <div className="overview-meta-item">
                    <span className="overview-meta-label">NUMBER OF COLUMNS</span>
                    <span className="overview-meta-val" style={{ color: "#0284c7" }}>
                      {generatedDataset.columnsCount} columns
                    </span>
                    <span className="overview-meta-sub">Numeric & Categorical</span>
                  </div>

                  <div className="overview-meta-item">
                    <span className="overview-meta-label">GENERATION TIMESTAMP</span>
                    <span className="overview-meta-val" style={{ color: "#475569", fontSize: "13px" }}>
                      {generatedDataset.timestamp}
                    </span>
                    <span className="overview-meta-sub">Live generation</span>
                  </div>
                </div>

                {/* 3. Scrollable Preview Table (First 10-20 rows) */}
                <div style={{ marginBottom: "18px" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px", flexWrap: "wrap", gap: "6px" }}>
                    <div style={{ fontSize: "13px", fontWeight: "700", color: "#334155", display: "flex", alignItems: "center", gap: "6px" }}>
                      <Table size={15} style={{ color: "#4f46e5" }} />
                      <span>Dataset Preview (Showing first {generatedDataset.previewRows?.length || 0} of {generatedDataset.rows} rows):</span>
                    </div>
                    <span style={{ fontSize: "12px", color: "#64748b" }}>
                      Scroll horizontally and vertically to inspect columns
                    </span>
                  </div>

                  <div
                    className="generated-dataset-table-container"
                    style={{
                      overflowX: "auto",
                      overflowY: "auto",
                      maxHeight: "320px",
                      border: "1px solid #e2e8f0",
                      borderRadius: "10px",
                      background: "#ffffff"
                    }}
                  >
                    <table className="mongo-table" style={{ margin: 0, minWidth: "100%" }}>
                      <thead>
                        <tr>
                          <th style={{ width: "45px", textAlign: "center", background: "#f8fafc", color: "#64748b", fontWeight: "700" }}>#</th>
                          {generatedDataset.columns.map((col, cIdx) => (
                            <th key={cIdx} style={{ background: "#f8fafc", color: "#1e293b", fontWeight: "700" }}>
                              {col}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {generatedDataset.previewRows.map((row, rIdx) => (
                          <tr key={rIdx} style={{ background: rIdx % 2 === 1 ? "#f8fafc" : "#ffffff" }}>
                            <td style={{ textAlign: "center", color: "#94a3b8", fontSize: "11px", fontWeight: "600" }}>
                              {rIdx + 1}
                            </td>
                            {generatedDataset.columns.map((col, cIdx) => (
                              <td key={cIdx} style={{ color: "#334155" }}>
                                {row[col] !== undefined && row[col] !== null ? String(row[col]) : "-"}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* 4. Action Buttons */}
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "flex-start",
                    flexWrap: "wrap",
                    gap: "12px",
                    paddingTop: "14px",
                    borderTop: "1px solid #f1f5f9"
                  }}
                >
                  <button
                    type="button"
                    className="analyze-btn"
                    style={{
                      background: "linear-gradient(135deg, #4f46e5 0%, #4338ca 100%)",
                      color: "#ffffff",
                      border: "none",
                      padding: "10px 22px",
                      borderRadius: "8px",
                      fontWeight: "700",
                      fontSize: "14px",
                      display: "flex",
                      alignItems: "center",
                      gap: "8px",
                      cursor: "pointer",
                      boxShadow: "0 4px 12px rgba(79, 70, 229, 0.25)",
                      transition: "all 0.2s"
                    }}
                    onClick={handleAnalyzeGeneratedDataset}
                    disabled={isAnalyzingGenerated}
                  >
                    <Brain size={18} />
                    {isAnalyzingGenerated ? "Analyzing Dataset..." : "Analyze Dataset"}
                  </button>

                  <button
                    type="button"
                    className="clear-all-btn"
                    style={{
                      background: "#ffffff",
                      color: "#1e293b",
                      border: "1px solid #cbd5e1",
                      padding: "10px 18px",
                      borderRadius: "8px",
                      fontWeight: "600",
                      fontSize: "13.5px",
                      display: "flex",
                      alignItems: "center",
                      gap: "7px",
                      cursor: "pointer",
                      transition: "all 0.2s"
                    }}
                    onClick={handleDownloadGeneratedCsv}
                  >
                    <Download size={16} style={{ color: "#059669" }} />
                    Download CSV
                  </button>

                  <button
                    type="button"
                    className="clear-all-btn"
                    style={{
                      background: "#ffffff",
                      color: "#1e293b",
                      border: "1px solid #cbd5e1",
                      padding: "10px 18px",
                      borderRadius: "8px",
                      fontWeight: "600",
                      fontSize: "13.5px",
                      display: "flex",
                      alignItems: "center",
                      gap: "7px",
                      cursor: "pointer",
                      transition: "all 0.2s"
                    }}
                    onClick={handleRegenerateDataset}
                    disabled={promptLoading}
                  >
                    <RefreshCw size={15} style={{ color: "#4f46e5", animation: promptLoading ? "spin 1s linear infinite" : "none" }} />
                    {promptLoading ? "Regenerating..." : "Regenerate Dataset"}
                  </button>
                </div>
              </div>
            )}
          </section>
        )}

        {/* UPLOAD */}
        <section id="dataset-upload" className="upload-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: "10px", marginBottom: "8px" }}>
            <div>
              <div className="upload-title" style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                <Files size={22} style={{ color: "#4f46e5" }} />
                Upload Datasets
              </div>
              <div className="upload-description" style={{ marginBottom: "12px" }}>
                Upload up to <strong>{MAX_UPLOAD_FILES} files</strong> simultaneously (CSV, Excel .xlsx/.xls, JSON, XML). The DataLyze Agent profiles each dataset, detects anomalies, and generates optimal visualizations.
              </div>
            </div>
            <span className="dropzone-badge">
              <Sparkles size={13} /> Batch Processing (Max {MAX_UPLOAD_FILES} files)
            </span>
          </div>

          {/* Hidden File Input */}
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".csv,.xlsx,.xls,.json,.xml"
            style={{ display: "none" }}
            onChange={(e) => {
              handleFileSelection(e.target.files);
              e.target.value = "";
            }}
          />

          {/* Drag & Drop Zone */}
          <div
            className={`upload-dropzone ${isDragging ? "drag-active" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              handleFileSelection(e.dataTransfer.files);
            }}
            onClick={() => fileInputRef.current?.click()}
          >
            <div className="dropzone-inner">
              <div className="dropzone-icon-wrap">
                <Upload size={24} />
              </div>
              <div className="dropzone-title">
                {isDragging ? "Drop your files here!" : "Click to browse or drag & drop files here"}
              </div>
              <div className="dropzone-subtitle">
                Support for CSV (.csv), Excel (.xlsx, .xls), JSON (.json), and XML (.xml) — up to {MAX_UPLOAD_FILES} files
              </div>
            </div>
          </div>

          {/* Selected Files Queue */}
          {files.length > 0 && (
            <div className="selected-files-box">
              <div className="selected-files-header">
                <span style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                  <CheckCircle size={15} style={{ color: "#16a34a" }} />
                  Selected Files ({files.length} / {MAX_UPLOAD_FILES}):
                </span>
                <button
                  type="button"
                  className="clear-all-btn"
                  onClick={handleClearFiles}
                  disabled={loading}
                >
                  <Trash2 size={13} /> Clear all
                </button>
              </div>

              <div className="file-chips-grid">
                {files.map((f, idx) => {
                  const ext = f.name.split(".").pop().toLowerCase();
                  return (
                    <div key={`${f.name}-${idx}`} className="file-chip">
                      {ext.includes("xls") || ext === "csv" ? (
                        <FileSpreadsheet size={16} style={{ color: "#059669" }} />
                      ) : (
                        <FileText size={16} style={{ color: "#4f46e5" }} />
                      )}
                      <span className="file-chip-name" title={f.name}>{f.name}</span>
                      <span className="file-chip-size">({formatFileSize(f.size)})</span>
                      {!loading && (
                        <button
                          type="button"
                          className="file-chip-remove"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleRemoveFile(idx);
                          }}
                          title="Remove file"
                        >
                          <X size={14} />
                        </button>
                      )}
                    </div>
                  );
                })}

                {files.length < MAX_UPLOAD_FILES && !loading && (
                  <button
                    type="button"
                    className="add-more-chip"
                    onClick={(e) => {
                      e.stopPropagation();
                      fileInputRef.current?.click();
                    }}
                  >
                    <Plus size={14} /> Add more (max {MAX_UPLOAD_FILES})
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Upload Action Button */}
          <div style={{ display: "flex", gap: "12px", alignItems: "center", flexWrap: "wrap" }}>
            <button
              className="analyze-btn"
              onClick={handleUpload}
              disabled={loading || files.length === 0}
            >
              {loading ? (
                <Brain size={18} />
              ) : (
                <Upload size={18} />
              )}
              {loading
                ? (files.length > 1 ? `AI Agent Analyzing ${files.length} Datasets...` : "AI Agent Analyzing...")
                : (files.length > 1 ? `Upload & Analyze (${files.length} Datasets)` : "Upload & Analyze Dataset")}
            </button>

            {files.length === 0 && (
              <button
                type="button"
                className="compare-toggle-btn"
                onClick={() => fileInputRef.current?.click()}
                style={{ padding: "12px 18px", fontSize: "14px" }}
              >
                <Plus size={16} /> Select Datasets
              </button>
            )}
          </div>

          {error && (
            <div className="error">
              {error}
            </div>
          )}

          {analysis && (
            <div className="success-message">
              <CheckCircle size={18} />
              {uploadedDatasets.length > 1
                ? `${uploadedDatasets.length} datasets uploaded & analyzed successfully! Use the tabs below to switch datasets.`
                : "Dataset analyzed successfully."}
            </div>
          )}
        </section>

        {/* ==================================================
            AI ANALYSIS PROGRESS EXPERIENCE
        ================================================== */}
        {showAnalysisProgress && (
          <section id="analysis-progress-card" className="analysis-progress-card">
            <div className="analysis-progress-header">
              <div className="progress-header-left">
                <div className="progress-header-ai-badge">
                  <Sparkles size={13} />
                  <span>Agentic AI Pipeline</span>
                </div>
                <h3 className="progress-header-title">
                  AI Agent Analyzing Dataset{files?.length > 1 ? `s (${files.length})` : ""}
                </h3>
                <p className="progress-header-sub">
                  Autonomous diagnostic engine executing statistical profiling, outlier detection, and insight synthesis.
                </p>
              </div>

              <div className="progress-header-right">
                <div className="progress-status-badge">
                  <Loader2 size={15} className="animate-spin-fast" style={{ color: "#4f46e5" }} />
                  <span>{analysisStageIndex === 7 ? "Preparing Dashboard..." : "Diagnostics Running..."}</span>
                </div>
                <div className="progress-step-counter">
                  Stage {analysisStageIndex + 1} of {ANALYSIS_STAGES.length}
                </div>
              </div>
            </div>

            {/* HERO SPOTLIGHT BANNER */}
            <div className="analysis-spotlight-card">
              <div className="spotlight-top-row">
                <div className="spotlight-icon-wrap">
                  <CurrentAnalysisIcon size={26} className="spotlight-active-icon" />
                </div>
                <div className="spotlight-details">
                  <div className="spotlight-tags">
                    <span className="spotlight-stage-badge">CURRENT STAGE 0{analysisStageIndex + 1}</span>
                    <span className="spotlight-category-tag">{currentAnalysisStage.badge}</span>
                  </div>
                  <div className="spotlight-stage-title">{currentAnalysisStage.title}</div>
                  <div className="spotlight-stage-desc">{currentAnalysisStage.description}</div>
                </div>
              </div>

              <div className="spotlight-progress-container">
                <div className="spotlight-progress-meta">
                  <span className="progress-meta-label">Overall Analysis Progress</span>
                  <span className="progress-meta-value">{analysisProgressPct}%</span>
                </div>
                <div className="spotlight-progress-track">
                  <div
                    className="spotlight-progress-bar"
                    style={{ width: `${analysisProgressPct}%` }}
                  />
                </div>
              </div>
            </div>

            {/* 8-STAGE TIMELINE GRID */}
            <div className="analysis-stages-grid">
              {ANALYSIS_STAGES.map((stg, idx) => {
                const isCompleted = idx < analysisStageIndex;
                const isActive = idx === analysisStageIndex;
                const isPending = idx > analysisStageIndex;
                const StageIcon = stg.icon;

                return (
                  <div
                    key={stg.title}
                    className={`analysis-stage-card ${isCompleted ? "stage-completed" : ""} ${isActive ? "stage-active" : ""} ${isPending ? "stage-pending" : ""}`}
                  >
                    <div className="stage-card-header">
                      <div className="stage-card-icon-box">
                        {isCompleted ? (
                          <Check size={16} strokeWidth={3} />
                        ) : isActive ? (
                          <StageIcon size={16} className="stage-icon-pulse" />
                        ) : (
                          <StageIcon size={16} />
                        )}
                      </div>
                      <span className="stage-card-step-pill">
                        {isCompleted ? "Done" : isActive ? "Active" : `Step 0${stg.step}`}
                      </span>
                    </div>

                    <div className="stage-card-body">
                      <div className="stage-card-title">{stg.title}</div>
                      <div className="stage-card-badge">{stg.badge}</div>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* FOOTER DIAGNOSTICS TICKER */}
            <div className="analysis-progress-footer">
              <div className="footer-status-stream">
                <Terminal size={14} style={{ color: "#4f46e5" }} />
                <span className="footer-status-text">
                  datalyze-agent://pipeline/{currentAnalysisStage.key} &gt;&gt; {currentAnalysisStage.description}
                </span>
              </div>
              <div className="footer-live-badge">
                <span className="footer-live-dot" />
                <span>Live Agent Execution</span>
              </div>
            </div>
          </section>
        )}

        {/* RESULTS */}
        {analysis && (
          <div id="dashboard-results">

            {/* BATCH DATASET SWITCHER (When 2+ datasets exist) */}
            {/* BATCH DATASET SWITCHER (When 2+ datasets exist) */}
            {/* WORKSPACE DATASET CARDS & SWITCHER */}
            {uploadedDatasets.length > 0 && (
              <div className="dataset-switcher-bar">
                <div className="dataset-switcher-top">
                  <div className="dataset-switcher-title">
                    <Layers size={18} style={{ color: "#4f46e5" }} />
                    <span>Workspace Datasets ({uploadedDatasets.length}):</span>
                    <span className="dataset-active-tag">
                      {viewMode === "combined" ? (
                        <>Scope: <strong>All {uploadedDatasets.length} Datasets (Combined View)</strong></>
                      ) : (
                        <>
                          <span>{getSourceConfig(uploadedDatasets[activeDatasetIndex]).icon}</span>
                          <span>Active: <strong>{uploadedDatasets[activeDatasetIndex]?.displayName || uploadedDatasets[activeDatasetIndex]?.fileName || uploadedDatasets[activeDatasetIndex]?.originalName}</strong></span>
                        </>
                      )}
                    </span>
                  </div>
                  <div style={{ display: "flex", gap: "10px", alignItems: "center", flexWrap: "wrap" }}>
                    <div className="view-layout-toggle">
                      <button
                        type="button"
                        className={`layout-toggle-btn ${datasetCardViewMode === "cards" ? "active" : ""}`}
                        onClick={() => setDatasetCardViewMode("cards")}
                        title="Display as rich cards"
                      >
                        <Grid size={13} />
                        <span>Cards</span>
                      </button>
                      <button
                        type="button"
                        className={`layout-toggle-btn ${datasetCardViewMode === "pills" ? "active" : ""}`}
                        onClick={() => setDatasetCardViewMode("pills")}
                        title="Display as compact pills"
                      >
                        <ListFilter size={13} />
                        <span>Pills</span>
                      </button>
                    </div>

                    {uploadedDatasets.length > 1 && (
                      <button
                        type="button"
                        className="compare-toggle-btn"
                        onClick={() => setShowComparison(!showComparison)}
                      >
                        <BarChart3 size={14} />
                        {showComparison ? "Hide Matrix" : "Compare Matrix"}
                      </button>
                    )}
                  </div>
                </div>

                {/* View Mode Selection: Separately vs Combined (When 2+ datasets) */}
                {uploadedDatasets.length > 1 && (
                  <div className="view-mode-tabs">
                    <button
                      type="button"
                      className={`view-mode-pill ${viewMode === "single" ? "active" : ""}`}
                      onClick={() => setViewMode("single")}
                    >
                      <FileSpreadsheet size={15} />
                      Individual Dataset View (Separately)
                    </button>
                    <button
                      type="button"
                      className={`view-mode-pill ${viewMode === "combined" ? "active" : ""}`}
                      onClick={() => setViewMode("combined")}
                    >
                      <Layers size={15} />
                      🌐 Combined Datasets View ({uploadedDatasets.length} Sources)
                    </button>
                  </div>
                )}

                {/* 1. CARDS VIEW (Rich interactive Dataset Cards) */}
                {datasetCardViewMode === "cards" ? (
                  <div className="dataset-cards-grid">
                    {/* Multi-Dataset Combined Card (When 2+ datasets exist) */}
                    {uploadedDatasets.length > 1 && (
                      <div
                        className={`dataset-card ${viewMode === "combined" ? "active" : ""}`}
                        style={{
                          "--card-accent": "#4f46e5",
                          "--card-accent-border": "#818cf8",
                        }}
                        onClick={() => setViewMode("combined")}
                      >
                        <div className="dataset-card-header">
                          <div className="dataset-card-source-info">
                            <div
                              className="dataset-source-avatar"
                              style={{ background: "#eef2ff", borderColor: "#c7d2fe", color: "#4f46e5" }}
                            >
                              <span>🌐</span>
                            </div>
                            <div className="dataset-card-headings">
                              <h4 className="dataset-card-title">All Datasets Combined</h4>
                              <div className="dataset-card-type-tag" style={{ color: "#4f46e5" }}>
                                <span>Multi-Source Unified</span>
                              </div>
                            </div>
                          </div>

                          <div className="dataset-card-header-actions" onClick={(e) => e.stopPropagation()}>
                            {viewMode === "combined" && (
                              <span className="dataset-badge active-pill">
                                <span className="pulse-dot"></span>
                                ACTIVE
                              </span>
                            )}
                          </div>
                        </div>

                        <div className="dataset-card-badges">
                          <span className="dataset-badge source-badge-pill" style={{ background: "#eef2ff", borderColor: "#c7d2fe", color: "#4f46e5" }}>
                            🌐 Unified Scope
                          </span>
                          <span className="dataset-badge format-badge-pill">CROSS-SOURCE</span>
                          <span className="dataset-badge quality-badge-pill">
                            <CheckCircle2 size={11} style={{ color: "#10b981" }} />
                            <span>{uploadedDatasets.length} Ingested</span>
                          </span>
                        </div>

                        <div className="dataset-card-metrics-grid">
                          <div className="dataset-card-metric-col">
                            <span className="dataset-metric-value">{(combinedStats.totalRows || 0).toLocaleString()}</span>
                            <span className="dataset-metric-label">Total Rows</span>
                          </div>
                          <div className="dataset-card-metric-col">
                            <span className="dataset-metric-value">{uploadedDatasets.length}</span>
                            <span className="dataset-metric-label">Sources</span>
                          </div>
                          <div className="dataset-card-metric-col">
                            <span className="dataset-metric-value">{combinedStats.totalMissing || 0}</span>
                            <span className="dataset-metric-label">Null Cells</span>
                          </div>
                        </div>

                        <div className="dataset-card-footer" onClick={(e) => e.stopPropagation()}>
                          <button
                            type="button"
                            className={`dataset-primary-action-btn ${viewMode === "combined" ? "active" : "inactive"}`}
                            onClick={() => setViewMode("combined")}
                          >
                            {viewMode === "combined" ? (
                              <>
                                <Check size={14} style={{ color: "#4f46e5" }} />
                                <span>Active Combined View</span>
                              </>
                            ) : (
                              <>
                                <Layers size={14} />
                                <span>Switch to Combined</span>
                              </>
                            )}
                          </button>

                          <button
                            type="button"
                            className="dataset-icon-action-btn"
                            title="Chat with AI Copilot about all combined data"
                            onClick={() => {
                              setViewMode("combined");
                              setIsCopilotOpen(true);
                              handleSendCopilotMessage(`Compare and summarize distributions across all ${uploadedDatasets.length} combined datasets.`);
                            }}
                          >
                            <Sparkles size={14} style={{ color: "#7c3aed" }} />
                          </button>
                        </div>
                      </div>
                    )}

                    {/* Individual Dataset Cards */}
                    {uploadedDatasets.map((ds, idx) => (
                      <DatasetCard
                        key={ds.id || idx}
                        ds={ds}
                        index={idx}
                        isActive={viewMode === "single" && activeDatasetIndex === idx}
                        onSelect={() => {
                          setViewMode("single");
                          setActiveDatasetIndex(idx);
                          setAnalysis(extractAnalysisData(ds.data));
                          setChartTypeOverride("");
                        }}
                        onChat={() => {
                          setViewMode("single");
                          setActiveDatasetIndex(idx);
                          setAnalysis(extractAnalysisData(ds.data));
                          setIsCopilotOpen(true);
                          handleSendCopilotMessage(`Provide a comprehensive analysis and key trends of ${ds.displayName || ds.fileName}`);
                        }}
                        onDownload={() => handleDownloadDataset(ds)}
                        onRemove={() => handleRemoveDataset(idx)}
                      />
                    ))}
                  </div>
                ) : (
                  /* 2. PILLS VIEW (Compact horizontal strip) */
                  <div className="dataset-pills-list">
                    {uploadedDatasets.length > 1 && (
                      <button
                        type="button"
                        className={`dataset-tab-pill ${viewMode === "combined" ? "active" : ""}`}
                        onClick={() => setViewMode("combined")}
                        style={{
                          background: viewMode === "combined" ? "#4f46e5" : "#f5f3ff",
                          color: viewMode === "combined" ? "#ffffff" : "#4338ca",
                          borderColor: "#818cf8",
                          fontWeight: "700"
                        }}
                      >
                        <Layers size={15} />
                        <span className="pill-name">🌐 All Combined ({uploadedDatasets.length})</span>
                        <span className="pill-count">{combinedStats.totalRows?.toLocaleString()} rows</span>
                      </button>
                    )}

                    {uploadedDatasets.map((ds, idx) => {
                      const p = ds.data?.profile || {};
                      const isSelected = viewMode === "single" && activeDatasetIndex === idx;
                      const srcConf = getSourceConfig(ds);
                      const cleanName = ds.displayName || (
                        ds.fileName?.includes(":") ? ds.fileName.split(":").slice(1).join(":") : (ds.fileName || ds.originalName)
                      );
                      const rowNum = p.rows ?? p.totalRows ?? ds.rows;
                      return (
                        <button
                          key={ds.id || idx}
                          type="button"
                          className={`dataset-tab-pill ${isSelected ? "active" : ""}`}
                          onClick={() => {
                            setViewMode("single");
                            setActiveDatasetIndex(idx);
                            setAnalysis(extractAnalysisData(ds.data));
                            setChartTypeOverride("");
                          }}
                        >
                          <span style={{ fontSize: "14px" }}>{srcConf.icon}</span>
                          <span className="pill-name">{cleanName}</span>
                          {rowNum !== undefined && (
                            <span className="pill-count">{rowNum.toLocaleString()} rows</span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                )}

                {showComparison && (
                  <div className="dataset-comparison-table-wrapper">
                    <table className="dataset-comparison-table">
                      <thead>
                        <tr>
                          <th>Dataset</th>
                          <th>Format</th>
                          <th>Size</th>
                          <th>Rows</th>
                          <th>Cols</th>
                          <th>Numeric</th>
                          <th>Categorical</th>
                          <th>Missing Cells</th>
                          <th>Action</th>
                        </tr>
                      </thead>
                      <tbody>
                        {uploadedDatasets.map((ds, idx) => {
                          const prof = ds.data?.profile || {};
                          const ext = (ds.fileName || "").split(".").pop().toUpperCase();
                          const isCur = viewMode === "single" && activeDatasetIndex === idx;
                          return (
                            <tr key={ds.id || idx} className={isCur ? "row-active" : ""}>
                              <td>
                                <strong>{ds.fileName || ds.originalName}</strong>
                              </td>
                              <td><span className="format-badge">{ext || "FILE"}</span></td>
                              <td>{formatFileSize(ds.size)}</td>
                              <td>{prof.rows ?? "-"}</td>
                              <td>{prof.columns ?? "-"}</td>
                              <td>{prof.numeric_columns?.length ?? "-"}</td>
                              <td>{prof.categorical_columns?.length ?? "-"}</td>
                              <td>{prof.missing_cells ?? 0}</td>
                              <td>
                                <button
                                  type="button"
                                  className={`switch-btn ${isCur ? "current" : ""}`}
                                  onClick={() => {
                                    setViewMode("single");
                                    setActiveDatasetIndex(idx);
                                    setAnalysis(extractAnalysisData(ds.data));
                                    setChartTypeOverride("");
                                  }}
                                >
                                  {isCur ? "Active View" : "Switch View"}
                                </button>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}

            {/* UNIVERSAL SWITCH VIEW BAR */}
            <div className="switch-view-header-bar">
              <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                <span style={{ fontSize: "14px", fontWeight: "700", color: "#1e293b", display: "flex", alignItems: "center", gap: "6px", marginRight: "4px" }}>
                  <Sparkles size={16} style={{ color: "#4f46e5" }} />
                  Switch View:
                </span>
                {[
                  { id: "", label: "⚡ Auto (AI)", title: "AI-Optimized Recommended Chart" },
                  { id: "scatter", label: "⚄ Scatter", title: "Scatter / Feature Correlation Plot" },
                  { id: "bar", label: "📊 Bar", title: "Comparative / Aggregated Bar Chart" },
                  { id: "line", label: "📈 Line", title: "Trend / Scale Trajectory Line" },
                  { id: "pie", label: "🥧 Pie", title: "Distribution / Proportion Breakdown" },
                  { id: "histogram", label: "📶 Histogram", title: "Frequency Distribution Bins" }
                ].map((btn) => {
                  const isActive = (chartTypeOverride === btn.id) || (!chartTypeOverride && btn.id === "");
                  return (
                    <button
                      key={btn.id}
                      type="button"
                      className={`switch-view-btn ${isActive ? "active" : ""}`}
                      onClick={() => setChartTypeOverride(btn.id)}
                      title={btn.title}
                    >
                      {btn.label}
                    </button>
                  );
                })}
              </div>

              {uploadedDatasets.length > 1 && (
                <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                  <span style={{ fontSize: "12px", color: "#64748b", fontWeight: "600" }}>Scope:</span>
                  <button
                    type="button"
                    className={`metric-pill-btn ${viewMode === "single" ? "active" : ""}`}
                    onClick={() => setViewMode("single")}
                  >
                    📄 Separately ({uploadedDatasets[activeDatasetIndex]?.fileName || uploadedDatasets[activeDatasetIndex]?.originalName || "Active"})
                  </button>
                  <button
                    type="button"
                    className={`metric-pill-btn ${viewMode === "combined" ? "active" : ""}`}
                    onClick={() => setViewMode("combined")}
                  >
                    🌐 Combined ({uploadedDatasets.length})
                  </button>
                </div>
              )}
            </div>

            {/* PROFESSIONAL INFORMATION HEADER CARD */}
            {(() => {
              const activeDs = uploadedDatasets[activeDatasetIndex] || {};
              const isCombined = viewMode === "combined";
              const srcConfig = getSourceConfig(isCombined ? { sourceType: "combined" } : activeDs);

              const rawFileName = activeDs.fileName || activeDs.originalName || "Active Dataset";
              const cleanEntityName = isCombined
                ? `Combined Workspace (${uploadedDatasets.length} Datasets)`
                : (activeDs.displayName || (rawFileName.includes(":") ? rawFileName.split(":").slice(1).join(":") : rawFileName));

              // Dynamic attributes depending on source
              let contextPrimary = "Standard Ingestion";
              let contextSecondary = "";

              if (isCombined) {
                contextPrimary = `${uploadedDatasets.length} Datasets Combined`;
                contextSecondary = "Cross-source analytical scope";
              } else if (srcConfig.type === "mysql") {
                contextPrimary = activeDs.database ? `Database: ${activeDs.database}` : "Database: datalyze";
                contextSecondary = activeDs.connection ? `Connection: ${activeDs.connection}` : "Connection: localhost:3306";
              } else if (srcConfig.type === "sqlite") {
                contextPrimary = activeDs.database ? `Database: ${activeDs.database}` : "Database: local.db";
                contextSecondary = activeDs.table ? `Table: ${activeDs.table}` : "Embedded SQLite File";
              } else if (srcConfig.type === "postgres") {
                contextPrimary = activeDs.database ? `Database: ${activeDs.database}` : "Database: postgres";
                contextSecondary = activeDs.connection ? `Connection: ${activeDs.connection}` : "Connection: localhost:5432";
              } else if (srcConfig.type === "mongodb") {
                contextPrimary = activeDs.database ? `Database: ${activeDs.database}` : "Database: datalyze";
                contextSecondary = activeDs.collection ? `Collection: ${activeDs.collection}` : "Collection: sales";
              } else if (srcConfig.type === "github") {
                contextPrimary = activeDs.repository ? `Repo: ${activeDs.repository}` : "GitHub Ingestion";
                contextSecondary = activeDs.fileType ? `File Type: ${activeDs.fileType}` : "Version Control";
              } else if (srcConfig.type === "prompt") {
                contextPrimary = "AI Synthesized Dataset";
                contextSecondary = activeDs.scenarioPrompt ? `Scenario: ${activeDs.scenarioPrompt.slice(0, 35)}...` : "Generative Schema";
              } else {
                // Uploaded dataset
                const ext = activeDs.fileType || (rawFileName.split(".").pop().toUpperCase() || "CSV");
                contextPrimary = "Source: Uploaded File";
                contextSecondary = `File Type: ${ext}`;
              }

              const rowCount = isCombined
                ? (combinedStats.totalRows?.toLocaleString() ?? 0)
                : ((profile.rows ?? activeDs.rows ?? 0).toLocaleString());

              const colCount = isCombined
                ? (combinedStats.totalColumns ?? 0)
                : (profile.columns ?? activeDs.columns ?? (((profile.numeric_columns?.length || 0) + (profile.categorical_columns?.length || 0)) || 0));

              const loadedTime = activeDs.loadedAt || formatTimestamp();

              return (
                <div className="dataset-overview-header-card">
                  <div className="overview-header-top" style={{ marginBottom: "16px" }}>
                    <div>
                      <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap", marginBottom: "4px" }}>
                        <h2 style={{ margin: 0, fontSize: "22px", fontWeight: "800", color: "#0f172a", letterSpacing: "-0.3px" }}>
                          Dataset Overview
                        </h2>
                        <span className={`source-badge ${srcConfig.badgeClass}`}>
                          <span>{srcConfig.icon}</span>
                          <span>{srcConfig.label}</span>
                        </span>
                      </div>
                      <div style={{ fontSize: "15px", fontWeight: "700", color: "#1e293b", display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
                        <span>{cleanEntityName}</span>
                        {activeDs.table && (srcConfig.type === "mysql" || srcConfig.type === "sqlite" || srcConfig.type === "postgres") && (
                          <span style={{ fontSize: "12px", background: "#f1f5f9", padding: "2px 8px", borderRadius: "6px", color: "#475569", fontWeight: "600" }}>
                            Table: {activeDs.table}
                          </span>
                        )}
                        {activeDs.collection && srcConfig.type === "mongodb" && (
                          <span style={{ fontSize: "12px", background: "#f0fdf4", padding: "2px 8px", borderRadius: "6px", color: "#166534", fontWeight: "600" }}>
                            Collection: {activeDs.collection}
                          </span>
                        )}
                      </div>
                    </div>

                    {uploadedDatasets.length > 1 && (
                      <div style={{ display: "flex", alignItems: "center", gap: "8px", background: "#f8fafc", padding: "4px 8px", borderRadius: "8px", border: "1px solid #e2e8f0" }}>
                        <span style={{ fontSize: "12px", color: "#64748b", fontWeight: "600" }}>Active Scope:</span>
                        <button
                          type="button"
                          className={`metric-pill-btn ${viewMode === "single" ? "active" : ""}`}
                          onClick={() => setViewMode("single")}
                          style={{ padding: "3px 9px", fontSize: "11px" }}
                        >
                          Individual
                        </button>
                        <button
                          type="button"
                          className={`metric-pill-btn ${viewMode === "combined" ? "active" : ""}`}
                          onClick={() => setViewMode("combined")}
                          style={{ padding: "3px 9px", fontSize: "11px" }}
                        >
                          Combined ({uploadedDatasets.length})
                        </button>
                      </div>
                    )}
                  </div>

                  {/* Metadata Chips Grid */}
                  <div className="overview-meta-grid">
                    <div className="overview-meta-item">
                      <span className="overview-meta-label">SOURCE</span>
                      <span className="overview-meta-val" style={{ color: srcConfig.themeColor }}>
                        {srcConfig.icon} {srcConfig.label}
                      </span>
                      <span className="overview-meta-sub">{contextPrimary}</span>
                    </div>

                    <div className="overview-meta-item">
                      <span className="overview-meta-label">
                        {srcConfig.type === "mysql" || srcConfig.type === "sqlite" || srcConfig.type === "postgres"
                          ? "TABLE / ENTITY"
                          : srcConfig.type === "mongodb"
                          ? "COLLECTION"
                          : isCombined
                          ? "COLLECTION POOL"
                          : "DATASET / FILE"}
                      </span>
                      <span className="overview-meta-val" title={cleanEntityName}>
                        {cleanEntityName}
                      </span>
                      <span className="overview-meta-sub" title={contextSecondary}>
                        {contextSecondary || "Standard Schema"}
                      </span>
                    </div>

                    <div className="overview-meta-item">
                      <span className="overview-meta-label">RECORD VOLUME</span>
                      <span className="overview-meta-val">
                        {rowCount} <span style={{ fontSize: "12px", fontWeight: "500", color: "#64748b" }}>rows</span>
                      </span>
                      <span className="overview-meta-sub">
                        {profile.missing_cells !== undefined ? `${profile.missing_cells} missing cells` : "Sampled In-Memory"}
                      </span>
                    </div>

                    <div className="overview-meta-item">
                      <span className="overview-meta-label">DIMENSIONS</span>
                      <span className="overview-meta-val">
                        {colCount} <span style={{ fontSize: "12px", fontWeight: "500", color: "#64748b" }}>columns</span>
                      </span>
                      <span className="overview-meta-sub">
                        {profile.numeric_columns ? `${profile.numeric_columns.length} num • ${profile.categorical_columns?.length || 0} cat` : "Structured attributes"}
                      </span>
                    </div>

                    <div className="overview-meta-item">
                      <span className="overview-meta-label">LOADED AT</span>
                      <span className="overview-meta-val">
                        {loadedTime}
                      </span>
                      <span className="overview-meta-sub">
                        Live Analytics Active
                      </span>
                    </div>
                  </div>
                </div>
              );
            })()}

            {/* KPI */}
            <div className="kpi-grid">
              <div className="kpi-card">
                <div>
                  <div className="kpi-label">
                    {viewMode === "combined" ? "Total Combined Records" : "Rows"}
                  </div>
                  <div className="kpi-value">
                    {viewMode === "combined"
                      ? (filteredCombinedChartData.length < combinedStats.chartData.length
                          ? `${filteredCombinedChartData.length} / ${combinedStats.totalDatasets}`
                          : (combinedStats.totalRows?.toLocaleString() ?? 0))
                      : (filteredChartData.length < chartData.length
                          ? `${filteredChartData.length.toLocaleString()} / ${chartData.length.toLocaleString()}`
                          : (profile.rows ?? 0))}
                  </div>
                </div>
                <div className="kpi-icon">
                  <Database size={23} />
                </div>
              </div>

              <div className="kpi-card">
                <div>
                  <div className="kpi-label">
                    {viewMode === "combined" ? "Total Attributes (Cols)" : "Columns"}
                  </div>
                  <div className="kpi-value">
                    {viewMode === "combined" ? (combinedStats.totalColumns ?? 0) : (profile.columns ?? 0)}
                  </div>
                </div>
                <div className="kpi-icon">
                  <BarChart3 size={23} />
                </div>
              </div>

              <div className="kpi-card">
                <div>
                  <div className="kpi-label">
                    {viewMode === "combined" ? "Combined Datasets" : "Numeric Columns"}
                  </div>
                  <div className="kpi-value">
                    {viewMode === "combined" ? `${combinedStats.totalDatasets} Sources` : numericColumns.length}
                  </div>
                </div>
                <div className="kpi-icon">
                  <Sparkles size={23} />
                </div>
              </div>

              <div className="kpi-card">
                <div>
                  <div className="kpi-label">
                    {viewMode === "combined" ? "Total Anomalies" : "Anomalies"}
                  </div>
                  <div className="kpi-value">
                    {viewMode === "combined" ? combinedStats.totalAnomalies : anomalyCount}
                  </div>
                </div>
                <div className="kpi-icon">
                  <AlertTriangle size={23} />
                </div>
              </div>
            </div>

            {/* GLOBAL ANALYTICS FILTER BAR */}
            <GlobalAnalyticsFilterBar
              search={filterSearch}
              onSearchChange={setFilterSearch}
              dateRange={filterDateRange}
              onDateRangeChange={setFilterDateRange}
              dateColumns={viewMode === "combined" ? [] : detectedDateColumns}
              numericFilters={filterNumeric}
              onNumericFilterChange={handleNumericFilterChange}
              onRemoveNumericFilter={handleRemoveNumericFilter}
              numericColumns={viewMode === "combined" ? ["rows", "columns", "sizeKb", "missing"] : numericColumns}
              numericDomains={viewMode === "combined" ? {
                rows: { min: Math.min(...(combinedStats.chartData || []).map(d => d.rows || 0), 0), max: Math.max(...(combinedStats.chartData || []).map(d => d.rows || 0), 0) },
                columns: { min: Math.min(...(combinedStats.chartData || []).map(d => d.columns || 0), 0), max: Math.max(...(combinedStats.chartData || []).map(d => d.columns || 0), 0) },
                sizeKb: { min: Math.min(...(combinedStats.chartData || []).map(d => d.sizeKb || 0), 0), max: Math.max(...(combinedStats.chartData || []).map(d => d.sizeKb || 0), 0) },
                missing: { min: Math.min(...(combinedStats.chartData || []).map(d => d.missing || 0), 0), max: Math.max(...(combinedStats.chartData || []).map(d => d.missing || 0), 0) },
              } : numericDomains}
              categoricalFilters={filterCategorical}
              onCategoricalFilterChange={handleCategoricalFilterChange}
              onRemoveCategoricalFilter={handleRemoveCategoricalFilter}
              categoricalColumns={viewMode === "combined" ? ["format"] : categoricalColumns}
              uniqueCategoricalValues={viewMode === "combined" ? {
                format: Array.from(new Set((combinedStats.chartData || []).map(d => d.format))).map(fmt => ({
                  value: fmt,
                  count: (combinedStats.chartData || []).filter(d => d.format === fmt).length,
                }))
              } : uniqueCategoricalValues}
              totalRecords={viewMode === "combined" ? (combinedStats.chartData || []).length : chartData.length}
              filteredRecords={viewMode === "combined" ? filteredCombinedChartData.length : filteredChartData.length}
              onResetFilters={handleResetFilters}
              savedPresets={savedFilterPresets}
              onSavePreset={handleSaveFilterPreset}
              onApplyPreset={handleApplyFilterPreset}
              onDeletePreset={handleDeleteFilterPreset}
              isCombinedView={viewMode === "combined"}
            />

            {/* CHART + PROFILE (70% Visualizer / 30% Side Panel) */}
            <div className="dashboard-grid">
              <section className="card chart-card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: "10px", marginBottom: "4px" }}>
                  <div>
                    <div className="card-title" style={{ display: "flex", alignItems: "center", gap: "9px" }}>
                      <BarChart3 size={21} style={{ color: "#4f46e5" }} />
                      <span>
                        {viewMode === "combined"
                          ? `Cross-Dataset Multi-View (${uploadedDatasets.length} Datasets Combined)`
                          : (xColumn && yColumn ? `${xColumn} vs ${yColumn}` : "Data Visualization")}
                      </span>
                    </div>

                    <div className="card-description">
                      {viewMode === "combined"
                        ? `Unified comparative visualization analyzing all ${uploadedDatasets.length} ingested datasets across scales, volumes, and features.`
                        : "Visualization automatically selected by the DataLyze analysis agent with instant switch view support."}
                    </div>
                  </div>

                  <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                    <span style={{ fontSize: "11px", fontWeight: "700", textTransform: "uppercase", letterSpacing: "0.5px", background: "#eef2ff", color: "#4338ca", padding: "4px 10px", borderRadius: "20px", border: "1px solid #c7d2fe" }}>
                      70% Visualizer Canvas
                    </span>
                  </div>
                </div>

                {/* AGENT DECISION */}
                <div className="agent-decision">
                  <div className="agent-title">
                    <Sparkles size={17} />
                    {viewMode === "combined" ? "Multi-Dataset Analysis Decision" : "AI Agent Decision"}
                  </div>

                  <div className="agent-info">
                    <span className="agent-tag" style={{ background: "#4f46e5", color: "white" }}>
                      Active Chart: {(chartTypeOverride || (viewMode === "combined" ? "AUTO (AI)" : selectedChartType)).toUpperCase()}
                    </span>

                    {viewMode === "combined" ? (
                      <>
                        <span className="agent-tag">
                          Scope: All {uploadedDatasets.length} Datasets
                        </span>
                        <span className="agent-tag">
                          Total Records: {combinedStats.totalRows.toLocaleString()}
                        </span>
                        <span className="agent-tag">
                          Total Features: {combinedStats.totalColumns}
                        </span>
                      </>
                    ) : (
                      <>
                        <span className="agent-tag">
                          Dataset: {uploadedDatasets[activeDatasetIndex]?.fileName || uploadedDatasets[activeDatasetIndex]?.originalName || "Active"}
                        </span>
                        {xColumn && (
                          <span className="agent-tag">
                            X: {xColumn}
                          </span>
                        )}
                        {yColumn && (
                          <span className="agent-tag">
                            Y: {yColumn}
                          </span>
                        )}
                      </>
                    )}
                  </div>

                  {/* Dynamic Chart Type Toggle Bar */}
                  <div style={{ display: "flex", gap: "6px", flexWrap: "wrap", marginTop: "12px", alignItems: "center" }}>
                    <span style={{ fontSize: "12px", fontWeight: "600", color: "#64748b", marginRight: "4px" }}>
                      Switch View:
                    </span>
                    {[
                      { label: "⚡ Auto (AI)", val: "" },
                      { label: "Scatter", val: "scatter" },
                      { label: "Bar", val: "bar" },
                      { label: "Line", val: "line" },
                      { label: "Pie", val: "pie" },
                      { label: "Histogram", val: "histogram" }
                    ].map((btn) => (
                      <button
                        key={btn.val}
                        type="button"
                        onClick={() => {
                          setChartTypeOverride(btn.val);
                          // Auto reset custom selections to AI defaults when clicking Auto (AI)
                          if (!btn.val) {
                            setSelectedXColumn("");
                            setSelectedYColumn("");
                          }
                        }}
                        style={{
                          background: (chartTypeOverride === btn.val || (!chartTypeOverride && btn.val === "")) ? "#4f46e5" : "#f1f5f9",
                          color: (chartTypeOverride === btn.val || (!chartTypeOverride && btn.val === "")) ? "#ffffff" : "#475569",
                          border: (chartTypeOverride === btn.val || (!chartTypeOverride && btn.val === "")) ? "1.5px solid #4338ca" : "1px solid #e2e8f0",
                          borderRadius: "8px",
                          padding: "5px 12px",
                          fontSize: "12px",
                          fontWeight: "600",
                          cursor: "pointer",
                          transition: "all 0.15s",
                          boxShadow: (chartTypeOverride === btn.val || (!chartTypeOverride && btn.val === "")) ? "0 2px 6px rgba(79, 70, 229, 0.25)" : "none"
                        }}
                      >
                        {btn.label}
                      </button>
                    ))}
                  </div>

                  {/* Dynamic Dimension, Metric & Axis Selectors with Schema Validation */}
                  {viewMode === "single" && (
                    <DynamicChartAxisControls
                      chartType={selectedChartType}
                      schema={datasetSchema}
                      xColumn={xColumn}
                      yColumn={yColumn}
                      categoryColumn={categoryColumn}
                      valueColumn={valueColumn}
                      aggregation={selectedAggregation}
                      pieMetric={pieMetric}
                      onXChange={(col) => setSelectedXColumn(col)}
                      onYChange={(col) => setSelectedYColumn(col)}
                      onCategoryChange={(col) => {
                        setPieDimension(col);
                        setSelectedXColumn(col);
                      }}
                      onValueChange={(col) => setSelectedYColumn(col)}
                      onAggregationChange={(agg) => setSelectedAggregation(agg)}
                      onPieMetricChange={(metric) => setPieMetric(metric)}
                      onResetToAi={() => {
                        setSelectedXColumn("");
                        setSelectedYColumn("");
                        setSelectedAggregation("average");
                        setPieDimension("");
                        setPieMetric("count");
                      }}
                      hasCustomOverrides={Boolean(selectedXColumn || selectedYColumn || pieDimension || selectedAggregation !== "average" || pieMetric !== "count")}
                    />
                  )}

                  {viewMode === "single" && (analysisPlan?.visualization?.reason || analysisPlan?.reason) && (
                    <p
                      style={{
                        margin: "12px 0 0",
                        fontSize: "13px",
                        color: "#475569",
                        lineHeight: 1.5,
                        background: "#ffffff",
                        padding: "10px 14px",
                        borderRadius: "8px",
                        border: "1px solid #e2e8f0"
                      }}
                    >
                      💡 <strong>AI Rationale:</strong> {analysisPlan.visualization?.reason || analysisPlan.reason}
                    </p>
                  )}
                </div>

                <div className="chart-container" ref={chartContainerRef}>
                  {renderToolbar(false)}
                  {viewMode === "combined" ? (
                    <ChartErrorBoundary chartType="combined" datasetName="Combined Multi-Dataset">
                      {renderCombinedChart(false)}
                    </ChartErrorBoundary>
                  ) : renderChart(false)}
                </div>
              </section>

              {/* PROFILE SIDE PANEL */}
              <section className="card profile-side-panel">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: "10px", marginBottom: "4px" }}>
                  <div>
                    <div className="card-title" style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                      <Table size={20} style={{ color: "#4f46e5" }} />
                      <span>{viewMode === "combined" ? "Combined Profile" : "Dataset Profile"}</span>
                    </div>

                    <div className="card-description">
                      {viewMode === "combined" ? "Summary of all active datasets & quality audits" : "Detected fields, data types & quality characteristics"}
                    </div>
                  </div>

                  <span style={{ fontSize: "11px", fontWeight: "700", textTransform: "uppercase", letterSpacing: "0.5px", background: "#f8fafc", color: "#475569", padding: "3px 9px", borderRadius: "6px", border: "1px solid #e2e8f0" }}>
                    Side Panel
                  </span>
                </div>

                {viewMode === "combined" ? (
                  <div>
                    <div className="profile-section-heading">
                      <span>Active Workspace Datasets ({uploadedDatasets.length})</span>
                      <span style={{ fontSize: "10px", color: "#94a3b8" }}>Ingested</span>
                    </div>
                    <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
                      {uploadedDatasets.map((ds, idx) => (
                        <DatasetCard
                          key={ds.id || idx}
                          ds={ds}
                          index={idx}
                          compact={true}
                          isActive={viewMode === "single" && activeDatasetIndex === idx}
                          onSelect={() => {
                            setActiveDatasetIndex(idx);
                            setAnalysis(extractAnalysisData(ds.data));
                            setViewMode("single");
                            setChartTypeOverride("");
                          }}
                          onChat={() => {
                            setActiveDatasetIndex(idx);
                            setAnalysis(extractAnalysisData(ds.data));
                            setViewMode("single");
                            setIsCopilotOpen(true);
                            handleSendCopilotMessage(`Analyze ${ds.displayName || ds.fileName}`);
                          }}
                          onDownload={() => handleDownloadDataset(ds)}
                          onRemove={() => handleRemoveDataset(idx)}
                        />
                      ))}
                    </div>

                    <div className="profile-section-heading" style={{ marginTop: "20px" }}>
                      <span>Combined Statistical Metrics</span>
                      <span style={{ fontSize: "10px", color: "#94a3b8" }}>Enterprise Audit</span>
                    </div>

                    <div className="profile-metrics-grid">
                      {/* Metric 1: Combined Records */}
                      <div
                        className="profile-metric-card"
                        style={{
                          "--metric-accent": "#4f46e5",
                          "--metric-accent-bg": "#eef2ff",
                          "--metric-accent-border": "#c7d2fe",
                        }}
                      >
                        <div className="profile-metric-header">
                          <span className="profile-metric-title">Combined Records</span>
                          <div className="profile-metric-icon-wrap">
                            <Database size={14} />
                          </div>
                        </div>
                        <div className="profile-metric-value-row">
                          <span className="profile-metric-value">{(combinedStats.totalRows || 0).toLocaleString()}</span>
                          <span className="profile-metric-unit">Rows</span>
                        </div>
                        <div className="profile-metric-subtext">
                          <span>Aggregated across all datasets</span>
                        </div>
                      </div>

                      {/* Metric 2: Active Sources */}
                      <div
                        className="profile-metric-card"
                        style={{
                          "--metric-accent": "#7c3aed",
                          "--metric-accent-bg": "#f5f3ff",
                          "--metric-accent-border": "#ddd6fe",
                        }}
                      >
                        <div className="profile-metric-header">
                          <span className="profile-metric-title">Connected Sources</span>
                          <div className="profile-metric-icon-wrap">
                            <Layers size={14} />
                          </div>
                        </div>
                        <div className="profile-metric-value-row">
                          <span className="profile-metric-value">{uploadedDatasets.length}</span>
                          <span className="profile-metric-unit">Sources</span>
                        </div>
                        <div className="profile-metric-subtext">
                          <span className="status-check">✓ Multi-source pipeline</span>
                        </div>
                      </div>

                      {/* Metric 3: Missing Cells */}
                      <div
                        className="profile-metric-card"
                        style={{
                          "--metric-accent": combinedStats.totalMissing > 0 ? "#ea580c" : "#16a34a",
                          "--metric-accent-bg": combinedStats.totalMissing > 0 ? "#fff7ed" : "#f0fdf4",
                          "--metric-accent-border": combinedStats.totalMissing > 0 ? "#fed7aa" : "#bbf7d0",
                        }}
                      >
                        <div className="profile-metric-header">
                          <span className="profile-metric-title">Missing Cells</span>
                          <div className="profile-metric-icon-wrap">
                            <AlertTriangle size={14} />
                          </div>
                        </div>
                        <div className="profile-metric-value-row">
                          <span className="profile-metric-value">{combinedStats.totalMissing || 0}</span>
                          <span className="profile-metric-unit">Cells</span>
                        </div>
                        <div className="profile-metric-subtext">
                          {combinedStats.totalMissing === 0 ? (
                            <span className="status-check">✓ 100% Complete</span>
                          ) : (
                            <span className="status-alert">Requires imputation</span>
                          )}
                        </div>
                      </div>

                      {/* Metric 4: Anomalies */}
                      <div
                        className="profile-metric-card"
                        style={{
                          "--metric-accent": combinedStats.totalAnomalies > 0 ? "#ea580c" : "#059669",
                          "--metric-accent-bg": combinedStats.totalAnomalies > 0 ? "#fff7ed" : "#ecfdf5",
                          "--metric-accent-border": combinedStats.totalAnomalies > 0 ? "#fed7aa" : "#a7f3d0",
                        }}
                      >
                        <div className="profile-metric-header">
                          <span className="profile-metric-title">Flagged Anomalies</span>
                          <div className="profile-metric-icon-wrap">
                            <Sparkles size={14} />
                          </div>
                        </div>
                        <div className="profile-metric-value-row">
                          <span className="profile-metric-value">{combinedStats.totalAnomalies || 0}</span>
                          <span className="profile-metric-unit">Anomalies</span>
                        </div>
                        <div className="profile-metric-subtext">
                          {combinedStats.totalAnomalies === 0 ? (
                            <span className="status-check">✓ No outliers</span>
                          ) : (
                            <span className="status-alert">Outliers flagged by AI</span>
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                ) : (
                  (() => {
                    const rowCount = profile.rows ?? profile.totalRows ?? 0;
                    const numCount = numericColumns.length;
                    const catCount = categoricalColumns.length;
                    const totalCols = numCount + catCount;
                    const missingCount = profile.missing_values ?? profile.missingValues ?? 0;
                    const dupCount = profile.duplicate_rows ?? profile.duplicateRows ?? 0;
                    const totalCells = rowCount * (totalCols || 1);
                    const completenessPct = totalCells > 0 ? Math.max(0, (((totalCells - missingCount) / totalCells) * 100)).toFixed(1) : "100.0";

                    return (
                      <>
                        <div className="profile-section-heading" style={{ marginTop: "14px" }}>
                          <span>Dataset Statistics</span>
                          <span style={{ fontSize: "10px", color: "#94a3b8" }}>Overview</span>
                        </div>

                        {/* Modern Enterprise Metric Cards (2x3 Grid) */}
                        <div className="profile-metrics-grid">
                          {/* 1. Total Records */}
                          <div
                            className="profile-metric-card"
                            style={{
                              "--metric-accent": "#2563eb",
                              "--metric-accent-bg": "#eff6ff",
                              "--metric-accent-border": "#bfdbfe",
                            }}
                          >
                            <div className="profile-metric-header">
                              <span className="profile-metric-title">Total Records</span>
                              <div className="profile-metric-icon-wrap">
                                <Database size={14} />
                              </div>
                            </div>
                            <div className="profile-metric-value-row">
                              <span className="profile-metric-value">{rowCount.toLocaleString()}</span>
                              <span className="profile-metric-unit">Rows</span>
                            </div>
                            <div className="profile-metric-subtext">
                              <span>Full dataset records in memory</span>
                            </div>
                          </div>

                          {/* 2. Data Health & Completeness */}
                          <div
                            className="profile-metric-card"
                            style={{
                              "--metric-accent": "#059669",
                              "--metric-accent-bg": "#ecfdf5",
                              "--metric-accent-border": "#a7f3d0",
                            }}
                          >
                            <div className="profile-metric-header">
                              <span className="profile-metric-title">Data Health</span>
                              <div className="profile-metric-icon-wrap">
                                <CheckCircle2 size={14} />
                              </div>
                            </div>
                            <div className="profile-metric-value-row">
                              <span className="profile-metric-value">{completenessPct}%</span>
                              <span className="profile-metric-unit">Score</span>
                            </div>
                            <div className="profile-metric-subtext">
                              {missingCount === 0 ? (
                                <span className="status-check">✓ 100% complete records</span>
                              ) : (
                                <span className="status-alert">Sparse cells present</span>
                              )}
                            </div>
                          </div>

                          {/* 3. Numeric Features */}
                          <div
                            className="profile-metric-card"
                            style={{
                              "--metric-accent": "#4f46e5",
                              "--metric-accent-bg": "#eef2ff",
                              "--metric-accent-border": "#c7d2fe",
                            }}
                          >
                            <div className="profile-metric-header">
                              <span className="profile-metric-title">Numeric Features</span>
                              <div className="profile-metric-icon-wrap">
                                <TrendingUp size={14} />
                              </div>
                            </div>
                            <div className="profile-metric-value-row">
                              <span className="profile-metric-value">{numCount}</span>
                              <span className="profile-metric-unit">Columns</span>
                            </div>
                            <div className="profile-metric-subtext">
                              <span>Quantitative continuous scales</span>
                            </div>
                          </div>

                          {/* 4. Categorical Dimensions */}
                          <div
                            className="profile-metric-card"
                            style={{
                              "--metric-accent": "#7c3aed",
                              "--metric-accent-bg": "#f5f3ff",
                              "--metric-accent-border": "#ddd6fe",
                            }}
                          >
                            <div className="profile-metric-header">
                              <span className="profile-metric-title">Dimensions</span>
                              <div className="profile-metric-icon-wrap">
                                <Layers size={14} />
                              </div>
                            </div>
                            <div className="profile-metric-value-row">
                              <span className="profile-metric-value">{catCount}</span>
                              <span className="profile-metric-unit">Columns</span>
                            </div>
                            <div className="profile-metric-subtext">
                              <span>Discrete categorical factors</span>
                            </div>
                          </div>

                          {/* 5. Missing Values */}
                          <div
                            className="profile-metric-card"
                            style={{
                              "--metric-accent": missingCount > 0 ? "#ea580c" : "#16a34a",
                              "--metric-accent-bg": missingCount > 0 ? "#fff7ed" : "#f0fdf4",
                              "--metric-accent-border": missingCount > 0 ? "#fed7aa" : "#bbf7d0",
                            }}
                          >
                            <div className="profile-metric-header">
                              <span className="profile-metric-title">Missing Values</span>
                              <div className="profile-metric-icon-wrap">
                                <AlertTriangle size={14} />
                              </div>
                            </div>
                            <div className="profile-metric-value-row">
                              <span className="profile-metric-value">{missingCount}</span>
                              <span className="profile-metric-unit">Cells</span>
                            </div>
                            <div className="profile-metric-subtext">
                              {missingCount === 0 ? (
                                <span className="status-check">✓ Zero null cells detected</span>
                              ) : (
                                <span className="status-alert">Requires imputation</span>
                              )}
                            </div>
                          </div>

                          {/* 6. Duplicate Rows */}
                          <div
                            className="profile-metric-card"
                            style={{
                              "--metric-accent": dupCount > 0 ? "#e11d48" : "#0284c7",
                              "--metric-accent-bg": dupCount > 0 ? "#fff1f2" : "#f0f9ff",
                              "--metric-accent-border": dupCount > 0 ? "#fecdd3" : "#bae6fd",
                            }}
                          >
                            <div className="profile-metric-header">
                              <span className="profile-metric-title">Duplicate Rows</span>
                              <div className="profile-metric-icon-wrap">
                                <FileSpreadsheet size={14} />
                              </div>
                            </div>
                            <div className="profile-metric-value-row">
                              <span className="profile-metric-value">{dupCount}</span>
                              <span className="profile-metric-unit">Rows</span>
                            </div>
                            <div className="profile-metric-subtext">
                              {dupCount === 0 ? (
                                <span className="status-check">✓ Clean unique record keys</span>
                              ) : (
                                <span className="status-alert">Redundant rows found</span>
                              )}
                            </div>
                          </div>
                        </div>

                        {/* Column Schemas & Cardinality */}
                        <div className="profile-section-heading">
                          <span>Numeric Columns ({numCount})</span>
                          <span style={{ fontSize: "10px", color: "#94a3b8" }}>Quantitative</span>
                        </div>
                        <div className="profile-chips-scroll">
                          {numericColumns.length > 0 ? (
                            numericColumns.map((column) => (
                              <span className="tag-numeric" key={column} title={`Numeric: ${column}`}>
                                <span style={{ opacity: 0.7, fontSize: "11px" }}>#</span>
                                {column}
                              </span>
                            ))
                          ) : (
                            <span style={{ color: "#94a3b8", fontSize: "13px" }}>None detected</span>
                          )}
                        </div>

                        <div className="profile-section-heading">
                          <span>Categorical Columns ({catCount})</span>
                          <span style={{ fontSize: "10px", color: "#94a3b8" }}>Dimensions</span>
                        </div>
                        <div className="profile-chips-scroll">
                          {categoricalColumns.length > 0 ? (
                            categoricalColumns.map((column) => (
                              <span className="tag-categorical" key={column} title={`Categorical: ${column}`}>
                                <span style={{ opacity: 0.7, fontSize: "11px" }}>Aa</span>
                                {column}
                              </span>
                            ))
                          ) : (
                            <span style={{ color: "#94a3b8", fontSize: "13px" }}>None detected</span>
                          )}
                        </div>
                      </>
                    );
                  })()
                )}
              </section>

            </div>

            {/* ==================================================
                AI INSIGHTS & INTELLIGENCE (4 DEDICATED SECTIONS)
            ================================================== */}
            <div className="ai-insights-section">
              <div className="ai-insights-header-box">
                <div className="ai-insights-header-left">
                  <div className="ai-insights-badge">
                    <Sparkles size={14} />
                    <span>Agentic Intelligence</span>
                  </div>
                  <h3 className="ai-insights-main-title">
                    AI Insights & Intelligence
                  </h3>
                  <p className="ai-insights-main-sub">
                    Multi-dimensional diagnostic insights and tactical recommendations generated from active dataset analysis.
                  </p>
                </div>
                <div className="ai-insights-executive-summary">
                  <span className="summary-label">Executive Summary</span>
                  <p className="summary-text">{groupedInsights.summary}</p>
                </div>
              </div>

              {/* 4-SECTION CARDS GRID */}
              <div className="insights-four-grid">
                {/* 1. KEY FINDINGS */}
                <div className="insight-category-card card-key-findings">
                  <div className="insight-card-header">
                    <div className="header-icon-title">
                      <div className="category-icon-wrap">
                        <Sparkles size={18} />
                      </div>
                      <div>
                        <h4 className="category-title">Key Findings</h4>
                        <span className="category-subtitle">Core baseline observations & dataset scale</span>
                      </div>
                    </div>
                    <span className="category-tag">Key Findings</span>
                  </div>
                  <div className="insight-card-body">
                    <ul className="insight-items-list">
                      {groupedInsights.keyFindings.map((item, idx) => (
                        <li key={idx} className="insight-item">
                          <CheckCircle2 size={16} className="item-icon-findings" />
                          <span>{item}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>

                {/* 2. DETECTED ANOMALIES */}
                <div className="insight-category-card card-anomalies">
                  <div className="insight-card-header">
                    <div className="header-icon-title">
                      <div className="category-icon-wrap">
                        <AlertTriangle size={18} />
                      </div>
                      <div>
                        <h4 className="category-title">Detected Anomalies</h4>
                        <span className="category-subtitle">Outlier detection & data hygiene audit</span>
                      </div>
                    </div>
                    <span className="category-tag">Detected Anomalies</span>
                  </div>
                  <div className="insight-card-body">
                    <ul className="insight-items-list">
                      {groupedInsights.detectedAnomalies.map((item, idx) => (
                        <li key={idx} className="insight-item">
                          <AlertTriangle size={16} className="item-icon-anomalies" />
                          <span>{item}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>

                {/* 3. BUSINESS RECOMMENDATIONS */}
                <div className="insight-category-card card-recommendations">
                  <div className="insight-card-header">
                    <div className="header-icon-title">
                      <div className="category-icon-wrap">
                        <TrendingUp size={18} />
                      </div>
                      <div>
                        <h4 className="category-title">Business Recommendations</h4>
                        <span className="category-subtitle">Actionable, data-driven strategies prioritized by impact</span>
                      </div>
                    </div>
                    <div className="rec-header-badges">
                      <span className="rec-verified-badge" title="Supported with concrete statistical evidence from active dataset">
                        <CheckCircle2 size={12} />
                        <span>Data-Driven & Evidence-Backed</span>
                      </span>
                      <span className="category-tag">{groupedInsights.businessRecommendations.length} Actions</span>
                    </div>
                  </div>

                  {/* Priority Filter Bar */}
                  <div className="rec-filter-toolbar">
                    <div className="rec-filter-pills">
                      <button
                        type="button"
                        className={`rec-filter-pill ${recFilterPriority === "ALL" ? "active" : ""}`}
                        onClick={() => setRecFilterPriority("ALL")}
                      >
                        All ({groupedInsights.businessRecommendations.length})
                      </button>
                      <button
                        type="button"
                        className={`rec-filter-pill pill-high ${recFilterPriority === "HIGH" ? "active" : ""}`}
                        onClick={() => setRecFilterPriority("HIGH")}
                      >
                        <span className="rec-dot dot-high" />
                        High Impact ({groupedInsights.businessRecommendations.filter((r) => r.priority === "HIGH IMPACT").length})
                      </button>
                      <button
                        type="button"
                        className={`rec-filter-pill pill-med ${recFilterPriority === "MEDIUM" ? "active" : ""}`}
                        onClick={() => setRecFilterPriority("MEDIUM")}
                      >
                        <span className="rec-dot dot-med" />
                        Medium Impact ({groupedInsights.businessRecommendations.filter((r) => r.priority === "MEDIUM IMPACT").length})
                      </button>
                      <button
                        type="button"
                        className={`rec-filter-pill pill-quick ${recFilterPriority === "QUICK_WIN" ? "active" : ""}`}
                        onClick={() => setRecFilterPriority("QUICK_WIN")}
                      >
                        <span className="rec-dot dot-quick" />
                        Quick Wins ({groupedInsights.businessRecommendations.filter((r) => r.priority === "QUICK WIN").length})
                      </button>
                      {groupedInsights.businessRecommendations.some((r) => r.priority === "STRATEGIC") && (
                        <button
                          type="button"
                          className={`rec-filter-pill pill-strat ${recFilterPriority === "STRATEGIC" ? "active" : ""}`}
                          onClick={() => setRecFilterPriority("STRATEGIC")}
                        >
                          <span className="rec-dot dot-strat" />
                          Strategic ({groupedInsights.businessRecommendations.filter((r) => r.priority === "STRATEGIC").length})
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="insight-card-body rec-card-body-container">
                    <div className="rec-cards-list">
                      {groupedInsights.businessRecommendations
                        .filter((rec) => {
                          if (recFilterPriority === "ALL") return true;
                          if (recFilterPriority === "HIGH") return rec.priority === "HIGH IMPACT";
                          if (recFilterPriority === "MEDIUM") return rec.priority === "MEDIUM IMPACT";
                          if (recFilterPriority === "QUICK_WIN") return rec.priority === "QUICK WIN";
                          if (recFilterPriority === "STRATEGIC") return rec.priority === "STRATEGIC";
                          return true;
                        })
                        .map((rec, idx) => {
                          const idKey = rec.id || idx;
                          const isCopied = copiedRecId === idKey;
                          const priorityCls = rec.priority === "HIGH IMPACT"
                            ? "rec-badge-high"
                            : rec.priority === "QUICK WIN"
                            ? "rec-badge-quick"
                            : rec.priority === "STRATEGIC"
                            ? "rec-badge-strat"
                            : "rec-badge-med";

                          return (
                            <div key={idKey} className={`rec-card ${priorityCls}-card`}>
                              <div className="rec-card-top-row">
                                <div className="rec-card-tags">
                                  <span className={`rec-priority-badge ${priorityCls}`}>
                                    <span className="rec-pulse-dot" />
                                    {rec.priority}
                                  </span>
                                  <span className="rec-category-tag">{rec.category}</span>
                                </div>
                                <div className="rec-card-actions">
                                  <button
                                    type="button"
                                    className={`rec-action-btn rec-copy-btn ${isCopied ? "copied" : ""}`}
                                    onClick={() => handleCopyRecommendation(rec, idKey)}
                                    title="Copy full recommendation with evidence to clipboard"
                                  >
                                    {isCopied ? (
                                      <>
                                        <Check size={12} className="rec-icon-success" />
                                        <span>Copied!</span>
                                      </>
                                    ) : (
                                      <>
                                        <Copy size={12} />
                                        <span>Copy Action</span>
                                      </>
                                    )}
                                  </button>
                                  <button
                                    type="button"
                                    className="rec-action-btn rec-copilot-btn"
                                    onClick={() => handleAskCopilotRecommendation(rec)}
                                    title="Ask AI Copilot to execute and create tactical plan"
                                  >
                                    <Sparkles size={12} />
                                    <span>Ask Copilot</span>
                                  </button>
                                </div>
                              </div>

                              <h4 className="rec-title">{rec.title}</h4>
                              <p className="rec-action-text">{rec.action}</p>

                              <div className="rec-impact-row">
                                <div className="rec-impact-label">
                                  <TrendingUp size={13} />
                                  <span>Expected Impact:</span>
                                </div>
                                <span className="rec-impact-value">{rec.impact}</span>
                              </div>

                              <div className="rec-evidence-box">
                                <div className="rec-evidence-header">
                                  <Database size={13} className="rec-evidence-icon" />
                                  <span className="rec-evidence-title">Dataset Evidence & Proof</span>
                                </div>
                                <p className="rec-evidence-text">{rec.evidence}</p>
                              </div>
                            </div>
                          );
                        })}
                    </div>
                  </div>
                </div>

                {/* 4. INTERESTING TRENDS */}
                <div className="insight-category-card card-trends">
                  <div className="insight-card-header">
                    <div className="header-icon-title">
                      <div className="category-icon-wrap">
                        <Compass size={18} />
                      </div>
                      <div>
                        <h4 className="category-title">Interesting Trends</h4>
                        <span className="category-subtitle">Correlations & distribution patterns</span>
                      </div>
                    </div>
                    <span className="category-tag">Trends</span>
                  </div>
                  <div className="insight-card-body">
                    <ul className="insight-items-list">
                      {groupedInsights.interestingTrends.map((item, idx) => (
                        <li key={idx} className="insight-item">
                          <BarChart3 size={16} className="item-icon-trends" />
                          <span>{item}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            </div>

            {/* AI DATA COPILOT BANNER / LAUNCHER */}
            <section className="inpage-copilot-banner">
              <div className="inpage-copilot-left">
                <div className="inpage-copilot-icon">
                  <MessageSquare size={24} />
                </div>
                <div>
                  <div className="inpage-copilot-title">AI Data Copilot</div>
                  <div className="inpage-copilot-desc">
                    Chat interactively with your active dataset. Ask natural-language questions, explore patterns, inspect records, and get instant answers with code & visualizations.
                  </div>
                  <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", marginTop: "10px" }}>
                    {SUGGESTED_COPILOT_PROMPTS.map((p, idx) => (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => {
                          setIsCopilotOpen(true);
                          handleSendCopilotMessage(p.prompt);
                        }}
                        style={{
                          background: "#ffffff",
                          border: "1px solid #c7d2fe",
                          borderRadius: "14px",
                          padding: "4px 10px",
                          fontSize: "11.5px",
                          color: "#4338ca",
                          cursor: "pointer",
                          fontWeight: "500",
                          display: "inline-flex",
                          alignItems: "center",
                          gap: "4px"
                        }}
                      >
                        <span>{p.icon}</span>
                        <span>{p.title}</span>
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <button
                type="button"
                className="inpage-copilot-open-btn"
                onClick={() => setIsCopilotOpen(true)}
              >
                <Sparkles size={16} />
                <span>Open Copilot Chat</span>
                <ArrowUpRight size={15} />
              </button>
            </section>

          </div>
        )}

      </main>

      {/* FLOATING COPILOT TRIGGER FAB */}
      {!isCopilotOpen && (
        <button
          type="button"
          className="floating-copilot-trigger"
          onClick={() => setIsCopilotOpen(true)}
          aria-label="Open AI Data Copilot"
        >
          <span className="fab-pulse">
            <MessageSquare size={18} />
          </span>
          <span>AI Copilot</span>
          {copilotMessages.length > 0 && (
            <span
              style={{
                background: "#ffffff",
                color: "#4f46e5",
                fontSize: "11px",
                fontWeight: "700",
                padding: "1px 6px",
                borderRadius: "10px",
                marginLeft: "2px"
              }}
            >
              {copilotMessages.length}
            </span>
          )}
        </button>
      )}

      {/* FLOATING COPILOT CHAT PANEL (ChatGPT Style) */}
      {isCopilotOpen && (
        <aside
          className={`floating-copilot-panel ${isCopilotExpanded ? "expanded" : ""}`}
          aria-label="AI Data Copilot Floating Window"
        >
          {/* Header */}
          <div className="copilot-panel-header">
            <div className="copilot-header-info">
              <div className="copilot-header-avatar">
                <Sparkles size={18} />
              </div>
              <div>
                <div className="copilot-header-title">
                  <span>AI Data Copilot</span>
                </div>
                <span
                  className="copilot-active-pill"
                  title={uploadedDatasets[activeDatasetIndex]?.displayName || "Active Dataset Context"}
                >
                  ● {uploadedDatasets[activeDatasetIndex]?.displayName || "Dataset Active"}
                </span>
              </div>
            </div>

            <div className="copilot-header-controls">
              {copilotMessages.length > 0 && (
                <button
                  type="button"
                  className="copilot-ctrl-btn"
                  onClick={handleClearCopilotChat}
                  title="Clear conversation history"
                >
                  <Trash2 size={14} />
                </button>
              )}
              <button
                type="button"
                className="copilot-ctrl-btn"
                onClick={() => setIsCopilotExpanded((prev) => !prev)}
                title={isCopilotExpanded ? "Collapse panel" : "Expand panel"}
              >
                {isCopilotExpanded ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
              </button>
              <button
                type="button"
                className="copilot-ctrl-btn close"
                onClick={() => setIsCopilotOpen(false)}
                title="Minimize chat"
              >
                <Minus size={15} />
              </button>
            </div>
          </div>

          {/* Chat Scrollable Body */}
          <div className="copilot-panel-body">
            {copilotMessages.length === 0 ? (
              <div className="copilot-empty-state">
                <div className="copilot-empty-icon">
                  <Brain size={28} />
                </div>
                <div className="copilot-empty-title">DataLyze Intelligence</div>
                <div className="copilot-empty-desc">
                  Ask questions about specific records, calculate metrics, explore anomalies, or get actionable data guidance.
                </div>

                <div className="copilot-suggestions-grid">
                  {SUGGESTED_COPILOT_PROMPTS.map((item, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className="copilot-suggestion-card"
                      onClick={() => handleSendCopilotMessage(item.prompt)}
                      disabled={copilotLoading}
                    >
                      <div className="suggestion-card-header">
                        <span>{item.icon}</span>
                        <span>{item.title}</span>
                      </div>
                      <div className="suggestion-card-text">{item.prompt}</div>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              copilotMessages.map((msg, idx) => (
                <div key={idx} className={`chat-message-row ${msg.role}`}>
                  <div className={`chat-avatar ${msg.role === "user" ? "user-avatar" : "assistant-avatar"}`}>
                    {msg.role === "user" ? "You" : <Sparkles size={16} />}
                  </div>
                  <div className="chat-bubble-container">
                    <div className={`chat-bubble ${msg.role === "user" ? "chat-bubble-user" : "chat-bubble-assistant"}`}>
                      {msg.role === "user" ? (
                        <div style={{ whiteSpace: "pre-wrap" }}>{msg.text}</div>
                      ) : (
                        <MarkdownMessage text={msg.text} />
                      )}
                    </div>
                    <div className="chat-meta-bar">
                      <span>{msg.role === "user" ? "You" : "DataLyze Copilot"}</span>
                      {msg.time && <span>• {msg.time}</span>}
                    </div>
                  </div>
                </div>
              ))
            )}

            {/* Typing Indicator */}
            {copilotLoading && (
              <div className="chat-message-row assistant">
                <div className="chat-avatar assistant-avatar">
                  <Sparkles size={16} />
                </div>
                <div className="copilot-typing-bubble">
                  <div className="typing-dots">
                    <span></span>
                    <span></span>
                    <span></span>
                  </div>
                  <span className="typing-status-text">Analyzing dataset & synthesizing answer...</span>
                </div>
              </div>
            )}

            <div ref={copilotEndRef} />
          </div>

          {/* Quick Chips Bar Above Input */}
          <div className="copilot-quick-chips-bar">
            {SUGGESTED_COPILOT_PROMPTS.map((item, idx) => (
              <button
                key={idx}
                type="button"
                className="copilot-quick-chip"
                onClick={() => handleSendCopilotMessage(item.prompt)}
                disabled={copilotLoading}
              >
                <span>{item.icon}</span>
                <span>{item.title}</span>
              </button>
            ))}
          </div>

          {/* Panel Footer & Input */}
          <div className="copilot-panel-footer">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSendCopilotMessage();
              }}
              className="copilot-input-form"
            >
              <input
                type="text"
                className="copilot-text-input"
                placeholder="Ask about your data (e.g., 'What is the top category?')..."
                value={copilotInput}
                onChange={(e) => setCopilotInput(e.target.value)}
                disabled={copilotLoading}
                autoFocus
              />
              <button
                type="submit"
                className="copilot-send-button"
                disabled={copilotLoading || !copilotInput.trim()}
                title="Send message (Enter)"
              >
                {copilotLoading ? (
                  <RefreshCw size={15} style={{ animation: "spin 1s linear infinite" }} />
                ) : (
                  <Send size={15} />
                )}
              </button>
            </form>
          </div>
        </aside>
      )}

      {/* FULLSCREEN CHART MODAL OVERLAY */}
      {isFullscreen && (
        <div className="chart-fullscreen-overlay">
          <div className="chart-fullscreen-dialog" ref={fullscreenContainerRef}>
            <div className="chart-fullscreen-header">
              <div className="chart-fullscreen-title">
                <BarChart3 size={20} style={{ color: "#4f46e5" }} />
                <span>
                  {viewMode === "combined"
                    ? "Combined Multi-Dataset Analytics"
                    : (uploadedDatasets[activeDatasetIndex]?.fileName || "Dataset Analytics")}
                </span>
                <span className="chart-fullscreen-badge">
                  {(chartTypeOverride || (viewMode === "combined" ? "AUTO" : selectedChartType)).toUpperCase()}
                </span>
              </div>
              <button
                type="button"
                className="chart-fullscreen-close-btn"
                onClick={() => setIsFullscreen(false)}
                title="Exit Fullscreen (Esc)"
              >
                <X size={18} />
              </button>
            </div>
            <div className="chart-fullscreen-toolbar">
              {renderToolbar(true)}
            </div>
            <div className="chart-fullscreen-body">
              {viewMode === "combined" ? (
                <ChartErrorBoundary chartType="combined" datasetName="Combined Multi-Dataset">
                  {renderCombinedChart(true)}
                </ChartErrorBoundary>
              ) : renderChart(true)}
            </div>
          </div>
        </div>
      )}

    </div>
  );
}

export default App;