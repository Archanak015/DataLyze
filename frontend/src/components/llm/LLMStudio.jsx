import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart2,
  Bot,
  Check,
  Copy,
  Database,
  Download,
  FileText,
  History,
  Loader2,
  MessageSquare,
  Plus,
  Printer,
  RefreshCw,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  TrendingUp,
} from "lucide-react";
import {
  analyzeLlmTrends,
  deleteLlmConversation,
  explainLlmChart,
  generateLlmRecommendations,
  generateLlmReport,
  getLlmConversation,
  getLlmObservability,
  getLlmProviders,
  listLlmConversations,
  listLlmPrompts,
  sendLlmChat,
  streamLlmChat,
  summarizeLlmDataset,
  updateLlmConfig,
} from "./llmApi";

const SAMPLE_LLM_ROWS = [
  { date: "2026-01-05", region: "North", segment: "Enterprise", customer_id: "C-101", revenue: 28400, cost: 11200, orders: 14, churn_risk: 0.08 },
  { date: "2026-01-18", region: "South", segment: "Growth", customer_id: "C-104", revenue: 14200, cost: 6800, orders: 9, churn_risk: 0.14 },
  { date: "2026-02-04", region: "East", segment: "Enterprise", customer_id: "C-102", revenue: 31900, cost: 12100, orders: 16, churn_risk: 0.05 },
  { date: "2026-02-20", region: "West", segment: "Standard", customer_id: "C-109", revenue: 6400, cost: 3900, orders: 4, churn_risk: 0.34 },
  { date: "2026-03-08", region: "North", segment: "Enterprise", customer_id: "C-101", revenue: 34200, cost: 12900, orders: 17, churn_risk: 0.06 },
  { date: "2026-03-22", region: "South", segment: "Standard", customer_id: "C-112", revenue: 5100, cost: 3400, orders: 3, churn_risk: 0.42 },
  { date: "2026-04-03", region: "East", segment: "Growth", customer_id: "C-105", revenue: 16800, cost: 7400, orders: 11, churn_risk: 0.12 },
  { date: "2026-04-19", region: "West", segment: "Enterprise", customer_id: "C-103", revenue: 41500, cost: 15200, orders: 21, churn_risk: 0.04 },
  { date: "2026-05-06", region: "South", segment: "Growth", customer_id: "C-104", revenue: 11300, cost: 6200, orders: 7, churn_risk: 0.25 },
  { date: "2026-05-24", region: "North", segment: "Standard", customer_id: "C-115", revenue: 4200, cost: 3100, orders: 2, churn_risk: 0.49 },
  { date: "2026-06-09", region: "West", segment: "Enterprise", customer_id: "C-103", revenue: 46800, cost: 16500, orders: 23, churn_risk: 0.03 },
  { date: "2026-06-21", region: "East", segment: "Growth", customer_id: "C-105", revenue: 19400, cost: 8100, orders: 12, churn_risk: 0.11 },
];

const SUGGESTED_PROMPTS = [
  "Summarize this dataset",
  "Explain this chart",
  "Why did revenue decrease?",
  "Which customers are most valuable?",
  "Find unusual trends",
  "Suggest improvements",
  "Explain anomalies",
  "Create executive summary",
];

const REPORT_TYPES = [
  { id: "executive_summary", label: "Executive Summary" },
  { id: "business_report", label: "Business Report" },
  { id: "data_quality_report", label: "Data Quality Report" },
  { id: "kpi_report", label: "KPI Report" },
  { id: "trend_report", label: "Trend Report" },
];

const CHART_TYPES = ["bar", "line", "area", "pie", "scatter", "histogram", "box", "heatmap"];

const INSIGHT_FOCUSES = [
  { id: "revenue", label: "Revenue & Margins" },
  { id: "customers", label: "Customer Behavior" },
  { id: "sales", label: "Sales & Segments" },
  { id: "kpi", label: "KPI Drivers" },
  { id: "anomalies", label: "Anomaly & Risk Scan" },
];

function CodeSnippet({ language, code }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    if (typeof navigator !== "undefined" && navigator.clipboard) {
      navigator.clipboard.writeText(code).catch(() => {});
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    }
  };

  return (
    <div className="llm-code-block">
      <div className="llm-code-header">
        <span>{language || "code"}</span>
        <button type="button" className="llm-copy-btn" onClick={handleCopy}>
          {copied ? <Check size={12} /> : <Copy size={12} />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
    </div>
  );
}

function renderInlineFormatting(text) {
  const parts = String(text || "").split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`")) {
      return (
        <code key={idx} className="llm-inline-code">
          {part.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

function MarkdownRenderer({ content }) {
  const raw = String(content || "");
  if (!raw.trim()) return null;

  const segments = raw.split(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g);
  const rendered = [];

  for (let i = 0; i < segments.length; i += 3) {
    const textChunk = segments[i] || "";
    const lines = textChunk.split("\n");
    lines.forEach((line, lineIdx) => {
      const trimmed = line.trim();
      const key = `t-${i}-${lineIdx}`;
      if (!trimmed) {
        rendered.push(<div key={key} className="llm-md-spacer" />);
      } else if (trimmed.startsWith("### ")) {
        rendered.push(<h4 key={key} className="llm-md-h4">{renderInlineFormatting(trimmed.slice(4))}</h4>);
      } else if (trimmed.startsWith("## ")) {
        rendered.push(<h3 key={key} className="llm-md-h3">{renderInlineFormatting(trimmed.slice(3))}</h3>);
      } else if (trimmed.startsWith("# ")) {
        rendered.push(<h2 key={key} className="llm-md-h2">{renderInlineFormatting(trimmed.slice(2))}</h2>);
      } else if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
        rendered.push(
          <div key={key} className="llm-md-bullet">
            <span className="llm-md-dot">•</span>
            <span>{renderInlineFormatting(trimmed.slice(2))}</span>
          </div>
        );
      } else if (/^\d+\.\s/.test(trimmed)) {
        const match = trimmed.match(/^(\d+\.)\s(.*)$/);
        rendered.push(
          <div key={key} className="llm-md-bullet">
            <span className="llm-md-num">{match[1]}</span>
            <span>{renderInlineFormatting(match[2])}</span>
          </div>
        );
      } else if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
        rendered.push(
          <div key={key} className="llm-md-table-row">
            <code>{trimmed}</code>
          </div>
        );
      } else {
        rendered.push(<p key={key} className="llm-md-p">{renderInlineFormatting(trimmed)}</p>);
      }
    });

    if (i + 2 < segments.length) {
      rendered.push(
        <CodeSnippet key={`c-${i}`} language={segments[i + 1] || "text"} code={segments[i + 2]} />
      );
    }
  }

  return <div className="llm-markdown">{rendered}</div>;
}

function CitationChips({ citations }) {
  if (!Array.isArray(citations) || citations.length === 0) return null;
  return (
    <div className="llm-citations">
      {citations.map((cite, idx) => {
        const label =
          typeof cite === "string"
            ? cite
            : `[${cite.source || "Source"}: ${cite.detail || ""}]`;
        return (
          <span key={idx} className="llm-citation-pill" title={label}>
            {label}
          </span>
        );
      })}
    </div>
  );
}

export default function LLMStudio({ activeDataset, activeChart }) {
  const [activeTab, setActiveTab] = useState("chat");
  const [useSampleDataset, setUseSampleDataset] = useState(!activeDataset?.rows?.length);

  // Provider & Model state
  const [providers, setProviders] = useState([]);
  const [models, setModels] = useState([]);
  const [selectedProvider, setSelectedProvider] = useState("ollama");
  const [selectedModel, setSelectedModel] = useState("llama3");
  const [temperature, setTemperature] = useState(0.2);
  const [maxTokens, setMaxTokens] = useState(1200);
  const [configSaving, setConfigSaving] = useState(false);
  const [configNotice, setConfigNotice] = useState("");

  // Chat state
  const [sessionId, setSessionId] = useState(`session_${Date.now().toString(36)}`);
  const [conversations, setConversations] = useState([]);
  const [messages, setMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [streamEnabled, setStreamEnabled] = useState(true);
  const [chatLoading, setChatLoading] = useState(false);
  const chatEndRef = useRef(null);

  // Feature tab state
  const [summaryResult, setSummaryResult] = useState(null);
  const [summaryLoading, setSummaryLoading] = useState(false);

  const [chartType, setChartType] = useState(activeChart?.chartType || "bar");
  const [chartX, setChartX] = useState(activeChart?.xColumn || "region");
  const [chartY, setChartY] = useState(activeChart?.yColumn || "revenue");
  const [chartResult, setChartResult] = useState(null);
  const [chartLoading, setChartLoading] = useState(false);

  const [insightFocus, setInsightFocus] = useState("revenue");
  const [insightResult, setInsightResult] = useState(null);
  const [insightLoading, setInsightLoading] = useState(false);

  const [reportType, setReportType] = useState("executive_summary");
  const [reportResult, setReportResult] = useState(null);
  const [reportLoading, setReportLoading] = useState(false);

  const [observability, setObservability] = useState(null);
  const [prompts, setPrompts] = useState([]);
  const [obsLoading, setObsLoading] = useState(false);

  const [error, setError] = useState("");

  // Dataset resolution
  const activeRows = useMemo(() => {
    if (!useSampleDataset && activeDataset?.rows?.length) {
      return activeDataset.rows;
    }
    return SAMPLE_LLM_ROWS;
  }, [useSampleDataset, activeDataset]);

  const activeColumns = useMemo(() => {
    if (activeRows.length > 0) return Object.keys(activeRows[0]);
    return [];
  }, [activeRows]);

  const activeDatasetName =
    !useSampleDataset && activeDataset?.name ? activeDataset.name : "sample_enterprise_sales";

  const buildDatasetPayload = useCallback(() => {
    if (!useSampleDataset && activeDataset?.datasetId) {
      return {
        datasetId: activeDataset.datasetId,
        collectionName: activeDataset.collectionName,
        datasetName: activeDatasetName,
      };
    }
    return {
      rows: activeRows.slice(0, 1500),
      datasetName: activeDatasetName,
    };
  }, [useSampleDataset, activeDataset, activeDatasetName, activeRows]);

  useEffect(() => {
    if (activeDataset?.rows?.length) {
      setUseSampleDataset(false);
    }
  }, [activeDataset]);

  useEffect(() => {
    if (activeChart?.chartType) setChartType(activeChart.chartType);
    if (activeChart?.xColumn) setChartX(activeChart.xColumn);
    if (activeChart?.yColumn) setChartY(activeChart.yColumn);
  }, [activeChart]);

  useEffect(() => {
    if (activeColumns.length > 0) {
      if (!activeColumns.includes(chartX)) setChartX(activeColumns[0]);
      if (!activeColumns.includes(chartY)) {
        setChartY(activeColumns[1] || activeColumns[0]);
      }
    }
  }, [activeColumns, chartX, chartY]);

  const loadMeta = useCallback(async () => {
    try {
      const [provRes, convRes] = await Promise.all([
        getLlmProviders(),
        listLlmConversations(),
      ]);
      setProviders(provRes.providers || []);
      setModels(provRes.models || []);
      if (provRes.active) {
        setSelectedProvider(provRes.active.provider || "ollama");
        setSelectedModel(provRes.active.model || "llama3");
        if (provRes.active.temperature !== undefined) setTemperature(provRes.active.temperature);
        if (provRes.active.max_tokens !== undefined) setMaxTokens(provRes.active.max_tokens);
      }
      setConversations(convRes.conversations || []);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    loadMeta();
  }, [loadMeta]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, chatLoading]);

  const loadObservabilityAndPrompts = useCallback(async () => {
    setObsLoading(true);
    try {
      const [obsRes, promptRes] = await Promise.all([
        getLlmObservability(),
        listLlmPrompts(),
      ]);
      setObservability(obsRes);
      setPrompts(promptRes.templates || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setObsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (activeTab === "observability") {
      loadObservabilityAndPrompts();
    }
  }, [activeTab, loadObservabilityAndPrompts]);

  const handleSaveConfig = async () => {
    setConfigSaving(true);
    setError("");
    setConfigNotice("");
    try {
      const res = await updateLlmConfig({
        provider: selectedProvider,
        model: selectedModel,
        temperature: Number(temperature),
        maxTokens: Number(maxTokens),
      });
      setConfigNotice(
        `Active: ${res.active?.provider || selectedProvider} / ${res.active?.model || selectedModel}`
      );
      setTimeout(() => setConfigNotice(""), 3000);
    } catch (err) {
      setError(err.message);
    } finally {
      setConfigSaving(false);
    }
  };

  const handleNewConversation = () => {
    setSessionId(`session_${Date.now().toString(36)}`);
    setMessages([]);
    setError("");
  };

  const handleSelectConversation = async (sid) => {
    setError("");
    try {
      const res = await getLlmConversation(sid);
      setSessionId(sid);
      setMessages(res.conversation?.messages || res.messages || []);
      setActiveTab("chat");
    } catch (err) {
      setError(err.message);
    }
  };

  const handleDeleteConversation = async (sid, e) => {
    e.stopPropagation();
    try {
      await deleteLlmConversation(sid);
      const next = conversations.filter((c) => c.session_id !== sid);
      setConversations(next);
      if (sid === sessionId) {
        handleNewConversation();
      }
    } catch (err) {
      setError(err.message);
    }
  };

  const submitChatQuestion = async (questionText) => {
    const trimmed = String(questionText || chatInput).trim();
    if (!trimmed || chatLoading) return;

    setError("");
    setChatInput("");
    setChatLoading(true);

    const userMsg = {
      role: "user",
      content: trimmed,
      timestamp: new Date().toISOString(),
    };
    const assistantPlaceholder = {
      role: "assistant",
      content: "",
      citations: [],
      telemetry: null,
      security: null,
      provider: selectedProvider,
      model: selectedModel,
      streaming: streamEnabled,
    };

    setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);

    const payload = {
      ...buildDatasetPayload(),
      question: trimmed,
      sessionId,
      provider: selectedProvider,
      model: selectedModel,
      chartContext: {
        chartType,
        xColumn: chartX,
        yColumn: chartY,
      },
    };

    try {
      if (streamEnabled) {
        let accumulated = "";
        await streamLlmChat(payload, {
          onMeta: (meta) => {
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === "assistant") {
                copy[copy.length - 1] = {
                  ...last,
                  provider: meta.provider || last.provider,
                  model: meta.model || last.model,
                  citations: meta.citations || last.citations || [],
                  security: meta.security || last.security,
                };
              }
              return copy;
            });
          },
          onDelta: (delta) => {
            accumulated += delta;
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === "assistant") {
                copy[copy.length - 1] = { ...last, content: accumulated };
              }
              return copy;
            });
          },
          onDone: (done) => {
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === "assistant") {
                copy[copy.length - 1] = {
                  ...last,
                  content: done.answer || accumulated,
                  citations: done.citations || last.citations || [],
                  telemetry: done.telemetry || null,
                  provider: done.provider || last.provider,
                  model: done.model || last.model,
                  used_fallback: done.used_fallback ?? last.used_fallback,
                  streaming: false,
                };
              }
              return copy;
            });
          },
        });
      } else {
        const res = await sendLlmChat(payload);
        setMessages((prev) => {
          const copy = [...prev];
          copy[copy.length - 1] = {
            role: "assistant",
            content: res.answer,
            citations: res.citations || [],
            telemetry: res.telemetry || null,
            security: res.security || null,
            provider: res.provider,
            model: res.model,
            used_fallback: res.used_fallback,
            streaming: false,
          };
          return copy;
        });
      }
      const convList = await listLlmConversations();
      setConversations(convList.conversations || []);
    } catch (err) {
      setError(err.message || "Chat request failed");
      setMessages((prev) => {
        const copy = [...prev];
        const last = copy[copy.length - 1];
        if (last && last.role === "assistant" && !last.content) {
          copy[copy.length - 1] = {
            ...last,
            content: `Error: ${err.message || "LLM request failed"}`,
            streaming: false,
          };
        }
        return copy;
      });
    } finally {
      setChatLoading(false);
    }
  };

  const handleSummarize = async () => {
    setSummaryLoading(true);
    setError("");
    try {
      const res = await summarizeLlmDataset({
        ...buildDatasetPayload(),
        provider: selectedProvider,
        model: selectedModel,
      });
      setSummaryResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setSummaryLoading(false);
    }
  };

  const handleExplainChart = async () => {
    setChartLoading(true);
    setError("");
    try {
      const res = await explainLlmChart({
        ...buildDatasetPayload(),
        chartType,
        xColumn: chartX,
        yColumn: chartY,
        provider: selectedProvider,
        model: selectedModel,
      });
      setChartResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setChartLoading(false);
    }
  };

  const handleGenerateInsights = async (mode = "trends") => {
    setInsightLoading(true);
    setError("");
    try {
      const fn = mode === "recommendations" ? generateLlmRecommendations : analyzeLlmTrends;
      const res = await fn({
        ...buildDatasetPayload(),
        focus: insightFocus,
        provider: selectedProvider,
        model: selectedModel,
      });
      setInsightResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setInsightLoading(false);
    }
  };

  const handleGenerateReport = async () => {
    setReportLoading(true);
    setError("");
    try {
      const res = await generateLlmReport({
        ...buildDatasetPayload(),
        reportType,
        provider: selectedProvider,
        model: selectedModel,
      });
      setReportResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setReportLoading(false);
    }
  };

  const handleDownloadMarkdownReport = () => {
    if (!reportResult?.report_markdown) return;
    const blob = new Blob([reportResult.report_markdown], {
      type: "text/markdown;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `datalyze-${reportResult.report_type || "report"}.md`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  const handlePrintPdfReport = () => {
    if (!reportResult?.report_markdown) return;
    const printWin = window.open("", "_blank", "width=900,height=700");
    if (!printWin) return;
    const safeText = reportResult.report_markdown
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
    printWin.document.write(`
      <html>
        <head>
          <title>DataLyze AI Report - ${reportResult.report_type}</title>
          <style>
            body { font-family: system-ui, -apple-system, sans-serif; padding: 36px; color: #0f172a; line-height: 1.6; }
            pre { white-space: pre-wrap; font-family: inherit; }
          </style>
        </head>
        <body>
          <pre>${safeText}</pre>
          <script>window.onload = function() { window.print(); };</script>
        </body>
      </html>
    `);
    printWin.document.close();
  };

  return (
    <section className="source-panel llm-studio-root" id="llm-studio-panel">
      <style>{`
        .llm-studio-root { margin-top: 18px; }
        .llm-header-row { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
        .llm-pill-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
        .llm-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #eef2ff; color: #4338ca; border: 1px solid #c7d2fe; }
        .llm-pill.green { background: #ecfdf5; color: #047857; border-color: #a7f3d0; }
        .llm-btn { padding: 8px 14px; border-radius: 8px; border: 1px solid #cbd5e1; background: #ffffff; color: #0f172a; font-size: 12.5px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; transition: all 0.15s ease; }
        .llm-btn:hover { border-color: #6366f1; color: #4338ca; }
        .llm-btn.primary { background: #4f46e5; border-color: #4f46e5; color: #ffffff; }
        .llm-btn.primary:hover { background: #4338ca; color: #ffffff; }
        .llm-btn.active { background: #0f766e; border-color: #0f766e; color: #ffffff; }
        .llm-btn:disabled { opacity: 0.6; cursor: not-allowed; }
        .llm-config-bar { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; padding: 12px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; margin-bottom: 14px; align-items: end; }
        .llm-field label { display: block; font-size: 11px; font-weight: 700; text-transform: uppercase; color: #475569; margin-bottom: 4px; }
        .llm-field select, .llm-field input { width: 100%; padding: 7px 10px; border-radius: 7px; border: 1px solid #cbd5e1; font-size: 13px; background: #ffffff; color: #0f172a; }
        .llm-tabs { display: flex; gap: 8px; flex-wrap: wrap; border-bottom: 1px solid #e2e8f0; padding-bottom: 10px; margin-bottom: 16px; }
        .llm-tab-btn { padding: 8px 13px; border-radius: 8px; border: 1px solid #e2e8f0; background: #f8fafc; color: #334155; font-size: 13px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
        .llm-tab-btn.active { background: #4f46e5; border-color: #4f46e5; color: #ffffff; }
        .llm-chat-layout { display: grid; grid-template-columns: 240px 1fr; gap: 14px; min-height: 480px; }
        @media (max-width: 860px) { .llm-chat-layout { grid-template-columns: 1fr; } }
        .llm-history-sidebar { border: 1px solid #e2e8f0; border-radius: 10px; background: #f8fafc; padding: 10px; display: flex; flex-direction: column; gap: 8px; max-height: 540px; overflow-y: auto; }
        .llm-history-item { padding: 8px 9px; border-radius: 8px; border: 1px solid #e2e8f0; background: #ffffff; cursor: pointer; display: flex; justify-content: space-between; align-items: flex-start; gap: 6px; }
        .llm-history-item.active { border-color: #4f46e5; background: #eef2ff; }
        .llm-history-title { font-size: 12px; font-weight: 600; color: #0f172a; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 155px; }
        .llm-history-meta { font-size: 11px; color: #64748b; margin-top: 2px; }
        .llm-chat-main { border: 1px solid #e2e8f0; border-radius: 10px; background: #ffffff; display: flex; flex-direction: column; min-height: 480px; max-height: 580px; }
        .llm-suggested-strip { display: flex; gap: 6px; flex-wrap: wrap; padding: 10px 12px; border-bottom: 1px solid #e2e8f0; background: #f8fafc; }
        .llm-chip-btn { padding: 5px 10px; border-radius: 999px; border: 1px solid #c7d2fe; background: #ffffff; color: #4338ca; font-size: 11.5px; font-weight: 600; cursor: pointer; }
        .llm-chip-btn:hover { background: #eef2ff; }
        .llm-messages { flex: 1; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 12px; }
        .llm-msg { max-width: 88%; padding: 11px 14px; border-radius: 11px; font-size: 13.5px; line-height: 1.5; }
        .llm-msg.user { align-self: flex-end; background: #4f46e5; color: #ffffff; }
        .llm-msg.assistant { align-self: flex-start; background: #f8fafc; border: 1px solid #e2e8f0; color: #0f172a; width: 100%; }
        .llm-msg-meta { display: flex; gap: 8px; flex-wrap: wrap; font-size: 11px; color: #64748b; margin-top: 8px; padding-top: 6px; border-top: 1px dashed #e2e8f0; }
        .llm-citations { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
        .llm-citation-pill { font-size: 11px; padding: 3px 8px; border-radius: 6px; background: #ecfeff; color: #0e7490; border: 1px solid #a5f3fc; font-weight: 600; }
        .llm-chat-input-row { display: flex; gap: 8px; padding: 10px 12px; border-top: 1px solid #e2e8f0; background: #f8fafc; align-items: center; }
        .llm-chat-input-row input { flex: 1; padding: 9px 12px; border-radius: 8px; border: 1px solid #cbd5e1; font-size: 13.5px; }
        .llm-card { border: 1px solid #e2e8f0; border-radius: 10px; background: #ffffff; padding: 16px; margin-bottom: 14px; }
        .llm-kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 14px; }
        .llm-kpi { padding: 12px; border-radius: 9px; border: 1px solid #e2e8f0; background: #f8fafc; }
        .llm-kpi-label { font-size: 11px; font-weight: 700; color: #64748b; text-transform: uppercase; }
        .llm-kpi-value { font-size: 19px; font-weight: 800; color: #0f172a; margin-top: 3px; }
        .llm-code-block { border: 1px solid #1e293b; border-radius: 8px; overflow: hidden; margin: 8px 0; background: #0f172a; color: #e2e8f0; }
        .llm-code-header { display: flex; justify-content: space-between; align-items: center; padding: 5px 10px; background: #1e293b; font-size: 11px; font-weight: 700; color: #94a3b8; }
        .llm-copy-btn { background: transparent; border: none; color: #cbd5e1; cursor: pointer; display: inline-flex; align-items: center; gap: 4px; font-size: 11px; }
        .llm-code-block pre { margin: 0; padding: 10px 12px; overflow-x: auto; font-size: 12px; }
        .llm-inline-code { background: #e2e8f0; color: #0f172a; padding: 1px 5px; border-radius: 4px; font-size: 12px; }
        .llm-md-h2 { font-size: 17px; margin: 10px 0 6px; color: #0f172a; }
        .llm-md-h3 { font-size: 15px; margin: 8px 0 4px; color: #1e293b; }
        .llm-md-h4 { font-size: 13.5px; margin: 6px 0 3px; color: #334155; }
        .llm-md-p { margin: 4px 0; }
        .llm-md-bullet { display: flex; gap: 7px; margin: 3px 0; }
        .llm-md-dot { color: #4f46e5; font-weight: 800; }
        .llm-md-num { color: #4f46e5; font-weight: 700; }
        .llm-md-spacer { height: 5px; }
        .llm-error-banner { padding: 10px 13px; border-radius: 8px; background: #fef2f2; border: 1px solid #fecaca; color: #b91c1c; font-size: 13px; margin-bottom: 12px; display: flex; align-items: center; gap: 8px; }
      `}</style>

      <div className="llm-header-row">
        <div>
          <h2 style={{ margin: 0, display: "flex", alignItems: "center", gap: 8 }}>
            <Bot size={22} color="#4f46e5" />
            AI Analyst & LLM Integration Studio
          </h2>
          <p style={{ margin: "4px 0 0", color: "#64748b", fontSize: 13 }}>
            Conversational AI Copilot, dataset summaries, chart explanations, executive reports, and multi-provider routing.
          </p>
        </div>

        <div className="llm-pill-row">
          <span className="llm-pill">
            <Database size={13} />
            {activeDatasetName} ({activeRows.length} rows)
          </span>
          <span className="llm-pill green">
            <ShieldCheck size={13} />
            Prompt Guard & Redaction Active
          </span>
          {activeDataset?.rows?.length > 0 && (
            <button
              type="button"
              className={`llm-btn ${useSampleDataset ? "active" : ""}`}
              onClick={() => setUseSampleDataset((v) => !v)}
            >
              {useSampleDataset ? "Using Built-in Sample" : "Use Sample Dataset"}
            </button>
          )}
        </div>
      </div>

      {/* Multi-Provider & Model Configuration Bar */}
      <div className="llm-config-bar">
        <div className="llm-field">
          <label htmlFor="llm-provider-select">LLM Provider</label>
          <select
            id="llm-provider-select"
            value={selectedProvider}
            onChange={(e) => setSelectedProvider(e.target.value)}
          >
            {(providers.length > 0
              ? providers
              : [
                  { id: "ollama", name: "Ollama Local", configured: true },
                  { id: "openai_compatible", name: "OpenAI-Compatible API", configured: false },
                  { id: "huggingface", name: "Hugging Face Inference", configured: false },
                  { id: "gguf", name: "Local GGUF", configured: false },
                  { id: "gemini", name: "Google Gemini", configured: false },
                  { id: "grounded_analyst", name: "Grounded Deterministic", configured: true },
                ]
            ).map((p) => (
              <option key={p.id} value={p.id}>
                {p.name || p.label} {(p.configured ?? p.available) ? "(Configured)" : "(Fallback Ready)"}
              </option>
            ))}
          </select>
        </div>

        <div className="llm-field">
          <label htmlFor="llm-model-select">Model Family</label>
          <select
            id="llm-model-select"
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
          >
            {(models.length > 0
              ? models
              : [
                  { id: "llama3", label: "Llama 3 (Meta)" },
                  { id: "gemma", label: "Gemma (Google)" },
                  { id: "mistral", label: "Mistral (Mistral AI)" },
                  { id: "phi", label: "Phi-3 (Microsoft)" },
                  { id: "qwen", label: "Qwen 2.5 (Alibaba)" },
                ]
            ).map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </div>

        <div className="llm-field">
          <label htmlFor="llm-temp-input">Temperature ({temperature})</label>
          <input
            id="llm-temp-input"
            type="number"
            min="0"
            max="1"
            step="0.05"
            value={temperature}
            onChange={(e) => setTemperature(e.target.value)}
          />
        </div>

        <div className="llm-field">
          <label htmlFor="llm-maxtokens-input">Max Tokens</label>
          <input
            id="llm-maxtokens-input"
            type="number"
            min="128"
            max="8192"
            step="64"
            value={maxTokens}
            onChange={(e) => setMaxTokens(e.target.value)}
          />
        </div>

        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <button
            type="button"
            className="llm-btn primary"
            onClick={handleSaveConfig}
            disabled={configSaving}
          >
            {configSaving ? <Loader2 size={14} className="spin" /> : <Check size={14} />}
            Apply Model
          </button>
          {configNotice && (
            <span style={{ fontSize: 11.5, color: "#047857", fontWeight: 600 }}>
              {configNotice}
            </span>
          )}
        </div>
      </div>

      {error && (
        <div className="llm-error-banner">
          <AlertTriangle size={16} />
          <span>{error}</span>
        </div>
      )}

      {/* Navigation Tabs */}
      <div className="llm-tabs">
        <button
          type="button"
          className={`llm-tab-btn ${activeTab === "chat" ? "active" : ""}`}
          onClick={() => setActiveTab("chat")}
        >
          <MessageSquare size={15} />
          AI Copilot Chat
        </button>
        <button
          type="button"
          className={`llm-tab-btn ${activeTab === "summarize" ? "active" : ""}`}
          onClick={() => setActiveTab("summarize")}
        >
          <Sparkles size={15} />
          Dataset Analysis
        </button>
        <button
          type="button"
          className={`llm-tab-btn ${activeTab === "chart" ? "active" : ""}`}
          onClick={() => setActiveTab("chart")}
        >
          <BarChart2 size={15} />
          Explain Chart
        </button>
        <button
          type="button"
          className={`llm-tab-btn ${activeTab === "insights" ? "active" : ""}`}
          onClick={() => setActiveTab("insights")}
        >
          <TrendingUp size={15} />
          Business Insights
        </button>
        <button
          type="button"
          className={`llm-tab-btn ${activeTab === "reports" ? "active" : ""}`}
          onClick={() => setActiveTab("reports")}
        >
          <FileText size={15} />
          AI Reports
        </button>
        <button
          type="button"
          className={`llm-tab-btn ${activeTab === "observability" ? "active" : ""}`}
          onClick={() => setActiveTab("observability")}
        >
          <Activity size={15} />
          Observability & Prompts
        </button>
      </div>

      {/* TAB 1: CONVERSATIONAL AI COPILOT */}
      {activeTab === "chat" && (
        <div className="llm-chat-layout">
          <aside className="llm-history-sidebar">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontSize: 12, fontWeight: 700, color: "#334155", display: "flex", alignItems: "center", gap: 5 }}>
                <History size={14} />
                Conversations
              </span>
              <button type="button" className="llm-btn" style={{ padding: "4px 8px", fontSize: 11.5 }} onClick={handleNewConversation}>
                <Plus size={12} /> New
              </button>
            </div>

            {conversations.length === 0 ? (
              <div style={{ fontSize: 12, color: "#64748b", padding: "8px 4px" }}>
                No saved conversations yet. Start asking questions on the right.
              </div>
            ) : (
              conversations.map((conv) => (
                <div
                  key={conv.session_id}
                  className={`llm-history-item ${conv.session_id === sessionId ? "active" : ""}`}
                  onClick={() => handleSelectConversation(conv.session_id)}
                >
                  <div>
                    <div className="llm-history-title">{conv.title || conv.last_question || conv.dataset_name}</div>
                    <div className="llm-history-meta">
                      {conv.message_count ?? conv.turn_count ?? 0} msgs · {conv.total_tokens || 0} tok
                    </div>
                  </div>
                  <button
                    type="button"
                    className="llm-copy-btn"
                    style={{ color: "#ef4444" }}
                    onClick={(e) => handleDeleteConversation(conv.session_id, e)}
                    title="Delete conversation"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              ))
            )}
          </aside>

          <div className="llm-chat-main">
            <div className="llm-suggested-strip">
              {SUGGESTED_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className="llm-chip-btn"
                  disabled={chatLoading}
                  onClick={() => submitChatQuestion(prompt)}
                >
                  {prompt}
                </button>
              ))}
            </div>

            <div className="llm-messages">
              {messages.length === 0 && (
                <div style={{ margin: "auto", textAlign: "center", maxWidth: 460, color: "#64748b" }}>
                  <Bot size={32} color="#4f46e5" style={{ marginBottom: 8 }} />
                  <div style={{ fontWeight: 700, color: "#0f172a", marginBottom: 4 }}>
                    Ask DataLyze AI Copilot anything about {activeDatasetName}
                  </div>
                  <div style={{ fontSize: 12.5 }}>
                    Click a suggested prompt above or type your own business question. Responses stream live with grounded citations.
                  </div>
                </div>
              )}

              {messages.map((msg, idx) => (
                <div key={idx} className={`llm-msg ${msg.role}`}>
                  {msg.role === "user" ? (
                    <div>{msg.content}</div>
                  ) : (
                    <div>
                      <MarkdownRenderer content={msg.content || (msg.streaming ? "Thinking..." : "")} />
                      <CitationChips citations={msg.citations} />
                      <div className="llm-msg-meta">
                        <span>Provider: {msg.provider || selectedProvider}</span>
                        <span>Model: {msg.model || selectedModel}</span>
                        {msg.telemetry && (
                          <>
                            <span>Tokens: {msg.telemetry.total_tokens || 0}</span>
                            <span>Latency: {Math.round(msg.telemetry.latency_ms || 0)}ms</span>
                          </>
                        )}
                        {msg.security?.injection_detected && (
                          <span style={{ color: "#b45309", fontWeight: 700 }}>
                            Prompt injection guard triggered
                          </span>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              ))}
              <div ref={chatEndRef} />
            </div>

            <form
              className="llm-chat-input-row"
              onSubmit={(e) => {
                e.preventDefault();
                submitChatQuestion(chatInput);
              }}
            >
              <label style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 12, color: "#475569", whiteSpace: "nowrap" }}>
                <input
                  type="checkbox"
                  checked={streamEnabled}
                  onChange={(e) => setStreamEnabled(e.target.checked)}
                />
                Stream
              </label>
              <input
                type="text"
                placeholder="Ask a question about revenue, anomalies, KPIs, or charts..."
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                disabled={chatLoading}
              />
              <button type="submit" className="llm-btn primary" disabled={chatLoading || !chatInput.trim()}>
                {chatLoading ? <Loader2 size={14} className="spin" /> : <Send size={14} />}
                Send
              </button>
            </form>
          </div>
        </div>
      )}

      {/* TAB 2: AI DATASET ANALYSIS */}
      {activeTab === "summarize" && (
        <div className="llm-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12, flexWrap: "wrap", gap: 10 }}>
            <div>
              <h3 style={{ margin: 0 }}>Automatic Dataset Summary & Quality Audit</h3>
              <p style={{ margin: "2px 0 0", fontSize: 12.5, color: "#64748b" }}>
                Generates column descriptions, missing-value explanation, statistical profile, and key correlations.
              </p>
            </div>
            <button type="button" className="llm-btn primary" onClick={handleSummarize} disabled={summaryLoading}>
              {summaryLoading ? <Loader2 size={14} className="spin" /> : <Sparkles size={14} />}
              Summarize Dataset
            </button>
          </div>

          {summaryResult && (
            <>
              <div className="llm-kpi-grid">
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Rows</div>
                  <div className="llm-kpi-value">{summaryResult.grounded_profile?.rows ?? summaryResult.grounded_profile?.row_count ?? "-"}</div>
                </div>
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Columns</div>
                  <div className="llm-kpi-value">{summaryResult.grounded_profile?.columns ?? summaryResult.grounded_profile?.column_count ?? "-"}</div>
                </div>
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Completeness</div>
                  <div className="llm-kpi-value">{summaryResult.grounded_profile?.completeness_pct ?? 100}%</div>
                </div>
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Provider / Latency</div>
                  <div className="llm-kpi-value" style={{ fontSize: 14 }}>
                    {summaryResult.provider} · {Math.round(summaryResult.telemetry?.latency_ms || 0)}ms
                  </div>
                </div>
              </div>
              <MarkdownRenderer content={summaryResult.summary_markdown} />
              <CitationChips citations={summaryResult.citations} />
            </>
          )}
        </div>
      )}

      {/* TAB 3: CHART EXPLANATION */}
      {activeTab === "chart" && (
        <div className="llm-card">
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))", gap: 10, marginBottom: 14, alignItems: "end" }}>
            <div className="llm-field">
              <label htmlFor="llm-chart-type">Chart Type</label>
              <select id="llm-chart-type" value={chartType} onChange={(e) => setChartType(e.target.value)}>
                {CHART_TYPES.map((ct) => (
                  <option key={ct} value={ct}>{ct.toUpperCase()}</option>
                ))}
              </select>
            </div>
            <div className="llm-field">
              <label htmlFor="llm-chart-x">X / Dimension Column</label>
              <select id="llm-chart-x" value={chartX} onChange={(e) => setChartX(e.target.value)}>
                {activeColumns.map((col) => (
                  <option key={col} value={col}>{col}</option>
                ))}
              </select>
            </div>
            <div className="llm-field">
              <label htmlFor="llm-chart-y">Y / Metric Column</label>
              <select id="llm-chart-y" value={chartY} onChange={(e) => setChartY(e.target.value)}>
                {activeColumns.map((col) => (
                  <option key={col} value={col}>{col}</option>
                ))}
              </select>
            </div>
            <div>
              <button type="button" className="llm-btn primary" onClick={handleExplainChart} disabled={chartLoading}>
                {chartLoading ? <Loader2 size={14} className="spin" /> : <BarChart2 size={14} />}
                Explain Chart
              </button>
            </div>
          </div>

          {chartResult && (
            <div>
              <MarkdownRenderer content={chartResult.explanation} />
              <div className="llm-kpi-grid" style={{ marginTop: 12 }}>
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Trend Summary</div>
                  <div style={{ fontSize: 12.5, marginTop: 4, color: "#1e293b" }}>{chartResult.trend_summary}</div>
                </div>
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Outliers</div>
                  <div style={{ fontSize: 12.5, marginTop: 4, color: "#1e293b" }}>{chartResult.outlier_explanation}</div>
                </div>
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Correlations</div>
                  <div style={{ fontSize: 12.5, marginTop: 4, color: "#1e293b" }}>{chartResult.correlation_explanation}</div>
                </div>
              </div>
              {Array.isArray(chartResult.suggested_actions) && chartResult.suggested_actions.length > 0 && (
                <div style={{ marginTop: 10 }}>
                  <strong style={{ fontSize: 12.5 }}>Suggested Next Actions:</strong>
                  <ul style={{ margin: "6px 0 0", paddingLeft: 18, fontSize: 13 }}>
                    {chartResult.suggested_actions.map((act, i) => (
                      <li key={i}>{act}</li>
                    ))}
                  </ul>
                </div>
              )}
              <CitationChips citations={chartResult.citations} />
            </div>
          )}
        </div>
      )}

      {/* TAB 4: AI BUSINESS INSIGHTS */}
      {activeTab === "insights" && (
        <div className="llm-card">
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "end", marginBottom: 14 }}>
            <div className="llm-field" style={{ minWidth: 210 }}>
              <label htmlFor="llm-insight-focus">Business Focus Area</label>
              <select
                id="llm-insight-focus"
                value={insightFocus}
                onChange={(e) => setInsightFocus(e.target.value)}
              >
                {INSIGHT_FOCUSES.map((f) => (
                  <option key={f.id} value={f.id}>{f.label}</option>
                ))}
              </select>
            </div>
            <button type="button" className="llm-btn primary" onClick={() => handleGenerateInsights("trends")} disabled={insightLoading}>
              {insightLoading ? <Loader2 size={14} className="spin" /> : <TrendingUp size={14} />}
              Analyze Trends & KPIs
            </button>
            <button type="button" className="llm-btn" onClick={() => handleGenerateInsights("recommendations")} disabled={insightLoading}>
              <Sparkles size={14} />
              Generate Executive Recommendations
            </button>
          </div>

          {insightResult && (
            <div>
              <MarkdownRenderer content={insightResult.analysis_markdown} />
              <div className="llm-kpi-grid" style={{ marginTop: 12 }}>
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Identified Risks</div>
                  <ul style={{ margin: "6px 0 0", paddingLeft: 16, fontSize: 12.5 }}>
                    {(insightResult.risks || []).map((r, i) => <li key={i}>{r}</li>)}
                  </ul>
                </div>
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Growth Opportunities</div>
                  <ul style={{ margin: "6px 0 0", paddingLeft: 16, fontSize: 12.5 }}>
                    {(insightResult.opportunities || []).map((o, i) => <li key={i}>{o}</li>)}
                  </ul>
                </div>
              </div>
              <CitationChips citations={insightResult.citations} />
            </div>
          )}
        </div>
      )}

      {/* TAB 5: AI REPORT GENERATOR */}
      {activeTab === "reports" && (
        <div className="llm-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "end", flexWrap: "wrap", gap: 10, marginBottom: 14 }}>
            <div className="llm-field" style={{ minWidth: 230 }}>
              <label htmlFor="llm-report-type">Report Template</label>
              <select id="llm-report-type" value={reportType} onChange={(e) => setReportType(e.target.value)}>
                {REPORT_TYPES.map((rt) => (
                  <option key={rt.id} value={rt.id}>{rt.label}</option>
                ))}
              </select>
            </div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button type="button" className="llm-btn primary" onClick={handleGenerateReport} disabled={reportLoading}>
                {reportLoading ? <Loader2 size={14} className="spin" /> : <FileText size={14} />}
                Generate AI Report
              </button>
              {reportResult?.report_markdown && (
                <>
                  <button type="button" className="llm-btn" onClick={handleDownloadMarkdownReport}>
                    <Download size={14} /> Export Markdown
                  </button>
                  <button type="button" className="llm-btn" onClick={handlePrintPdfReport}>
                    <Printer size={14} /> Print / Save PDF
                  </button>
                </>
              )}
            </div>
          </div>

          {reportResult && (
            <div style={{ padding: 14, border: "1px solid #e2e8f0", borderRadius: 8, background: "#f8fafc" }}>
              <MarkdownRenderer content={reportResult.report_markdown} />
              <CitationChips citations={reportResult.citations} />
            </div>
          )}
        </div>
      )}

      {/* TAB 6: OBSERVABILITY & PROMPT TEMPLATES */}
      {activeTab === "observability" && (
        <div>
          <div className="llm-card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
              <h3 style={{ margin: 0 }}>LLM Telemetry & Cost Observability</h3>
              <button type="button" className="llm-btn" onClick={loadObservabilityAndPrompts} disabled={obsLoading}>
                <RefreshCw size={14} /> Refresh
              </button>
            </div>

            {observability?.totals && (
              <div className="llm-kpi-grid">
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Total Calls</div>
                  <div className="llm-kpi-value">{observability.totals.calls}</div>
                </div>
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Total Tokens</div>
                  <div className="llm-kpi-value">{observability.totals.total_tokens}</div>
                </div>
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Avg Latency</div>
                  <div className="llm-kpi-value">{observability.totals.avg_latency_ms} ms</div>
                </div>
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Est. Cost (USD)</div>
                  <div className="llm-kpi-value">${observability.totals.estimated_cost_usd}</div>
                </div>
                <div className="llm-kpi">
                  <div className="llm-kpi-label">Errors</div>
                  <div className="llm-kpi-value">{observability.totals.error_count}</div>
                </div>
              </div>
            )}

            {observability?.by_provider && Object.keys(observability.by_provider).length > 0 && (
              <div style={{ overflowX: "auto" }}>
                <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12.5 }}>
                  <thead>
                    <tr style={{ textAlign: "left", borderBottom: "1px solid #cbd5e1", color: "#475569" }}>
                      <th style={{ padding: 6 }}>Provider</th>
                      <th style={{ padding: 6 }}>Calls</th>
                      <th style={{ padding: 6 }}>Tokens</th>
                      <th style={{ padding: 6 }}>Avg Latency (ms)</th>
                      <th style={{ padding: 6 }}>Fallbacks</th>
                      <th style={{ padding: 6 }}>Errors</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(observability.by_provider).map(([prov, stats]) => (
                      <tr key={prov} style={{ borderBottom: "1px solid #f1f5f9" }}>
                        <td style={{ padding: 6, fontWeight: 700 }}>{prov}</td>
                        <td style={{ padding: 6 }}>{stats.calls}</td>
                        <td style={{ padding: 6 }}>{stats.total_tokens}</td>
                        <td style={{ padding: 6 }}>{stats.avg_latency_ms}</td>
                        <td style={{ padding: 6 }}>{stats.fallback_count}</td>
                        <td style={{ padding: 6 }}>{stats.errors}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="llm-card">
            <h3 style={{ margin: "0 0 10px" }}>Reusable Prompt Templates ({prompts.length})</h3>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 10 }}>
              {prompts.map((tpl) => (
                <div key={tpl.id} className="llm-kpi">
                  <div style={{ fontWeight: 700, fontSize: 13, color: "#0f172a" }}>{tpl.title || tpl.name}</div>
                  <div style={{ fontSize: 12, color: "#475569", margin: "4px 0" }}>{tpl.description}</div>
                  <div style={{ fontSize: 11, color: "#64748b" }}>
                    Template ID: <code>{tpl.id}</code>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
