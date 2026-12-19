import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart2,
  Bookmark,
  CheckCircle,
  Code2,
  Database,
  Download,
  History,
  Key,
  Layers,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Zap,
} from "lucide-react";
import SQLVisualizer from "./SQLVisualizer";
import {
  askNl2Sql,
  clearSqlHistory,
  deleteSavedSqlQuery,
  deleteSqlConnection,
  executeSql,
  explainSql,
  generateSql,
  getNl2SqlObservability,
  inspectSqlSchema,
  listSavedSqlQueries,
  listSqlConnections,
  listSqlHistory,
  optimizeSql,
  saveSqlConnection,
  saveSqlQuery,
  testSqlConnection,
  tokenizeSqlForHighlight,
  validateSql,
} from "./nl2sqlApi";

const AI_SUGGESTIONS = [
  "Show total revenue by category sorted highest top 5",
  "Show total revenue by customer segment",
  "Show monthly revenue trend between 2025-01 and 2025-06",
  "Rank sales orders by revenue top 6",
  "Show orders with revenue above average",
  "Heatmap matrix of city by category revenue",
];

function SyntaxHighlightedSql({ sql }) {
  const tokens = useMemo(() => tokenizeSqlForHighlight(sql), [sql]);
  const colorMap = {
    keyword: "#93c5fd",
    function: "#f9a8d4",
    string: "#86efac",
    number: "#fcd34d",
    comment: "#94a3b8",
    text: "#e2e8f0",
  };

  return (
    <pre
      aria-hidden="true"
      style={{
        margin: 0,
        padding: "10px 12px",
        background: "#0f172a",
        color: "#e2e8f0",
        borderRadius: 8,
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
        fontSize: 12.5,
        lineHeight: 1.5,
        overflowX: "auto",
        whiteSpace: "pre-wrap",
      }}
    >
      {tokens.map((tok, i) => (
        <span key={i} style={{ color: colorMap[tok.type] || "#e2e8f0", fontWeight: tok.type === "keyword" ? 700 : 400 }}>
          {tok.value}
        </span>
      ))}
    </pre>
  );
}

export default function SQLCopilotStudio() {
  const [connections, setConnections] = useState([]);
  const [selectedConnId, setSelectedConnId] = useState("sample_ecommerce");
  const [schemaInfo, setSchemaInfo] = useState(null);
  const [schemaFilter, setSchemaFilter] = useState("");
  const [expandedTables, setExpandedTables] = useState({});

  const [showAddConn, setShowAddConn] = useState(false);
  const [newConn, setNewConn] = useState({
    name: "",
    type: "sqlite",
    host: "127.0.0.1",
    port: "",
    user: "",
    password: "",
    database: "",
    path: "",
    uri: "",
  });

  const [question, setQuestion] = useState("");
  const [chatHistory, setChatHistory] = useState([]);
  const [sqlText, setSqlText] = useState(
    "SELECT category, COUNT(*) AS order_count, ROUND(SUM(revenue), 2) AS total_revenue\nFROM sales_orders\nGROUP BY category\nORDER BY total_revenue DESC;"
  );
  const [sessionId] = useState(`nl2sql_${Date.now().toString(36)}`);
  const [allowWrite, setAllowWrite] = useState(false);
  const [userRole, setUserRole] = useState("viewer");

  const [activeTab, setActiveTab] = useState("results");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const [resultRows, setResultRows] = useState([]);
  const [resultCols, setResultCols] = useState([]);
  const [visualization, setVisualization] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [optimization, setOptimization] = useState(null);
  const [validationState, setValidationState] = useState(null);
  const [translatedPipeline, setTranslatedPipeline] = useState(null);
  const [telemetry, setTelemetry] = useState(null);

  const [historyList, setHistoryList] = useState([]);
  const [savedQueries, setSavedQueries] = useState([]);
  const [saveTitle, setSaveTitle] = useState("");
  const [observability, setObservability] = useState(null);

  const refreshMetadata = useCallback(async (connId) => {
    try {
      const [connRes, schemaRes, histRes, savedRes] = await Promise.all([
        listSqlConnections(),
        inspectSqlSchema({ connectionId: connId }),
        listSqlHistory(),
        listSavedSqlQueries(),
      ]);
      setConnections(connRes.connections || []);
      setSchemaInfo(schemaRes);
      if (schemaRes?.tables?.length) {
        setExpandedTables((prev) => ({ [schemaRes.tables[0].name]: true, ...prev }));
      }
      setHistoryList(histRes.history || []);
      setSavedQueries(savedRes.saved || []);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    refreshMetadata(selectedConnId);
  }, [selectedConnId, refreshMetadata]);

  const refreshObservability = useCallback(async () => {
    try {
      const res = await getNl2SqlObservability();
      setObservability(res);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    if (activeTab === "observability") {
      refreshObservability();
    }
  }, [activeTab, refreshObservability]);

  const handleAsk = async (promptText) => {
    const q = String(promptText ?? question).trim();
    if (!q || loading) return;
    setLoading(true);
    setError("");
    setNotice("");
    try {
      const res = await askNl2Sql({
        question: q,
        connectionId: selectedConnId,
        sessionId,
        allowWrite,
        userRole,
      });
      setSqlText(res.sql || "");
      setResultRows(res.rows || []);
      setResultCols(res.columns || []);
      setVisualization(res.visualization || null);
      setExplanation(res.explanation || null);
      setOptimization(res.optimization || null);
      setTranslatedPipeline(res.translated_pipeline || null);
      setTelemetry(res.telemetry || null);
      setValidationState({ valid: true, safe: true, operation: "read", errors: [], warnings: res.optimization?.warnings || [] });
      setChatHistory((prev) => [
        ...prev,
        { question: q, sql: res.sql, rowCount: res.row_count, chart: res.visualization?.recommended_chart },
      ]);
      setQuestion("");
      setActiveTab("results");
      const [h, s] = await Promise.all([listSqlHistory(), listSavedSqlQueries()]);
      setHistoryList(h.history || []);
      setSavedQueries(s.saved || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleGenerateOnly = async () => {
    const q = question.trim();
    if (!q || loading) return;
    setLoading(true);
    setError("");
    try {
      const res = await generateSql({ question: q, connectionId: selectedConnId, sessionId });
      setSqlText(res.sql || "");
      setNotice(`Generated SQL in ${res.ai_latency_ms}ms (${res.provider}/${res.model}).`);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleValidate = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await validateSql({ sql: sqlText, connectionId: selectedConnId, allowWrite, userRole });
      setValidationState(res);
      if (res.valid) setNotice("SQL passed syntax & safety validation.");
      else setError((res.errors || []).join(" "));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleExecute = async () => {
    if (!sqlText.trim() || loading) return;
    setLoading(true);
    setError("");
    setNotice("");
    try {
      const res = await executeSql({
        sql: sqlText,
        question: question || "Manual SQL Execution",
        connectionId: selectedConnId,
        allowWrite,
        userRole,
      });
      setResultRows(res.rows || []);
      setResultCols(res.columns || []);
      setVisualization(res.visualization || null);
      setOptimization(res.optimization || null);
      setValidationState(res.validation || null);
      setTranslatedPipeline(res.translated_pipeline || null);
      setActiveTab("results");
      setNotice(`Executed in ${res.sql_latency_ms}ms (${res.row_count} rows).`);
      const h = await listSqlHistory();
      setHistoryList(h.history || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleExplain = async () => {
    if (!sqlText.trim() || loading) return;
    setLoading(true);
    setError("");
    try {
      const res = await explainSql({
        sql: sqlText,
        question,
        connectionId: selectedConnId,
        columns: resultCols,
      });
      setExplanation(res);
      setActiveTab("explain");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleOptimize = async () => {
    if (!sqlText.trim() || loading) return;
    setLoading(true);
    setError("");
    try {
      const res = await optimizeSql({ sql: sqlText, connectionId: selectedConnId });
      setOptimization(res);
      setActiveTab("optimize");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleSaveQuery = async (e) => {
    e.preventDefault();
    if (!saveTitle.trim() || !sqlText.trim()) return;
    setError("");
    try {
      await saveSqlQuery({
        title: saveTitle,
        sql: sqlText,
        question,
        connectionId: selectedConnId,
      });
      setSaveTitle("");
      const s = await listSavedSqlQueries();
      setSavedQueries(s.saved || []);
      setNotice("Saved query to library.");
    } catch (err) {
      setError(err.message);
    }
  };

  const handleTestConn = async () => {
    setError("");
    setNotice("");
    try {
      const res = await testSqlConnection({ connectionId: selectedConnId });
      setNotice(res.message || "Database connection healthy.");
    } catch (err) {
      setError(err.message);
    }
  };

  const handleAddConnection = async (e) => {
    e.preventDefault();
    setError("");
    try {
      const res = await saveSqlConnection(newConn);
      setShowAddConn(false);
      await refreshMetadata(res.connection.id);
      setSelectedConnId(res.connection.id);
      setNotice(`Saved connection ${res.connection.name}.`);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleDeleteConnection = async (cid) => {
    try {
      await deleteSqlConnection(cid);
      setSelectedConnId("sample_ecommerce");
      await refreshMetadata("sample_ecommerce");
    } catch (err) {
      setError(err.message);
    }
  };

  const handleExportCsv = () => {
    if (!resultRows.length) return;
    const cols = resultCols;
    const csvLines = [
      cols.join(","),
      ...resultRows.map((r) =>
        cols.map((c) => `"${String(r[c] ?? "").replace(/"/g, '""')}"`).join(",")
      ),
    ];
    const blob = new Blob([csvLines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `datalyze-sql-results-${Date.now()}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  const filteredTables = useMemo(() => {
    const all = schemaInfo?.tables || [];
    const term = schemaFilter.trim().toLowerCase();
    if (!term) return all;
    return all.filter(
      (t) =>
        t.name.toLowerCase().includes(term) ||
        (t.columns || []).some((c) => c.name.toLowerCase().includes(term))
    );
  }, [schemaInfo, schemaFilter]);

  const activeConn = connections.find((c) => c.id === selectedConnId);

  return (
    <section className="source-panel nl2sql-root" id="nl2sql-studio-panel">
      <style>{`
        .nl2sql-root { margin-top: 18px; }
        .nl2sql-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
        .nl2sql-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #eef2ff; color: #4338ca; border: 1px solid #c7d2fe; }
        .nl2sql-pill.safe { background: #ecfdf5; color: #047857; border-color: #a7f3d0; }
        .nl2sql-btn { padding: 7px 13px; border-radius: 8px; border: 1px solid #cbd5e1; background: #ffffff; color: #0f172a; font-size: 12.5px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
        .nl2sql-btn:hover { border-color: #4f46e5; color: #4338ca; }
        .nl2sql-btn.primary { background: #4f46e5; border-color: #4f46e5; color: #ffffff; }
        .nl2sql-btn.primary:hover { background: #4338ca; color: #ffffff; }
        .nl2sql-btn:disabled { opacity: 0.6; cursor: not-allowed; }
        .nl2sql-grid { display: grid; grid-template-columns: 280px 1fr; gap: 16px; align-items: start; }
        @media (max-width: 960px) { .nl2sql-grid { grid-template-columns: 1fr; } }
        .nl2sql-sidebar { border: 1px solid #e2e8f0; border-radius: 10px; background: #f8fafc; padding: 12px; }
        .nl2sql-card { border: 1px solid #e2e8f0; border-radius: 10px; background: #ffffff; padding: 14px; margin-bottom: 12px; }
        .nl2sql-table-box { border: 1px solid #e2e8f0; border-radius: 8px; background: #ffffff; margin-bottom: 8px; overflow: hidden; }
        .nl2sql-table-hdr { padding: 8px 10px; display: flex; justify-content: space-between; align-items: center; cursor: pointer; font-weight: 700; font-size: 12.5px; background: #f1f5f9; }
        .nl2sql-col-row { padding: 4px 10px; font-size: 11.5px; display: flex; justify-content: space-between; border-top: 1px solid #f1f5f9; cursor: pointer; }
        .nl2sql-col-row:hover { background: #eef2ff; }
        .nl2sql-chip { padding: 5px 10px; border-radius: 999px; border: 1px solid #cbd5e1; background: #f8fafc; color: #334155; font-size: 11.5px; font-weight: 600; cursor: pointer; }
        .nl2sql-chip.active { background: #4f46e5; border-color: #4f46e5; color: #ffffff; }
        .nl2sql-tabs { display: flex; gap: 8px; flex-wrap: wrap; border-bottom: 1px solid #e2e8f0; padding-bottom: 10px; margin-bottom: 12px; }
        .nl2sql-tab { padding: 7px 12px; border-radius: 8px; border: 1px solid #e2e8f0; background: #f8fafc; font-size: 12.5px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
        .nl2sql-tab.active { background: #4f46e5; border-color: #4f46e5; color: #ffffff; }
        .nl2sql-table { width: 100%; border-collapse: collapse; font-size: 12px; }
        .nl2sql-table th, .nl2sql-table td { border: 1px solid #e2e8f0; padding: 6px 9px; text-align: left; }
        .nl2sql-table th { background: #f8fafc; font-weight: 700; color: #334155; position: sticky; top: 0; }
        .nl2sql-kpi-card { padding: 12px; border-radius: 9px; border: 1px solid #e2e8f0; background: #f8fafc; }
        .nl2sql-kpi-title { font-size: 11px; font-weight: 700; color: #64748b; text-transform: uppercase; }
        .nl2sql-kpi-val { font-size: 20px; font-weight: 800; color: #0f172a; margin-top: 3px; }
      `}</style>

      <div className="nl2sql-header">
        <div>
          <h2 style={{ margin: 0, display: "flex", alignItems: "center", gap: 8 }}>
            <Database size={22} color="#4f46e5" />
            LangChain NL2SQL & SQL Copilot Studio
          </h2>
          <p style={{ margin: "4px 0 0", color: "#64748b", fontSize: 13 }}>
            Convert English into validated SQL across SQLite, PostgreSQL, MySQL, and MongoDB with auto-repair, explanations, optimization, and 9 chart types.
          </p>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <span className="nl2sql-pill">
            <Layers size={13} />
            LangChain SQLAgent + Embeddings
          </span>
          <span className="nl2sql-pill safe">
            <ShieldCheck size={13} />
            {allowWrite ? `Write Mode (${userRole})` : "Read-Only Guard Active"}
          </span>
        </div>
      </div>

      {/* Top Database & Permission Bar */}
      <div className="nl2sql-card" style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "flex-end", background: "#f8fafc" }}>
        <div style={{ minWidth: 220, flex: 1 }}>
          <label htmlFor="nl2sql-conn-select" style={{ display: "block", fontSize: 11, fontWeight: 700, color: "#475569", marginBottom: 4 }}>
            DATABASE CONNECTION
          </label>
          <select
            id="nl2sql-conn-select"
            value={selectedConnId}
            onChange={(e) => setSelectedConnId(e.target.value)}
            style={{ width: "100%", padding: "7px 10px", borderRadius: 7, border: "1px solid #cbd5e1", fontSize: 13 }}
          >
            {connections.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name} ({c.type})
              </option>
            ))}
          </select>
        </div>

        <button type="button" className="nl2sql-btn" onClick={handleTestConn}>
          <CheckCircle size={14} /> Test Connection
        </button>
        <button type="button" className="nl2sql-btn" onClick={() => refreshMetadata(selectedConnId)}>
          <RefreshCw size={14} /> Inspect Schema
        </button>
        <button type="button" className="nl2sql-btn" onClick={() => setShowAddConn((v) => !v)}>
          <Plus size={14} /> Add DB Connection
        </button>
        {activeConn && !activeConn.builtin && (
          <button type="button" className="nl2sql-btn" style={{ color: "#dc2626" }} onClick={() => handleDeleteConnection(activeConn.id)}>
            <Trash2 size={14} /> Delete DB
          </button>
        )}

        <div style={{ display: "flex", gap: 8, alignItems: "center", paddingLeft: 6 }}>
          <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 4 }}>
            <input type="checkbox" checked={allowWrite} onChange={(e) => setAllowWrite(e.target.checked)} />
            Allow Writes
          </label>
          <select
            value={userRole}
            onChange={(e) => setUserRole(e.target.value)}
            style={{ padding: "5px 8px", borderRadius: 6, border: "1px solid #cbd5e1", fontSize: 12 }}
          >
            <option value="viewer">Role: viewer</option>
            <option value="admin">Role: admin</option>
          </select>
        </div>
      </div>

      {showAddConn && (
        <form onSubmit={handleAddConnection} className="nl2sql-card" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: 10 }}>
          <input placeholder="Connection Name" value={newConn.name} onChange={(e) => setNewConn({ ...newConn, name: e.target.value })} required style={{ padding: 7, borderRadius: 6, border: "1px solid #cbd5e1" }} />
          <select value={newConn.type} onChange={(e) => setNewConn({ ...newConn, type: e.target.value })} style={{ padding: 7, borderRadius: 6, border: "1px solid #cbd5e1" }}>
            <option value="sqlite">SQLite</option>
            <option value="postgres">PostgreSQL</option>
            <option value="mysql">MySQL</option>
            <option value="mongodb">MongoDB</option>
          </select>
          {newConn.type === "sqlite" && (
            <input placeholder="SQLite Path (inside uploads/ or 'sample')" value={newConn.path} onChange={(e) => setNewConn({ ...newConn, path: e.target.value })} style={{ padding: 7, borderRadius: 6, border: "1px solid #cbd5e1" }} />
          )}
          {newConn.type === "mongodb" && (
            <>
              <input placeholder="MongoDB URI" value={newConn.uri} onChange={(e) => setNewConn({ ...newConn, uri: e.target.value })} style={{ padding: 7, borderRadius: 6, border: "1px solid #cbd5e1" }} />
              <input placeholder="Database Name" value={newConn.database} onChange={(e) => setNewConn({ ...newConn, database: e.target.value })} style={{ padding: 7, borderRadius: 6, border: "1px solid #cbd5e1" }} />
            </>
          )}
          {(newConn.type === "postgres" || newConn.type === "mysql") && (
            <>
              <input placeholder="Host" value={newConn.host} onChange={(e) => setNewConn({ ...newConn, host: e.target.value })} style={{ padding: 7, borderRadius: 6, border: "1px solid #cbd5e1" }} />
              <input placeholder="Port" value={newConn.port} onChange={(e) => setNewConn({ ...newConn, port: e.target.value })} style={{ padding: 7, borderRadius: 6, border: "1px solid #cbd5e1" }} />
              <input placeholder="User" value={newConn.user} onChange={(e) => setNewConn({ ...newConn, user: e.target.value })} style={{ padding: 7, borderRadius: 6, border: "1px solid #cbd5e1" }} />
              <input type="password" placeholder="Password" value={newConn.password} onChange={(e) => setNewConn({ ...newConn, password: e.target.value })} style={{ padding: 7, borderRadius: 6, border: "1px solid #cbd5e1" }} />
              <input placeholder="Database Name" value={newConn.database} onChange={(e) => setNewConn({ ...newConn, database: e.target.value })} style={{ padding: 7, borderRadius: 6, border: "1px solid #cbd5e1" }} />
            </>
          )}
          <button type="submit" className="nl2sql-btn primary">Save Connection</button>
        </form>
      )}

      {error && (
        <div style={{ padding: "10px 13px", borderRadius: 8, background: "#fef2f2", border: "1px solid #fecaca", color: "#b91c1c", fontSize: 13, marginBottom: 12, display: "flex", alignItems: "center", gap: 8 }}>
          <AlertTriangle size={16} />
          <span>{error}</span>
        </div>
      )}

      {notice && (
        <div style={{ padding: "9px 13px", borderRadius: 8, background: "#ecfdf5", border: "1px solid #a7f3d0", color: "#047857", fontSize: 12.5, fontWeight: 600, marginBottom: 12 }}>
          {notice}
        </div>
      )}

      <div className="nl2sql-grid">
        {/* LEFT SIDEBAR: SCHEMA BROWSER */}
        <aside className="nl2sql-sidebar">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <strong style={{ fontSize: 13 }}>Schema Browser</strong>
            <span style={{ fontSize: 11, color: "#64748b" }}>{schemaInfo?.table_count || 0} tables</span>
          </div>
          <input
            type="text"
            placeholder="Search tables or columns..."
            value={schemaFilter}
            onChange={(e) => setSchemaFilter(e.target.value)}
            style={{ width: "100%", padding: "6px 9px", borderRadius: 7, border: "1px solid #cbd5e1", fontSize: 12, marginBottom: 10 }}
          />

          {filteredTables.map((t) => {
            const isOpen = !!expandedTables[t.name];
            return (
              <div key={t.name} className="nl2sql-table-box">
                <div
                  className="nl2sql-table-hdr"
                  onClick={() => setExpandedTables((prev) => ({ ...prev, [t.name]: !prev[t.name] }))}
                >
                  <span>{t.name}</span>
                  <span style={{ fontSize: 11, color: "#64748b" }}>
                    {t.row_count !== null && t.row_count !== undefined ? `${t.row_count} rows` : ""} {isOpen ? "▾" : "▸"}
                  </span>
                </div>
                {isOpen && (
                  <div>
                    {(t.columns || []).map((c) => (
                      <div
                        key={c.name}
                        className="nl2sql-col-row"
                        title="Click to insert column into SQL editor"
                        onClick={() => setSqlText((prev) => `${prev} ${c.name}`)}
                      >
                        <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                          {c.primary_key && <Key size={11} color="#d97706" />}
                          {c.name}
                        </span>
                        <span style={{ color: "#64748b", fontSize: 10.5 }}>{c.type}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })}

          {schemaInfo?.relationships?.length > 0 && (
            <div style={{ marginTop: 10, fontSize: 11.5 }}>
              <strong style={{ color: "#334155" }}>Detected Joins & Relationships</strong>
              <ul style={{ margin: "6px 0 0", paddingLeft: 16, color: "#475569" }}>
                {schemaInfo.relationships.slice(0, 6).map((r, idx) => (
                  <li key={idx}>
                    <code>{r.from_table}.{r.from_column}</code> → <code>{r.to_table}.{r.to_column}</code>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </aside>

        {/* RIGHT MAIN WORKSPACE */}
        <div>
          {/* Chat-style NL2SQL Input & AI Suggestions */}
          <div className="nl2sql-card">
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 10 }}>
              {AI_SUGGESTIONS.map((s) => (
                <button key={s} type="button" className="nl2sql-chip" onClick={() => handleAsk(s)} disabled={loading}>
                  <Sparkles size={11} style={{ verticalAlign: "middle", marginRight: 4 }} />
                  {s}
                </button>
              ))}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleAsk(question);
              }}
              style={{ display: "flex", gap: 8, flexWrap: "wrap" }}
            >
              <input
                type="text"
                placeholder="Ask a question in plain English (joins, aggregations, window functions, CTEs, date filters)..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                disabled={loading}
                style={{ flex: 1, minWidth: 240, padding: "9px 12px", borderRadius: 8, border: "1px solid #cbd5e1", fontSize: 13.5 }}
              />
              <button type="submit" className="nl2sql-btn primary" disabled={loading || !question.trim()}>
                {loading ? <Loader2 size={14} className="spin" /> : <Zap size={14} />}
                Ask SQL Agent
              </button>
              <button type="button" className="nl2sql-btn" onClick={handleGenerateOnly} disabled={loading || !question.trim()}>
                <Code2 size={14} /> Generate Only
              </button>
            </form>

            {chatHistory.length > 0 && (
              <div style={{ marginTop: 10, display: "flex", gap: 8, flexWrap: "wrap" }}>
                {chatHistory.slice(-4).map((item, idx) => (
                  <span key={idx} className="nl2sql-pill" style={{ fontSize: 11 }}>
                    “{item.question.slice(0, 38)}…” → {item.rowCount} rows ({item.chart})
                  </span>
                ))}
              </div>
            )}
          </div>

          {/* SQL Editor with Syntax Highlight Preview */}
          <div className="nl2sql-card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
              <strong style={{ fontSize: 13, display: "flex", alignItems: "center", gap: 6 }}>
                <Code2 size={15} color="#4f46e5" />
                SQL Editor & Syntax Preview
              </strong>
              <div style={{ display: "flex", gap: 7, flexWrap: "wrap" }}>
                <button type="button" className="nl2sql-btn primary" onClick={handleExecute} disabled={loading}>
                  <Play size={13} /> Execute SQL
                </button>
                <button type="button" className="nl2sql-btn" onClick={handleValidate} disabled={loading}>
                  <ShieldCheck size={13} /> Validate
                </button>
                <button type="button" className="nl2sql-btn" onClick={handleExplain} disabled={loading}>
                  <Sparkles size={13} /> Explain SQL
                </button>
                <button type="button" className="nl2sql-btn" onClick={handleOptimize} disabled={loading}>
                  <Activity size={13} /> Optimize
                </button>
              </div>
            </div>

            <textarea
              value={sqlText}
              onChange={(e) => setSqlText(e.target.value)}
              rows={5}
              spellCheck={false}
              style={{
                width: "100%",
                padding: 10,
                borderRadius: 8,
                border: "1px solid #cbd5e1",
                fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
                fontSize: 12.5,
                marginBottom: 8,
              }}
            />

            <SyntaxHighlightedSql sql={sqlText} />

            <form onSubmit={handleSaveQuery} style={{ display: "flex", gap: 8, marginTop: 10, flexWrap: "wrap", alignItems: "center" }}>
              <input
                type="text"
                placeholder="Save query title..."
                value={saveTitle}
                onChange={(e) => setSaveTitle(e.target.value)}
                style={{ padding: "6px 10px", borderRadius: 7, border: "1px solid #cbd5e1", fontSize: 12.5, minWidth: 200 }}
              />
              <button type="submit" className="nl2sql-btn" disabled={!saveTitle.trim()}>
                <Bookmark size={13} /> Save Query
              </button>
              {telemetry && (
                <span style={{ fontSize: 11.5, color: "#64748b", marginLeft: "auto" }}>
                  Provider: {telemetry.provider}/{telemetry.model} · AI {telemetry.ai_latency_ms}ms · SQL {telemetry.sql_latency_ms}ms · {telemetry.tokens_used} tokens
                </span>
              )}
            </form>
          </div>

          {/* Results & Analysis Tabs */}
          <div className="nl2sql-card">
            <div className="nl2sql-tabs">
              <button type="button" className={`nl2sql-tab ${activeTab === "results" ? "active" : ""}`} onClick={() => setActiveTab("results")}>
                <BarChart2 size={14} /> Results & Auto Visualization ({resultRows.length})
              </button>
              <button type="button" className={`nl2sql-tab ${activeTab === "explain" ? "active" : ""}`} onClick={() => setActiveTab("explain")}>
                <Sparkles size={14} /> Explain SQL
              </button>
              <button type="button" className={`nl2sql-tab ${activeTab === "optimize" ? "active" : ""}`} onClick={() => setActiveTab("optimize")}>
                <Activity size={14} /> Optimization & Plan
              </button>
              <button type="button" className={`nl2sql-tab ${activeTab === "history" ? "active" : ""}`} onClick={() => setActiveTab("history")}>
                <History size={14} /> History & Saved ({savedQueries.length})
              </button>
              <button type="button" className={`nl2sql-tab ${activeTab === "observability" ? "active" : ""}`} onClick={() => setActiveTab("observability")}>
                <ShieldCheck size={14} /> Observability & Audit
              </button>
              {resultRows.length > 0 && (
                <button type="button" className="nl2sql-btn" style={{ marginLeft: "auto" }} onClick={handleExportCsv}>
                  <Download size={13} /> Export CSV
                </button>
              )}
            </div>

            {activeTab === "results" && (
              <div>
                {translatedPipeline && (
                  <div style={{ marginBottom: 10, padding: 10, borderRadius: 8, background: "#f8fafc", border: "1px solid #e2e8f0", fontSize: 12 }}>
                    <strong>MongoDB Aggregation Translation ({translatedPipeline.collection}):</strong>
                    <pre style={{ margin: "6px 0 0", overflowX: "auto" }}>{JSON.stringify(translatedPipeline.pipeline, null, 2)}</pre>
                  </div>
                )}
                <SQLVisualizer rows={resultRows} columns={resultCols} visualization={visualization} />
              </div>
            )}

            {activeTab === "explain" && (
              <div>
                {!explanation ? (
                  <div style={{ color: "#64748b", fontSize: 13 }}>Click &quot;Explain SQL&quot; or ask a question to inspect the plain-English and business breakdown.</div>
                ) : (
                  <div style={{ display: "grid", gap: 10 }}>
                    <div className="nl2sql-kpi-card">
                      <div className="nl2sql-kpi-title">Plain-English Explanation</div>
                      <p style={{ margin: "4px 0 0", fontSize: 13.5 }}>{explanation.plain_english}</p>
                    </div>
                    <div className="nl2sql-kpi-card">
                      <div className="nl2sql-kpi-title">Business Interpretation</div>
                      <p style={{ margin: "4px 0 0", fontSize: 13.5 }}>{explanation.business_interpretation}</p>
                    </div>
                    <div className="nl2sql-kpi-card">
                      <div className="nl2sql-kpi-title">Joins & Aggregations</div>
                      <p style={{ margin: "4px 0 0", fontSize: 13 }}><strong>Joins:</strong> {explanation.join_explanation}</p>
                      <p style={{ margin: "4px 0 0", fontSize: 13 }}><strong>Aggregations:</strong> {explanation.aggregation_explanation}</p>
                    </div>
                  </div>
                )}
              </div>
            )}

            {activeTab === "optimize" && (
              <div>
                {!optimization ? (
                  <div style={{ color: "#64748b", fontSize: 13 }}>Click &quot;Optimize&quot; to analyze execution plan and query efficiency.</div>
                ) : (
                  <div>
                    <div style={{ display: "flex", gap: 12, alignItems: "center", marginBottom: 12 }}>
                      <div className="nl2sql-kpi-card" style={{ minWidth: 160 }}>
                        <div className="nl2sql-kpi-title">Efficiency Score</div>
                        <div className="nl2sql-kpi-val">{optimization.efficiency_score} / 100</div>
                      </div>
                      <div style={{ flex: 1 }}>
                        <strong style={{ fontSize: 12.5 }}>Optimization Suggestions:</strong>
                        <ul style={{ margin: "4px 0 0", paddingLeft: 18, fontSize: 12.5 }}>
                          {(optimization.suggestions || []).map((s, i) => <li key={i}>{s}</li>)}
                        </ul>
                      </div>
                    </div>
                    {(optimization.warnings || []).length > 0 && (
                      <div style={{ padding: 10, borderRadius: 8, background: "#fffbeb", border: "1px solid #fde68a", fontSize: 12.5, marginBottom: 10 }}>
                        <strong>Detected Warnings:</strong>
                        <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>
                          {optimization.warnings.map((w, i) => <li key={i}>{w}</li>)}
                        </ul>
                      </div>
                    )}
                    <table className="nl2sql-table">
                      <thead>
                        <tr><th>Step</th><th>Execution Plan Detail</th></tr>
                      </thead>
                      <tbody>
                        {(optimization.execution_plan || []).map((p, i) => (
                          <tr key={i}><td>{p.id}</td><td><code>{p.detail}</code></td></tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}

            {activeTab === "history" && (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: 14 }}>
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
                    <strong style={{ fontSize: 13 }}>Saved Queries</strong>
                  </div>
                  {savedQueries.length === 0 ? (
                    <div style={{ fontSize: 12.5, color: "#64748b" }}>No saved queries yet.</div>
                  ) : (
                    savedQueries.map((sq) => (
                      <div key={sq.id} className="nl2sql-kpi-card" style={{ marginBottom: 8 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                          <strong>{sq.title}</strong>
                          <div style={{ display: "flex", gap: 6 }}>
                            <button type="button" className="nl2sql-btn" style={{ padding: "3px 8px" }} onClick={() => setSqlText(sq.sql)}>Load</button>
                            <button type="button" className="nl2sql-btn" style={{ padding: "3px 8px", color: "#dc2626" }} onClick={async () => { await deleteSavedSqlQuery(sq.id); setSavedQueries((await listSavedSqlQueries()).saved || []); }}>
                              <Trash2 size={12} />
                            </button>
                          </div>
                        </div>
                        <code style={{ fontSize: 11, color: "#475569", display: "block", marginTop: 4 }}>{sq.sql}</code>
                      </div>
                    ))
                  )}
                </div>

                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
                    <strong style={{ fontSize: 13 }}>Recent Query History</strong>
                    <button type="button" className="nl2sql-btn" style={{ padding: "3px 8px" }} onClick={async () => { await clearSqlHistory(); setHistoryList([]); }}>
                      Clear
                    </button>
                  </div>
                  {historyList.slice(0, 10).map((h) => (
                    <div key={h.id} className="nl2sql-kpi-card" style={{ marginBottom: 8, cursor: "pointer" }} onClick={() => { setSqlText(h.sql); if (h.question) setQuestion(h.question); }}>
                      <div style={{ fontSize: 12, fontWeight: 700 }}>{h.question || h.dialect}</div>
                      <div style={{ fontSize: 11, color: "#64748b" }}>{h.row_count} rows · {h.sql_latency_ms}ms · {h.chart_type}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {activeTab === "observability" && (
              <div>
                {observability?.totals && (
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: 10, marginBottom: 14 }}>
                    <div className="nl2sql-kpi-card"><div className="nl2sql-kpi-title">Total Queries</div><div className="nl2sql-kpi-val">{observability.totals.queries}</div></div>
                    <div className="nl2sql-kpi-card"><div className="nl2sql-kpi-title">Success Rate</div><div className="nl2sql-kpi-val">{observability.totals.success_rate_pct}%</div></div>
                    <div className="nl2sql-kpi-card"><div className="nl2sql-kpi-title">Avg AI Latency</div><div className="nl2sql-kpi-val">{observability.totals.avg_ai_latency_ms} ms</div></div>
                    <div className="nl2sql-kpi-card"><div className="nl2sql-kpi-title">Avg SQL Latency</div><div className="nl2sql-kpi-val">{observability.totals.avg_sql_latency_ms} ms</div></div>
                    <div className="nl2sql-kpi-card"><div className="nl2sql-kpi-title">Tokens Used</div><div className="nl2sql-kpi-val">{observability.totals.total_tokens}</div></div>
                    <div className="nl2sql-kpi-card"><div className="nl2sql-kpi-title">Charts Built</div><div className="nl2sql-kpi-val">{observability.totals.visualizations_generated}</div></div>
                  </div>
                )}
                {observability?.audit_logs?.length > 0 && (
                  <table className="nl2sql-table">
                    <thead>
                      <tr><th>Action</th><th>Connection</th><th>Role</th><th>Status</th><th>Rows</th><th>SQL Preview</th></tr>
                    </thead>
                    <tbody>
                      {observability.audit_logs.slice(0, 12).map((a, idx) => (
                        <tr key={idx}>
                          <td>{a.action}</td>
                          <td>{a.connection_id}</td>
                          <td>{a.user_role}</td>
                          <td>{a.status}</td>
                          <td>{a.row_count}</td>
                          <td><code>{a.sql_preview}</code></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            )}

            {validationState && activeTab === "results" && validationState.warnings?.length > 0 && (
              <div style={{ marginTop: 10, fontSize: 12, color: "#92400e", background: "#fffbeb", padding: "7px 10px", borderRadius: 7 }}>
                Validation hints: {validationState.warnings.join(" ")}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
