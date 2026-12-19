import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Bot,
  CheckCircle,
  Cpu,
  FileText,
  GitBranch,
  History,
  Layers,
  Loader2,
  Pause,
  Play,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  Users,
} from "lucide-react";
import {
  approveAgentWorkflow,
  buildSequentialDag,
  cancelAgentWorkflow,
  createAgentWorkflow,
  getAgentFramework,
  getAgentMemory,
  getAgentObservability,
  getAgentRegistry,
  getAgentWorkflowStatus,
  listAgentWorkflowHistory,
  pauseAgentWorkflow,
  resumeAgentWorkflow,
  runAgentWorkflow,
  setAgentFramework,
} from "./agentApi";

const SUGGESTED_GOALS = [
  "Analyze this sales dataset.",
  "Clean dataset, engineer features, detect anomalies, build ML models, and create an executive summary.",
  "Analyze revenue performance across SQL warehouse, RAG documents, and ML forecasts.",
  "Run full validation, security scan, deep learning neural prediction, and business critique.",
];

const STATUS_COLORS = {
  completed: { bg: "#ecfdf5", border: "#10b981", text: "#047857" },
  running: { bg: "#eef2ff", border: "#6366f1", text: "#4338ca" },
  waiting_approval: { bg: "#fffbeb", border: "#f59e0b", text: "#b45309" },
  paused: { bg: "#f1f5f9", border: "#64748b", text: "#334155" },
  failed: { bg: "#fef2f2", border: "#ef4444", text: "#b91c1c" },
  cancelled: { bg: "#fef2f2", border: "#fca5a5", text: "#991b1b" },
  pending: { bg: "#f8fafc", border: "#cbd5e1", text: "#475569" },
};

export default function AgentsStudio({ activeDataset }) {
  const [agents, setAgents] = useState([]);
  const [frameworks, setFrameworks] = useState([]);
  const [activeFramework, setActiveFramework] = useState("langgraph");

  const [goal, setGoal] = useState("Analyze this sales dataset.");
  const [requireApproval, setRequireApproval] = useState(false);
  const [useCustomDag, setUseCustomDag] = useState(false);
  const [builderNodes, setBuilderNodes] = useState([
    { task_id: "dag_1", agent_id: "data_ingestion", title: "Ingest & Profile Data", checkpoint: false },
    { task_id: "dag_2", agent_id: "data_cleaning", title: "Clean & Impute Missing Values", checkpoint: false },
    { task_id: "dag_3", agent_id: "machine_learning", title: "Train & Compare ML Models", checkpoint: true },
    { task_id: "dag_4", agent_id: "visualization", title: "Build Charts & Dashboard", checkpoint: false },
    { task_id: "dag_5", agent_id: "executive_report", title: "Executive Summary", checkpoint: false },
  ]);
  const [draggedAgent, setDraggedAgent] = useState(null);

  const [activeWorkflow, setActiveWorkflow] = useState(null);
  const [history, setHistory] = useState([]);
  const [memorySnapshot, setMemorySnapshot] = useState(null);
  const [observability, setObservability] = useState(null);

  // HITL approval inputs
  const [approvalComment, setApprovalComment] = useState("Approved to continue pipeline.");
  const [overrideKey, setOverrideKey] = useState("targetColumn");
  const [overrideVal, setOverrideVal] = useState("");

  const [activeTab, setActiveTab] = useState("graph");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const loadBootstrap = useCallback(async () => {
    try {
      const [regRes, fwRes, histRes] = await Promise.all([
        getAgentRegistry(),
        getAgentFramework(),
        listAgentWorkflowHistory(),
      ]);
      setAgents(regRes.agents || []);
      setFrameworks(fwRes.frameworks || []);
      setActiveFramework(fwRes.active_framework || "langgraph");
      setHistory(histRes.workflows || []);
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    loadBootstrap();
  }, [loadBootstrap]);

  const refreshTelemetry = useCallback(async (wfId) => {
    try {
      const [memRes, obsRes, histRes] = await Promise.all([
        getAgentMemory(wfId || null),
        getAgentObservability(),
        listAgentWorkflowHistory(),
      ]);
      setMemorySnapshot(memRes);
      setObservability(obsRes);
      setHistory(histRes.workflows || []);
    } catch {}
  }, []);

  useEffect(() => {
    if (activeTab === "metrics" || activeTab === "memory") {
      refreshTelemetry(activeWorkflow?.workflow_id);
    }
  }, [activeTab, activeWorkflow?.workflow_id, refreshTelemetry]);

  const handleFrameworkChange = async (fw) => {
    setError("");
    try {
      const res = await setAgentFramework(fw);
      setActiveFramework(res.active_framework);
      setNotice(`Switched orchestration backend to ${res.active_framework.toUpperCase()}.`);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleRunAutonomous = async () => {
    if (!goal.trim() || loading) return;
    setLoading(true);
    setError("");
    setNotice("");
    try {
      const customTasks = useCustomDag ? buildSequentialDag(builderNodes) : undefined;
      const res = await createAgentWorkflow({
        goal,
        rows: activeDataset?.rows?.slice(0, 500) || undefined,
        datasetName: activeDataset?.name || "sales_dataset",
        framework: activeFramework,
        requireApproval,
        customTasks,
        autoRun: true,
      });
      setActiveWorkflow(res.workflow);
      setActiveTab("graph");
      await refreshTelemetry(res.workflow.workflow_id);
      setNotice(`Workflow ${res.workflow.workflow_id} finished turn with status: ${res.workflow.status}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleLoadWorkflow = async (wfId) => {
    setError("");
    try {
      const res = await getAgentWorkflowStatus(wfId);
      setActiveWorkflow(res.workflow);
      await refreshTelemetry(wfId);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleApprove = async (approved) => {
    if (!activeWorkflow?.workflow_id) return;
    setLoading(true);
    setError("");
    try {
      const overrides = overrideKey.trim() && overrideVal.trim() ? { [overrideKey.trim()]: overrideVal.trim() } : undefined;
      const res = await approveAgentWorkflow(activeWorkflow.workflow_id, {
        approved,
        comment: approvalComment,
        overrides,
        autoResume: true,
      });
      setActiveWorkflow(res.workflow);
      await refreshTelemetry(res.workflow.workflow_id);
      setNotice(approved ? "Checkpoint approved & workflow resumed." : "Workflow rejected & cancelled.");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handlePause = async () => {
    if (!activeWorkflow?.workflow_id) return;
    try {
      const res = await pauseAgentWorkflow(activeWorkflow.workflow_id);
      setActiveWorkflow(res.workflow);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleResume = async () => {
    if (!activeWorkflow?.workflow_id) return;
    setLoading(true);
    try {
      const res = await resumeAgentWorkflow(activeWorkflow.workflow_id);
      setActiveWorkflow(res.workflow);
      await refreshTelemetry(res.workflow.workflow_id);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleCancel = async () => {
    if (!activeWorkflow?.workflow_id) return;
    try {
      const res = await cancelAgentWorkflow(activeWorkflow.workflow_id);
      setActiveWorkflow(res.workflow);
      await refreshTelemetry(res.workflow.workflow_id);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleDropOnBuilder = () => {
    if (!draggedAgent) return;
    setBuilderNodes((prev) => [
      ...prev,
      {
        task_id: `dag_${prev.length + 1}_${Date.now().toString(36).slice(-3)}`,
        agent_id: draggedAgent.agent_id,
        title: draggedAgent.name,
        checkpoint: false,
      },
    ]);
    setDraggedAgent(null);
    setUseCustomDag(true);
  };

  const tasks = activeWorkflow?.tasks || [];
  const completedCount = tasks.filter((t) => t.status === "completed").length;
  const progressPct = tasks.length > 0 ? Math.round((completedCount / tasks.length) * 100) : 0;
  const artifacts = activeWorkflow?.shared_workspace?.artifacts || {};

  return (
    <section className="source-panel agents-studio-root" id="agents-studio-panel">
      <style>{`
        .agents-studio-root { margin-top: 18px; }
        .ag-hdr { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
        .ag-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #eef2ff; color: #4338ca; border: 1px solid #c7d2fe; }
        .ag-btn { padding: 7px 12px; border-radius: 8px; border: 1px solid #cbd5e1; background: #ffffff; color: #0f172a; font-size: 12.5px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
        .ag-btn.primary { background: #4f46e5; border-color: #4f46e5; color: #ffffff; }
        .ag-btn:disabled { opacity: 0.6; cursor: not-allowed; }
        .ag-layout { display: grid; grid-template-columns: 280px 1fr; gap: 16px; align-items: start; }
        @media (max-width: 960px) { .ag-layout { grid-template-columns: 1fr; } }
        .ag-sidebar { border: 1px solid #e2e8f0; border-radius: 10px; background: #f8fafc; padding: 12px; max-height: 760px; overflow-y: auto; }
        .ag-card { border: 1px solid #e2e8f0; border-radius: 10px; background: #ffffff; padding: 14px; margin-bottom: 12px; }
        .ag-agent-card { border: 1px solid #e2e8f0; border-radius: 8px; background: #ffffff; padding: 9px 10px; margin-bottom: 8px; cursor: grab; }
        .ag-agent-card:hover { border-color: #6366f1; background: #f5f7ff; }
        .ag-tabs { display: flex; gap: 8px; flex-wrap: wrap; border-bottom: 1px solid #e2e8f0; padding-bottom: 10px; margin-bottom: 12px; }
        .ag-tab { padding: 7px 12px; border-radius: 8px; border: 1px solid #e2e8f0; background: #f8fafc; font-size: 12.5px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
        .ag-tab.active { background: #4f46e5; border-color: #4f46e5; color: #ffffff; }
        .ag-graph { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; padding: 12px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; }
        .ag-node { padding: 9px 12px; border-radius: 9px; border: 1.5px solid #cbd5e1; min-width: 155px; font-size: 12px; }
        .ag-kpi { padding: 11px; border-radius: 8px; border: 1px solid #e2e8f0; background: #f8fafc; }
        .ag-chip { padding: 5px 10px; border-radius: 999px; border: 1px solid #c7d2fe; background: #ffffff; color: #4338ca; font-size: 11.5px; font-weight: 600; cursor: pointer; }
      `}</style>

      <div className="ag-hdr">
        <div>
          <h2 style={{ margin: 0, display: "flex", alignItems: "center", gap: 8 }}>
            <Bot size={22} color="#4f46e5" />
            Autonomous Multi-Agent AI Studio
          </h2>
          <p style={{ margin: "4px 0 0", color: "#64748b", fontSize: 13 }}>
            16-agent AI Data Science Team with LangGraph, CrewAI & AutoGen backends, drag-and-drop DAG builder, and Human-in-the-Loop approvals.
          </p>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <span className="ag-pill">
            <Users size={13} />
            {agents.length} Specialist Agents
          </span>
          <span className="ag-pill">
            <Cpu size={13} />
            Framework: {activeFramework.toUpperCase()}
          </span>
        </div>
      </div>

      {/* GOAL PROMPT & FRAMEWORK CONTROLS */}
      <div className="ag-card">
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 10 }}>
          {SUGGESTED_GOALS.map((sg) => (
            <button key={sg} type="button" className="ag-chip" onClick={() => setGoal(sg)}>
              {sg}
            </button>
          ))}
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <input
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
            placeholder="Describe your analytics objective (e.g. Analyze this sales dataset.)..."
            style={{ flex: 1, minWidth: 260, padding: "9px 12px", borderRadius: 8, border: "1px solid #cbd5e1", fontSize: 13.5 }}
          />
          <select
            value={activeFramework}
            onChange={(e) => handleFrameworkChange(e.target.value)}
            style={{ padding: "8px 10px", borderRadius: 8, border: "1px solid #cbd5e1", fontSize: 12.5, fontWeight: 600 }}
          >
            {(frameworks.length > 0 ? frameworks : [
              { id: "langgraph", name: "LangGraph" },
              { id: "crewai", name: "CrewAI" },
              { id: "autogen", name: "AutoGen" },
            ]).map((fw) => (
              <option key={fw.id} value={fw.id}>{fw.name}</option>
            ))}
          </select>
          <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 4 }}>
            <input type="checkbox" checked={requireApproval} onChange={(e) => setRequireApproval(e.target.checked)} />
            HITL Checkpoint
          </label>
          <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 4 }}>
            <input type="checkbox" checked={useCustomDag} onChange={(e) => setUseCustomDag(e.target.checked)} />
            Use Custom DAG
          </label>
          <button type="button" className="ag-btn primary" onClick={handleRunAutonomous} disabled={loading || !goal.trim()}>
            {loading ? <Loader2 size={14} className="spin" /> : <Play size={14} />}
            Launch Multi-Agent Team
          </button>
        </div>
      </div>

      {error && (
        <div style={{ padding: "10px 12px", borderRadius: 8, background: "#fef2f2", border: "1px solid #fecaca", color: "#b91c1c", fontSize: 13, marginBottom: 12, display: "flex", gap: 8, alignItems: "center" }}>
          <AlertTriangle size={16} />
          <span>{error}</span>
        </div>
      )}
      {notice && (
        <div style={{ padding: "9px 12px", borderRadius: 8, background: "#ecfdf5", border: "1px solid #a7f3d0", color: "#047857", fontSize: 12.5, fontWeight: 600, marginBottom: 12 }}>
          {notice}
        </div>
      )}

      <div className="ag-layout">
        {/* LEFT SIDEBAR: AGENT REGISTRY (DRAGGABLE TO WORKFLOW EDITOR) */}
        <aside className="ag-sidebar">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <strong style={{ fontSize: 13 }}>Agent Registry ({agents.length})</strong>
            <span style={{ fontSize: 11, color: "#64748b" }}>Drag to Builder</span>
          </div>
          {agents.map((ag) => (
            <div
              key={ag.agent_id}
              className="ag-agent-card"
              draggable
              onDragStart={() => setDraggedAgent(ag)}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <strong style={{ fontSize: 12.5 }}>{ag.name}</strong>
                <button
                  type="button"
                  className="ag-btn"
                  style={{ padding: "2px 6px", fontSize: 11 }}
                  onClick={() => {
                    setBuilderNodes((prev) => [
                      ...prev,
                      { task_id: `dag_${prev.length + 1}`, agent_id: ag.agent_id, title: ag.name, checkpoint: false },
                    ]);
                    setUseCustomDag(true);
                  }}
                >
                  <Plus size={11} /> Add
                </button>
              </div>
              <div style={{ fontSize: 11, color: "#4338ca", fontWeight: 600 }}>{ag.role}</div>
              <div style={{ fontSize: 11, color: "#64748b", marginTop: 2 }}>
                Tools: {(ag.tools || []).join(", ")}
              </div>
            </div>
          ))}
        </aside>

        {/* RIGHT WORKSPACE */}
        <div>
          {/* HUMAN-IN-THE-LOOP APPROVALS PANEL */}
          {activeWorkflow?.status === "waiting_approval" && activeWorkflow.pending_approval && (
            <div className="ag-card" style={{ borderColor: "#f59e0b", background: "#fffbeb" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
                <strong style={{ color: "#92400e", fontSize: 14 }}>
                  Human Approval Checkpoint: {activeWorkflow.pending_approval.title}
                </strong>
                <span style={{ fontSize: 12, color: "#b45309" }}>{activeWorkflow.pending_approval.summary}</span>
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 10 }}>
                <input value={approvalComment} onChange={(e) => setApprovalComment(e.target.value)} placeholder="Reviewer note..." style={{ flex: 1, minWidth: 180, padding: 7, borderRadius: 6, border: "1px solid #d97706" }} />
                <input value={overrideKey} onChange={(e) => setOverrideKey(e.target.value)} placeholder="Override key" style={{ width: 120, padding: 7, borderRadius: 6, border: "1px solid #d97706" }} />
                <input value={overrideVal} onChange={(e) => setOverrideVal(e.target.value)} placeholder="Override value" style={{ width: 130, padding: 7, borderRadius: 6, border: "1px solid #d97706" }} />
                <button type="button" className="ag-btn primary" onClick={() => handleApprove(true)}>
                  <CheckCircle size={14} /> Approve & Resume
                </button>
                <button type="button" className="ag-btn" style={{ color: "#dc2626" }} onClick={() => handleApprove(false)}>
                  <Square size={14} /> Reject & Cancel
                </button>
              </div>
            </div>
          )}

          {/* WORKFLOW CONTROL BAR */}
          {activeWorkflow && (
            <div className="ag-card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
              <div>
                <div style={{ fontSize: 13.5, fontWeight: 700 }}>
                  {activeWorkflow.workflow_id} — Status: <span style={{ textTransform: "uppercase", color: "#4338ca" }}>{activeWorkflow.status}</span> ({progressPct}%)
                </div>
                <div style={{ width: 280, height: 7, background: "#e2e8f0", borderRadius: 999, marginTop: 5, overflow: "hidden" }}>
                  <div style={{ width: `${progressPct}%`, height: "100%", background: "#4f46e5" }} />
                </div>
              </div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                <button type="button" className="ag-btn" onClick={() => runAgentWorkflow({ workflowId: activeWorkflow.workflow_id }).then((r) => setActiveWorkflow(r.workflow)).catch((e) => setError(e.message))}>
                  <Play size={13} /> Run Pending
                </button>
                <button type="button" className="ag-btn" onClick={handlePause}>
                  <Pause size={13} /> Pause
                </button>
                <button type="button" className="ag-btn" onClick={handleResume}>
                  <RefreshCw size={13} /> Resume
                </button>
                <button type="button" className="ag-btn" style={{ color: "#dc2626" }} onClick={handleCancel}>
                  <Square size={13} /> Cancel
                </button>
              </div>
            </div>
          )}

          <div className="ag-card">
            <div className="ag-tabs">
              <button type="button" className={`ag-tab ${activeTab === "graph" ? "active" : ""}`} onClick={() => setActiveTab("graph")}>
                <GitBranch size={14} /> Execution Graph & Timeline
              </button>
              <button type="button" className={`ag-tab ${activeTab === "builder" ? "active" : ""}`} onClick={() => setActiveTab("builder")}>
                <Layers size={14} /> Workflow DAG Builder
              </button>
              <button type="button" className={`ag-tab ${activeTab === "artifacts" ? "active" : ""}`} onClick={() => setActiveTab("artifacts")}>
                <FileText size={14} /> Artifacts & Executive Report
              </button>
              <button type="button" className={`ag-tab ${activeTab === "logs" ? "active" : ""}`} onClick={() => setActiveTab("logs")}>
                <Sparkles size={14} /> Agent Logs & Messages
              </button>
              <button type="button" className={`ag-tab ${activeTab === "memory" ? "active" : ""}`} onClick={() => setActiveTab("memory")}>
                <Cpu size={14} /> Memory Workspace
              </button>
              <button type="button" className={`ag-tab ${activeTab === "history" ? "active" : ""}`} onClick={() => setActiveTab("history")}>
                <History size={14} /> History
              </button>
              <button type="button" className={`ag-tab ${activeTab === "metrics" ? "active" : ""}`} onClick={() => setActiveTab("metrics")}>
                <Activity size={14} /> Metrics & Audit
              </button>
            </div>

            {/* TAB 1: LIVE EXECUTION GRAPH & TIMELINE */}
            {activeTab === "graph" && (
              <div>
                {tasks.length === 0 ? (
                  <div style={{ color: "#64748b", fontSize: 13 }}>Click &quot;Launch Multi-Agent Team&quot; above to run an autonomous multi-agent workflow.</div>
                ) : (
                  <div className="ag-graph">
                    {tasks.map((t, idx) => {
                      const style = STATUS_COLORS[t.status] || STATUS_COLORS.pending;
                      return (
                        <React.Fragment key={t.task_id}>
                          <div className="ag-node" style={{ background: style.bg, borderColor: style.border, color: style.text }}>
                            <div style={{ fontWeight: 700 }}>{t.title}</div>
                            <div style={{ fontSize: 11, marginTop: 2 }}>
                              <code>{t.agent_id}</code> · {t.status}
                              {t.latency_ms ? ` · ${t.latency_ms}ms` : ""}
                            </div>
                          </div>
                          {idx < tasks.length - 1 && <ArrowRight size={15} color="#94a3b8" />}
                        </React.Fragment>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* TAB 2: DRAG-AND-DROP WORKFLOW DAG BUILDER */}
            {activeTab === "builder" && (
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={handleDropOnBuilder}
                style={{ border: "2px dashed #94a3b8", borderRadius: 10, padding: 12, background: "#f8fafc" }}
              >
                <div style={{ fontSize: 12.5, fontWeight: 700, marginBottom: 8 }}>
                  Drag Agents from Registry into Workflow Chain (Sequential DAG Dependencies):
                </div>
                {builderNodes.map((n, i) => (
                  <div key={n.task_id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "8px 10px", background: "#ffffff", border: "1px solid #cbd5e1", borderRadius: 8, marginBottom: 6 }}>
                    <span style={{ fontSize: 12.5 }}>
                      <strong>Step {i + 1}:</strong> {n.title} (<code>{n.agent_id}</code>)
                    </span>
                    <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                      <label style={{ fontSize: 11.5 }}>
                        <input
                          type="checkbox"
                          checked={n.checkpoint}
                          onChange={() =>
                            setBuilderNodes((prev) =>
                              prev.map((x, j) => (j === i ? { ...x, checkpoint: !x.checkpoint } : x))
                            )
                          }
                        />{" "}
                        Checkpoint
                      </label>
                      <button
                        type="button"
                        className="ag-btn"
                        style={{ padding: "3px 7px", color: "#dc2626" }}
                        onClick={() => setBuilderNodes((prev) => prev.filter((_, j) => j !== i))}
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* TAB 3: ARTIFACTS VIEWER */}
            {activeTab === "artifacts" && (
              <div style={{ display: "grid", gap: 10 }}>
                {Object.keys(artifacts).length === 0 ? (
                  <div style={{ color: "#64748b", fontSize: 13 }}>No workflow artifacts generated yet.</div>
                ) : (
                  Object.entries(artifacts).map(([agentId, data]) => (
                    <div key={agentId} className="ag-kpi">
                      <strong style={{ fontSize: 13, textTransform: "uppercase", color: "#4338ca" }}>{agentId}</strong>
                      <pre style={{ margin: "6px 0 0", fontSize: 11.5, overflowX: "auto", maxHeight: 220 }}>
                        {JSON.stringify(data, null, 2)}
                      </pre>
                    </div>
                  ))
                )}
              </div>
            )}

            {/* TAB 4: AGENT LOGS & EVENT BUS MESSAGES */}
            {activeTab === "logs" && (
              <div style={{ display: "grid", gap: 8 }}>
                {(activeWorkflow?.agent_logs || []).map((log, i) => (
                  <div key={i} className="ag-kpi" style={{ fontSize: 12 }}>
                    <strong>{log.agent_id}</strong> ({log.status}, {log.latency_ms}ms, {log.tokens_used || 0} tok) — {log.reasoning}
                  </div>
                ))}
                {(activeWorkflow?.messages || []).length > 0 && (
                  <div className="ag-kpi">
                    <strong style={{ fontSize: 12 }}>Inter-Agent Messages ({activeWorkflow.messages.length})</strong>
                    <pre style={{ margin: "6px 0 0", fontSize: 11, maxHeight: 180, overflow: "auto" }}>
                      {JSON.stringify(activeWorkflow.messages.slice(0, 12), null, 2)}
                    </pre>
                  </div>
                )}
              </div>
            )}

            {/* TAB 5: HIERARCHICAL MEMORY WORKSPACE */}
            {activeTab === "memory" && (
              <div style={{ display: "grid", gap: 10 }}>
                <div className="ag-kpi">
                  <strong style={{ fontSize: 12.5 }}>Long-Term Cross-Workflow Memory</strong>
                  <pre style={{ margin: "6px 0 0", fontSize: 11.5, maxHeight: 180, overflow: "auto" }}>
                    {JSON.stringify(memorySnapshot?.long_term_memory || [], null, 2)}
                  </pre>
                </div>
                <div className="ag-kpi">
                  <strong style={{ fontSize: 12.5 }}>Short-Term & Conversation Memory</strong>
                  <pre style={{ margin: "6px 0 0", fontSize: 11.5, maxHeight: 180, overflow: "auto" }}>
                    {JSON.stringify({ short_term: memorySnapshot?.short_term_memory, conversation: memorySnapshot?.conversation_memory }, null, 2)}
                  </pre>
                </div>
              </div>
            )}

            {/* TAB 6: WORKFLOW HISTORY */}
            {activeTab === "history" && (
              <div style={{ display: "grid", gap: 8 }}>
                {history.map((w) => (
                  <div key={w.workflow_id} className="ag-kpi" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", cursor: "pointer" }} onClick={() => handleLoadWorkflow(w.workflow_id)}>
                    <div>
                      <strong>{w.goal}</strong>
                      <div style={{ fontSize: 11.5, color: "#64748b" }}>{w.workflow_id} · {w.framework} · {w.completed_steps}/{w.total_steps} steps</div>
                    </div>
                    <span className="ag-pill">{w.status}</span>
                  </div>
                ))}
              </div>
            )}

            {/* TAB 7: OBSERVABILITY METRICS & AUDIT LOGS */}
            {activeTab === "metrics" && observability?.totals && (
              <div style={{ display: "grid", gap: 12 }}>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: 10 }}>
                  <div className="ag-kpi"><div style={{ fontSize: 11, fontWeight: 700, color: "#64748b" }}>WORKFLOWS</div><div style={{ fontSize: 19, fontWeight: 800 }}>{observability.totals.workflows}</div></div>
                  <div className="ag-kpi"><div style={{ fontSize: 11, fontWeight: 700, color: "#64748b" }}>SUCCESS RATE</div><div style={{ fontSize: 19, fontWeight: 800 }}>{observability.totals.success_rate_pct}%</div></div>
                  <div className="ag-kpi"><div style={{ fontSize: 11, fontWeight: 700, color: "#64748b" }}>AVG DURATION</div><div style={{ fontSize: 19, fontWeight: 800 }}>{observability.totals.avg_workflow_duration_ms} ms</div></div>
                  <div className="ag-kpi"><div style={{ fontSize: 11, fontWeight: 700, color: "#64748b" }}>TOKENS / COST</div><div style={{ fontSize: 15, fontWeight: 800 }}>{observability.totals.total_tokens} · ${observability.totals.estimated_cost_usd}</div></div>
                </div>
                {(observability.audit_logs || []).length > 0 && (
                  <div className="ag-kpi">
                    <strong style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 5 }}><ShieldCheck size={14} /> Security & Tool Authorization Audit Trail</strong>
                    <pre style={{ margin: "6px 0 0", fontSize: 11, maxHeight: 200, overflow: "auto" }}>
                      {JSON.stringify(observability.audit_logs.slice(0, 10), null, 2)}
                    </pre>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
