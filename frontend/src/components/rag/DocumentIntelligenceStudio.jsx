import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BookOpen,
  CheckCircle,
  Database,
  FileSearch,
  FileText,
  FolderOpen,
  FolderPlus,
  GitCompare,
  Loader2,
  MessageSquare,
  RefreshCw,
  Search,
  Settings,
  ShieldCheck,
  Sparkles,
  Star,
  Trash2,
  Upload,
} from "lucide-react";
import {
  analyzeRagIntelligence,
  buildFolderTree,
  chatWithRagDocuments,
  compareRagDocuments,
  createRagCollection,
  deleteRagCollection,
  deleteRagDocument,
  findSimilarRagDocuments,
  getRagDocument,
  getRagDocumentPreviewUrl,
  getRagEmbeddingsCatalog,
  getRagJobStatus,
  getRagObservability,
  listRagCollections,
  listRagDocuments,
  listRagSearchHistory,
  listRagVectorDbs,
  reindexRagVectorDb,
  searchRagDocuments,
  toggleRagFavorite,
  updateRagEmbeddingsConfig,
  uploadRagDocuments,
} from "./ragApi";

const RAG_SUGGESTED_QUESTIONS = [
  "Summarize this report.",
  "What are the main findings?",
  "Compare these documents.",
  "Explain this research paper.",
  "Which document discusses customer churn?",
  "Find all mentions of revenue.",
  "Show evidence for your answer.",
  "Create an executive summary.",
];

function HighlightedText({ text }) {
  const parts = String(text || "").split(/(\*\*[^*]+\*\*)/g);
  return (
    <span>
      {parts.map((p, idx) =>
        p.startsWith("**") && p.endsWith("**") ? (
          <mark key={idx} style={{ background: "#fef08a", color: "#713f12", padding: "0 2px", borderRadius: 3 }}>
            {p.slice(2, -2)}
          </mark>
        ) : (
          <React.Fragment key={idx}>{p}</React.Fragment>
        )
      )}
    </span>
  );
}

function FolderBranch({ node, selectedDocId, compareIds, onSelectDoc, onToggleCompare, depth = 0 }) {
  const folderNames = Object.keys(node.folders || {}).sort();
  return (
    <div style={{ paddingLeft: depth > 0 ? 12 : 0 }}>
      {folderNames.map((fname) => (
        <div key={fname} style={{ marginTop: 4 }}>
          <div style={{ fontSize: 12, fontWeight: 700, color: "#475569", display: "flex", alignItems: "center", gap: 5, padding: "2px 4px" }}>
            <FolderOpen size={13} color="#4f46e5" />
            {fname}
          </div>
          <FolderBranch
            node={node.folders[fname]}
            selectedDocId={selectedDocId}
            compareIds={compareIds}
            onSelectDoc={onSelectDoc}
            onToggleCompare={onToggleCompare}
            depth={depth + 1}
          />
        </div>
      ))}
      {(node.files || []).map((doc) => (
        <div
          key={doc.doc_id}
          className={`rag-doc-item ${selectedDocId === doc.doc_id ? "active" : ""}`}
          onClick={() => onSelectDoc(doc.doc_id)}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0, flex: 1 }}>
            <input
              type="checkbox"
              checked={compareIds.includes(doc.doc_id)}
              onClick={(e) => e.stopPropagation()}
              onChange={() => onToggleCompare(doc.doc_id)}
              title="Select for cross-document comparison"
            />
            <FileText size={13} color="#4f46e5" style={{ flexShrink: 0 }} />
            <span className="rag-doc-name" title={doc.doc_name}>{doc.doc_name}</span>
          </div>
          <span className="rag-mini-badge">v{doc.version || 1}</span>
        </div>
      ))}
    </div>
  );
}

export default function DocumentIntelligenceStudio() {
  const [collections, setCollections] = useState([]);
  const [activeCollection, setActiveCollection] = useState("default");
  const [documents, setDocuments] = useState([]);
  const [selectedDocId, setSelectedDocId] = useState(null);
  const [selectedDoc, setSelectedDoc] = useState(null);
  const [similarDocs, setSimilarDocs] = useState([]);
  const [compareIds, setCompareIds] = useState([]);

  // Filters
  const [categoryFilter, setCategoryFilter] = useState("all");
  const [tagFilter, setTagFilter] = useState("");
  const [favoriteOnly, setFavoriteOnly] = useState(false);

  // Upload state
  const [uploadCategory, setUploadCategory] = useState("research");
  const [uploadTags, setUploadTags] = useState("analytics,report");
  const [uploadVisibility, setUploadVisibility] = useState("shared");
  const [backgroundIndex, setBackgroundIndex] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState("");
  const [activeJob, setActiveJob] = useState(null);
  const fileInputRef = useRef(null);
  const folderInputRef = useRef(null);

  // Search & Chat
  const [activeTab, setActiveTab] = useState("chat");
  const [searchQuery, setSearchQuery] = useState("");
  const [searchMode, setSearchMode] = useState("hybrid");
  const [searchResults, setSearchResults] = useState(null);
  const [searchHistory, setSearchHistory] = useState([]);

  const [question, setQuestion] = useState("");
  const [chatResult, setChatResult] = useState(null);
  const [intelligence, setIntelligence] = useState(null);
  const [comparison, setComparison] = useState(null);

  // Collections & Settings
  const [newColName, setNewColName] = useState("");
  const [embCatalog, setEmbCatalog] = useState(null);
  const [vectorInfo, setVectorInfo] = useState(null);
  const [embProvider, setEmbProvider] = useState("sentence_transformers");
  const [embModel, setEmbModel] = useState("all-MiniLM-L6-v2");
  const [vectorBackend, setVectorBackend] = useState("chromadb");
  const [chunkSize, setChunkSize] = useState(750);
  const [chunkOverlap, setChunkOverlap] = useState(140);
  const [observability, setObservability] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const refreshWorkspace = useCallback(async () => {
    try {
      const [colsRes, docsRes, embRes, vecRes, histRes] = await Promise.all([
        listRagCollections(),
        listRagDocuments({
          collection: activeCollection,
          category: categoryFilter !== "all" ? categoryFilter : undefined,
          tag: tagFilter || undefined,
          favoriteOnly,
        }),
        getRagEmbeddingsCatalog(),
        listRagVectorDbs(),
        listRagSearchHistory(),
      ]);
      setCollections(colsRes.collections || []);
      setDocuments(docsRes.documents || []);
      setEmbCatalog(embRes);
      setVectorInfo(vecRes);
      setSearchHistory(histRes.history || []);
      if (embRes?.active) {
        setEmbProvider(embRes.active.embedding_provider || "sentence_transformers");
        setEmbModel(embRes.active.embedding_model || "all-MiniLM-L6-v2");
        setVectorBackend(embRes.active.vector_backend || "chromadb");
        setChunkSize(embRes.active.chunk_size || 750);
        setChunkOverlap(embRes.active.chunk_overlap || 140);
      }
    } catch (err) {
      setError(err.message);
    }
  }, [activeCollection, categoryFilter, tagFilter, favoriteOnly]);

  useEffect(() => {
    refreshWorkspace();
  }, [refreshWorkspace]);

  // Poll background indexing job when active
  useEffect(() => {
    if (!activeJob || activeJob.status !== "indexing") return undefined;
    const timer = setInterval(async () => {
      try {
        const res = await getRagJobStatus(activeJob.jobId);
        setActiveJob(res.job);
        if (res.job.status !== "indexing") {
          setUploadProgress(
            `Background job ${res.job.status}: ${res.job.indexedCount}/${res.job.totalFiles} files indexed.`
          );
          await refreshWorkspace();
        }
      } catch {
        clearInterval(timer);
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [activeJob, refreshWorkspace]);

  const handleSelectDoc = async (docId) => {
    setSelectedDocId(docId);
    setError("");
    try {
      const [docRes, simRes] = await Promise.all([
        getRagDocument(docId),
        findSimilarRagDocuments(docId, activeCollection),
      ]);
      setSelectedDoc(docRes.document);
      setSimilarDocs(simRes.similar_documents || []);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleFilesSelected = async (fileList) => {
    if (!fileList || fileList.length === 0) return;
    setUploading(true);
    setError("");
    setUploadProgress(`Uploading & indexing ${fileList.length} document(s)...`);
    try {
      const res = await uploadRagDocuments(fileList, {
        collection: activeCollection,
        category: uploadCategory,
        tags: uploadTags,
        visibility: uploadVisibility,
        vectorBackend,
        embeddingProvider: embProvider,
        embeddingModel: embModel,
        background: backgroundIndex,
      });
      if (res.background && res.job) {
        setActiveJob(res.job);
        setUploadProgress(`Queued background job ${res.job.jobId} (${res.job.totalFiles} files)...`);
      } else {
        setUploadProgress(`Indexed ${res.indexed_count} document(s) cleanly.`);
        if (res.indexed?.length > 0) {
          await handleSelectDoc(res.indexed[0].doc_id);
        }
        await refreshWorkspace();
      }
    } catch (err) {
      setError(err.message);
      setUploadProgress("");
    } finally {
      setUploading(false);
    }
  };

  const handleSearch = async (e) => {
    if (e) e.preventDefault();
    if (!searchQuery.trim() || loading) return;
    setLoading(true);
    setError("");
    try {
      const res = await searchRagDocuments({
        query: searchQuery,
        collection: activeCollection,
        mode: searchMode,
        vectorBackend,
        filters: {
          ...(categoryFilter !== "all" ? { category: categoryFilter } : {}),
          ...(tagFilter ? { tags: tagFilter } : {}),
        },
      });
      setSearchResults(res);
      setActiveTab("search");
      await refreshWorkspace();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleAskDocuments = async (prompt) => {
    const q = String(prompt ?? question).trim();
    if (!q || loading) return;
    setLoading(true);
    setError("");
    setQuestion("");
    try {
      const res = await chatWithRagDocuments({
        question: q,
        collection: activeCollection,
        mode: searchMode,
        filters: {
          ...(categoryFilter !== "all" ? { category: categoryFilter } : {}),
        },
      });
      setChatResult(res);
      setActiveTab("chat");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleRunIntelligence = async () => {
    if (!selectedDocId || loading) return;
    setLoading(true);
    setError("");
    try {
      const res = await analyzeRagIntelligence(selectedDocId);
      setIntelligence(res);
      setActiveTab("intelligence");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleCompare = async () => {
    if (compareIds.length < 2 || loading) {
      setError("Select at least 2 documents in the Explorer tree to compare.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const res = await compareRagDocuments({ docIds: compareIds });
      setComparison(res);
      setActiveTab("compare");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleSaveSettings = async () => {
    setLoading(true);
    setError("");
    setNotice("");
    try {
      await updateRagEmbeddingsConfig({
        embeddingProvider: embProvider,
        embeddingModel: embModel,
        vectorBackend,
        chunkSize: Number(chunkSize),
        chunkOverlap: Number(chunkOverlap),
      });
      const reRes = await reindexRagVectorDb({
        collection: activeCollection,
        vectorBackend,
        embeddingProvider: embProvider,
        embeddingModel: embModel,
      });
      setNotice(
        `Saved RAG config (${embProvider} / ${vectorBackend}) & re-indexed ${reRes.reindexed_chunks} chunks.`
      );
      await refreshWorkspace();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleCreateCollection = async (e) => {
    e.preventDefault();
    if (!newColName.trim()) return;
    try {
      const res = await createRagCollection({ name: newColName, shared: true });
      setNewColName("");
      setActiveCollection(res.collection.id);
      await refreshWorkspace();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleDeleteDoc = async (docId) => {
    try {
      await deleteRagDocument(docId);
      if (selectedDocId === docId) {
        setSelectedDocId(null);
        setSelectedDoc(null);
      }
      setCompareIds((prev) => prev.filter((id) => id !== docId));
      await refreshWorkspace();
    } catch (err) {
      setError(err.message);
    }
  };

  const folderTree = useMemo(() => buildFolderTree(documents), [documents]);

  useEffect(() => {
    if (activeTab === "observability") {
      getRagObservability().then(setObservability).catch(() => {});
    }
  }, [activeTab]);

  return (
    <section className="source-panel rag-studio-root" id="rag-studio-panel">
      <style>{`
        .rag-studio-root { margin-top: 18px; }
        .rag-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
        .rag-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #eef2ff; color: #4338ca; border: 1px solid #c7d2fe; }
        .rag-pill.green { background: #ecfdf5; color: #047857; border-color: #a7f3d0; }
        .rag-btn { padding: 7px 12px; border-radius: 8px; border: 1px solid #cbd5e1; background: #ffffff; color: #0f172a; font-size: 12.5px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
        .rag-btn.primary { background: #4f46e5; border-color: #4f46e5; color: #ffffff; }
        .rag-btn:disabled { opacity: 0.6; cursor: not-allowed; }
        .rag-layout { display: grid; grid-template-columns: 300px 1fr; gap: 16px; align-items: start; }
        @media (max-width: 960px) { .rag-layout { grid-template-columns: 1fr; } }
        .rag-sidebar { border: 1px solid #e2e8f0; border-radius: 10px; background: #f8fafc; padding: 12px; }
        .rag-card { border: 1px solid #e2e8f0; border-radius: 10px; background: #ffffff; padding: 14px; margin-bottom: 12px; }
        .rag-dropzone { border: 2px dashed #94a3b8; border-radius: 10px; padding: 14px; text-align: center; background: #f8fafc; transition: all 0.15s ease; }
        .rag-dropzone.active { border-color: #4f46e5; background: #eef2ff; }
        .rag-doc-item { display: flex; justify-content: space-between; align-items: center; padding: 6px 8px; border-radius: 7px; cursor: pointer; font-size: 12px; margin-top: 3px; border: 1px solid transparent; }
        .rag-doc-item:hover { background: #ffffff; border-color: #cbd5e1; }
        .rag-doc-item.active { background: #eef2ff; border-color: #6366f1; font-weight: 700; }
        .rag-doc-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .rag-mini-badge { font-size: 10.5px; padding: 1px 6px; border-radius: 999px; background: #e2e8f0; color: #334155; }
        .rag-tabs { display: flex; gap: 8px; flex-wrap: wrap; border-bottom: 1px solid #e2e8f0; padding-bottom: 10px; margin-bottom: 12px; }
        .rag-tab { padding: 7px 12px; border-radius: 8px; border: 1px solid #e2e8f0; background: #f8fafc; font-size: 12.5px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
        .rag-tab.active { background: #4f46e5; border-color: #4f46e5; color: #ffffff; }
        .rag-chip { padding: 5px 10px; border-radius: 999px; border: 1px solid #c7d2fe; background: #ffffff; color: #4338ca; font-size: 11.5px; font-weight: 600; cursor: pointer; }
        .rag-kpi { padding: 11px; border-radius: 8px; border: 1px solid #e2e8f0; background: #f8fafc; }
        .rag-kpi-lbl { font-size: 11px; font-weight: 700; color: #64748b; text-transform: uppercase; }
        .rag-kpi-val { font-size: 18px; font-weight: 800; color: #0f172a; margin-top: 2px; }
      `}</style>

      <div className="rag-header">
        <div>
          <h2 style={{ margin: 0, display: "flex", alignItems: "center", gap: 8 }}>
            <BookOpen size={22} color="#4f46e5" />
            Document Intelligence & RAG Platform
          </h2>
          <p style={{ margin: "4px 0 0", color: "#64748b", fontSize: 13 }}>
            Upload PDF, DOCX, PPTX, XLSX, CSV, TXT, Markdown, HTML, JSON & XML into ChromaDB or FAISS for hybrid search, citations, and executive document intelligence.
          </p>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <span className="rag-pill">
            <Database size={13} />
            {vectorBackend.toUpperCase()} · {embProvider}
          </span>
          <span className="rag-pill green">
            <ShieldCheck size={13} />
            Magic-Byte & Citation Guard
          </span>
        </div>
      </div>

      {/* DRAG & DROP MULTI-FILE / FOLDER UPLOAD */}
      <div
        className={`rag-card rag-dropzone ${dragOver ? "active" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          handleFilesSelected(e.dataTransfer.files);
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
          <div style={{ textAlign: "left" }}>
            <strong style={{ fontSize: 13.5, display: "flex", alignItems: "center", gap: 6 }}>
              <Upload size={16} color="#4f46e5" />
              Drag & Drop Documents or Folders (PDF, DOCX, PPTX, XLSX, CSV, TXT, MD, HTML, JSON, XML)
            </strong>
            <div style={{ fontSize: 12, color: "#64748b", marginTop: 2 }}>
              Extracts text, tables, embedded images, pages & metadata with OCR hooks and overlapping chunking.
            </div>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <input
              type="file"
              multiple
              ref={fileInputRef}
              style={{ display: "none" }}
              accept=".pdf,.docx,.pptx,.xlsx,.xls,.csv,.txt,.md,.markdown,.html,.htm,.json,.xml"
              onChange={(e) => handleFilesSelected(e.target.files)}
            />
            <input
              type="file"
              webkitdirectory="true"
              directory="true"
              multiple
              ref={folderInputRef}
              style={{ display: "none" }}
              onChange={(e) => handleFilesSelected(e.target.files)}
            />
            <button type="button" className="rag-btn primary" onClick={() => fileInputRef.current?.click()} disabled={uploading}>
              {uploading ? <Loader2 size={14} className="spin" /> : <Upload size={14} />}
              Upload Files
            </button>
            <button type="button" className="rag-btn" onClick={() => folderInputRef.current?.click()} disabled={uploading}>
              <FolderOpen size={14} /> Upload Folder
            </button>
          </div>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 10, justifyContent: "flex-start", alignItems: "center" }}>
          <input value={uploadCategory} onChange={(e) => setUploadCategory(e.target.value)} placeholder="Category" style={{ padding: "5px 8px", borderRadius: 6, border: "1px solid #cbd5e1", fontSize: 12, width: 130 }} />
          <input value={uploadTags} onChange={(e) => setUploadTags(e.target.value)} placeholder="Tags (comma-separated)" style={{ padding: "5px 8px", borderRadius: 6, border: "1px solid #cbd5e1", fontSize: 12, width: 180 }} />
          <select value={uploadVisibility} onChange={(e) => setUploadVisibility(e.target.value)} style={{ padding: "5px 8px", borderRadius: 6, border: "1px solid #cbd5e1", fontSize: 12 }}>
            <option value="shared">Permission: Shared Collection</option>
            <option value="private">Permission: Private Owner</option>
          </select>
          <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 4 }}>
            <input type="checkbox" checked={backgroundIndex} onChange={(e) => setBackgroundIndex(e.target.checked)} />
            Background Indexing Job
          </label>
          {uploadProgress && (
            <span style={{ fontSize: 12, fontWeight: 600, color: "#047857" }}>{uploadProgress}</span>
          )}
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

      <div className="rag-layout">
        {/* LEFT EXPLORER: COLLECTIONS, FILTERS & FOLDER TREE */}
        <aside className="rag-sidebar">
          <div style={{ marginBottom: 10 }}>
            <strong style={{ fontSize: 12.5, display: "block", marginBottom: 4 }}>Knowledge Collection</strong>
            <select
              value={activeCollection}
              onChange={(e) => setActiveCollection(e.target.value)}
              style={{ width: "100%", padding: "6px 9px", borderRadius: 7, border: "1px solid #cbd5e1", fontSize: 12.5 }}
            >
              {collections.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name} ({c.document_count || 0})
                </option>
              ))}
            </select>
            <form onSubmit={handleCreateCollection} style={{ display: "flex", gap: 5, marginTop: 6 }}>
              <input
                value={newColName}
                onChange={(e) => setNewColName(e.target.value)}
                placeholder="New collection..."
                style={{ flex: 1, padding: "5px 8px", borderRadius: 6, border: "1px solid #cbd5e1", fontSize: 12 }}
              />
              <button type="submit" className="rag-btn" style={{ padding: "5px 9px" }}>
                <FolderPlus size={13} />
              </button>
              {activeCollection !== "default" && (
                <button
                  type="button"
                  className="rag-btn"
                  style={{ padding: "5px 8px", color: "#dc2626" }}
                  onClick={async () => {
                    await deleteRagCollection(activeCollection);
                    setActiveCollection("default");
                    await refreshWorkspace();
                  }}
                >
                  <Trash2 size={12} />
                </button>
              )}
            </form>
          </div>

          <div style={{ borderTop: "1px solid #e2e8f0", paddingTop: 8, marginBottom: 8 }}>
            <strong style={{ fontSize: 12, display: "block", marginBottom: 6 }}>Explorer Filters</strong>
            <div style={{ display: "grid", gap: 6 }}>
              <input value={tagFilter} onChange={(e) => setTagFilter(e.target.value)} placeholder="Filter by tag..." style={{ padding: "5px 8px", borderRadius: 6, border: "1px solid #cbd5e1", fontSize: 12 }} />
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 4 }}>
                  <input type="checkbox" checked={favoriteOnly} onChange={(e) => setFavoriteOnly(e.target.checked)} />
                  Favorites Only
                </label>
                <button type="button" className="rag-btn" style={{ padding: "3px 8px", fontSize: 11.5 }} onClick={handleCompare} disabled={compareIds.length < 2}>
                  <GitCompare size={12} /> Compare ({compareIds.length})
                </button>
              </div>
            </div>
          </div>

          <div style={{ borderTop: "1px solid #e2e8f0", paddingTop: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
              <strong style={{ fontSize: 12.5 }}>Document & Folder Tree</strong>
              <span style={{ fontSize: 11, color: "#64748b" }}>{documents.length} docs</span>
            </div>
            {documents.length === 0 ? (
              <div style={{ fontSize: 12, color: "#64748b", padding: "8px 0" }}>
                No documents indexed in this collection yet.
              </div>
            ) : (
              <FolderBranch
                node={folderTree}
                selectedDocId={selectedDocId}
                compareIds={compareIds}
                onSelectDoc={handleSelectDoc}
                onToggleCompare={(id) =>
                  setCompareIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
                }
              />
            )}
          </div>
        </aside>

        {/* RIGHT MAIN STUDIO */}
        <div>
          {/* Hybrid Search Bar */}
          <form onSubmit={handleSearch} className="rag-card" style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <Search size={16} color="#4f46e5" />
            <input
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Semantic & hybrid search across indexed documents..."
              style={{ flex: 1, minWidth: 220, padding: "8px 10px", borderRadius: 7, border: "1px solid #cbd5e1", fontSize: 13 }}
            />
            <select value={searchMode} onChange={(e) => setSearchMode(e.target.value)} style={{ padding: "8px 9px", borderRadius: 7, border: "1px solid #cbd5e1", fontSize: 12.5 }}>
              <option value="hybrid">Hybrid Search</option>
              <option value="semantic">Semantic Vector</option>
              <option value="lexical">BM25 / TF-IDF</option>
            </select>
            <button type="submit" className="rag-btn primary" disabled={loading || !searchQuery.trim()}>
              <FileSearch size={14} /> Search
            </button>
          </form>

          {/* Main Tabs */}
          <div className="rag-card">
            <div className="rag-tabs">
              <button type="button" className={`rag-tab ${activeTab === "chat" ? "active" : ""}`} onClick={() => setActiveTab("chat")}>
                <MessageSquare size={14} /> RAG Chat & Citations
              </button>
              <button type="button" className={`rag-tab ${activeTab === "search" ? "active" : ""}`} onClick={() => setActiveTab("search")}>
                <Search size={14} /> Search Passages
              </button>
              <button type="button" className={`rag-tab ${activeTab === "preview" ? "active" : ""}`} onClick={() => setActiveTab("preview")}>
                <FileText size={14} /> Source & PDF Preview
              </button>
              <button type="button" className={`rag-tab ${activeTab === "intelligence" ? "active" : ""}`} onClick={() => setActiveTab("intelligence")}>
                <Sparkles size={14} /> Document Intelligence
              </button>
              <button type="button" className={`rag-tab ${activeTab === "compare" ? "active" : ""}`} onClick={() => setActiveTab("compare")}>
                <GitCompare size={14} /> Compare Docs
              </button>
              <button type="button" className={`rag-tab ${activeTab === "settings" ? "active" : ""}`} onClick={() => setActiveTab("settings")}>
                <Settings size={14} /> Embeddings & Vector DB
              </button>
              <button type="button" className={`rag-tab ${activeTab === "observability" ? "active" : ""}`} onClick={() => setActiveTab("observability")}>
                <Activity size={14} /> Telemetry
              </button>
            </div>

            {/* TAB 1: RAG Q&A CHAT */}
            {activeTab === "chat" && (
              <div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 10 }}>
                  {RAG_SUGGESTED_QUESTIONS.map((q) => (
                    <button key={q} type="button" className="rag-chip" onClick={() => handleAskDocuments(q)} disabled={loading}>
                      {q}
                    </button>
                  ))}
                </div>

                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    handleAskDocuments(question);
                  }}
                  style={{ display: "flex", gap: 8, marginBottom: 14 }}
                >
                  <input
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    placeholder="Ask anything grounded in your uploaded PDFs, DOCX, research papers, or reports..."
                    style={{ flex: 1, padding: "9px 12px", borderRadius: 8, border: "1px solid #cbd5e1", fontSize: 13.5 }}
                  />
                  <button type="submit" className="rag-btn primary" disabled={loading || !question.trim()}>
                    {loading ? <Loader2 size={14} className="spin" /> : <Sparkles size={14} />}
                    Ask RAG
                  </button>
                </form>

                {chatResult && (
                  <div>
                    <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 10 }}>
                      <span className="rag-pill">Confidence: {Math.round((chatResult.confidence_score || 0) * 100)}%</span>
                      <span className="rag-pill green">
                        <CheckCircle size={12} />
                        {chatResult.citation_verification?.verified ? "Citations Verified" : "Low Grounding"} ({Math.round((chatResult.citation_verification?.grounded_ratio || 0) * 100)}%)
                      </span>
                      <span className="rag-mini-badge">Provider: {chatResult.provider}</span>
                    </div>

                    <div className="rag-kpi" style={{ whiteSpace: "pre-wrap", fontSize: 13.5, lineHeight: 1.55, marginBottom: 12 }}>
                      {chatResult.answer}
                    </div>

                    {(chatResult.retrieved_passages || []).length > 0 && (
                      <div>
                        <strong style={{ fontSize: 12.5 }}>Retrieved Evidence & Highlighted Citations:</strong>
                        {chatResult.retrieved_passages.map((p, idx) => (
                          <div key={idx} className="rag-kpi" style={{ marginTop: 8 }}>
                            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, marginBottom: 4 }}>
                              <span style={{ fontWeight: 700, color: "#4338ca" }}>{p.citation}</span>
                              <span style={{ color: "#64748b" }}>Relevance: {p.score}</span>
                            </div>
                            <div style={{ fontSize: 12.5, color: "#1e293b" }}>
                              <HighlightedText text={p.highlighted_text || p.text} />
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* TAB 2: SEARCH RESULTS & SEARCH HISTORY */}
            {activeTab === "search" && (
              <div>
                {searchResults ? (
                  <div>
                    <div style={{ fontSize: 12.5, color: "#475569", marginBottom: 8 }}>
                      Found <strong>{searchResults.results?.length || 0}</strong> passages via <code>{searchResults.vector_backend}</code> ({searchResults.retrieval_ms}ms)
                    </div>
                    {(searchResults.results || []).map((r, i) => (
                      <div key={i} className="rag-kpi" style={{ marginBottom: 8 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, marginBottom: 4 }}>
                          <strong style={{ color: "#4338ca" }}>{r.citation}</strong>
                          <span>Score {r.score} (Sem {r.semantic_score} · Lex {r.lexical_score})</span>
                        </div>
                        <div style={{ fontSize: 12.5 }}>
                          <HighlightedText text={r.highlighted_text || r.text} />
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div style={{ color: "#64748b", fontSize: 13 }}>Run a search above to inspect ranked snippets and scores.</div>
                )}

                {searchHistory.length > 0 && (
                  <div style={{ marginTop: 12 }}>
                    <strong style={{ fontSize: 12 }}>Recent Searches:</strong>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                      {searchHistory.slice(0, 6).map((sh, idx) => (
                        <button key={idx} type="button" className="rag-chip" onClick={() => setSearchQuery(sh.query)}>
                          {sh.query} ({sh.result_count})
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* TAB 3: SOURCE VIEWER & PDF PREVIEW */}
            {activeTab === "preview" && (
              <div>
                {!selectedDoc ? (
                  <div style={{ color: "#64748b", fontSize: 13 }}>Select a document from the left Explorer tree to preview PDF/text, metadata, version history, and similar documents.</div>
                ) : (
                  <div>
                    <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
                      <div>
                        <strong style={{ fontSize: 15 }}>{selectedDoc.doc_name}</strong>
                        <div style={{ fontSize: 12, color: "#64748b" }}>
                          v{selectedDoc.version} · {selectedDoc.metadata?.extension} · {selectedDoc.chunks_count} chunks · lang: {selectedDoc.metadata?.language} · {selectedDoc.visibility}
                        </div>
                      </div>
                      <div style={{ display: "flex", gap: 6 }}>
                        <button
                          type="button"
                          className="rag-btn"
                          onClick={async () => {
                            await toggleRagFavorite(selectedDoc.doc_id);
                            await refreshWorkspace();
                            await handleSelectDoc(selectedDoc.doc_id);
                          }}
                        >
                          <Star size={13} color={selectedDoc.favorite ? "#eab308" : "#64748b"} fill={selectedDoc.favorite ? "#eab308" : "none"} />
                          Favorite
                        </button>
                        <button type="button" className="rag-btn primary" onClick={handleRunIntelligence}>
                          <Sparkles size={13} /> Analyze Intelligence
                        </button>
                        <button type="button" className="rag-btn" style={{ color: "#dc2626" }} onClick={() => handleDeleteDoc(selectedDoc.doc_id)}>
                          <Trash2 size={13} /> Delete
                        </button>
                      </div>
                    </div>

                    {selectedDoc.metadata?.extension === ".pdf" && (
                      <iframe
                        title={selectedDoc.doc_name}
                        src={getRagDocumentPreviewUrl(selectedDoc.doc_id)}
                        style={{ width: "100%", height: 360, border: "1px solid #cbd5e1", borderRadius: 8, marginBottom: 10 }}
                      />
                    )}

                    <div className="rag-kpi" style={{ maxHeight: 260, overflowY: "auto", whiteSpace: "pre-wrap", fontSize: 12.5 }}>
                      {selectedDoc.full_text || selectedDoc.preview_excerpt}
                    </div>

                    {similarDocs.length > 0 && (
                      <div style={{ marginTop: 12 }}>
                        <strong style={{ fontSize: 12.5 }}>Similar Documents:</strong>
                        <div style={{ display: "grid", gap: 6, marginTop: 6 }}>
                          {similarDocs.map((s) => (
                            <div key={s.doc_id} className="rag-kpi" style={{ cursor: "pointer" }} onClick={() => handleSelectDoc(s.doc_id)}>
                              <strong>{s.doc_name}</strong> — Similarity {Math.round((s.similarity_score || 0) * 100)}%
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* TAB 4: DOCUMENT INTELLIGENCE */}
            {activeTab === "intelligence" && (
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                  <strong style={{ fontSize: 13.5 }}>Executive Summary, NER, KPIs, Keywords & Topic Clusters</strong>
                  <button type="button" className="rag-btn primary" onClick={handleRunIntelligence} disabled={!selectedDocId || loading}>
                    <Sparkles size={13} /> Run Intelligence on Selected Doc
                  </button>
                </div>
                {intelligence && (
                  <div style={{ display: "grid", gap: 10 }}>
                    <div className="rag-kpi" style={{ whiteSpace: "pre-wrap", fontSize: 13 }}>{intelligence.executive_summary}</div>
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 10 }}>
                      <div className="rag-kpi">
                        <div className="rag-kpi-lbl">Extracted KPIs</div>
                        <ul style={{ margin: "6px 0 0", paddingLeft: 16, fontSize: 12 }}>
                          {(intelligence.kpis || []).slice(0, 6).map((k, i) => <li key={i}><strong>{k.metric}:</strong> {k.value}</li>)}
                        </ul>
                      </div>
                      <div className="rag-kpi">
                        <div className="rag-kpi-lbl">Keywords & Topic Clusters</div>
                        <div style={{ fontSize: 12, marginTop: 4 }}>{(intelligence.keywords || []).join(", ")}</div>
                        {(intelligence.topic_clusters || []).map((tc) => (
                          <div key={tc.topic_id} style={{ fontSize: 11.5, color: "#475569", marginTop: 4 }}>
                            Topic {tc.topic_id}: {tc.terms.join(", ")} ({tc.sentence_count} sentences)
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* TAB 5: CROSS-DOCUMENT COMPARISON */}
            {activeTab === "compare" && (
              <div>
                {comparison ? (
                  <div>
                    <div className="rag-kpi" style={{ whiteSpace: "pre-wrap", fontSize: 13, marginBottom: 10 }}>
                      {comparison.comparison_markdown}
                    </div>
                  </div>
                ) : (
                  <div style={{ color: "#64748b", fontSize: 13 }}>Check 2 or more documents in the Document Explorer sidebar and click Compare.</div>
                )}
              </div>
            )}

            {/* TAB 6: EMBEDDING & VECTOR DB SETTINGS */}
            {activeTab === "settings" && (
              <div style={{ display: "grid", gap: 12 }}>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 10 }}>
                  <div>
                    <label style={{ fontSize: 11, fontWeight: 700, display: "block", marginBottom: 4 }}>EMBEDDING PROVIDER</label>
                    <select value={embProvider} onChange={(e) => setEmbProvider(e.target.value)} style={{ width: "100%", padding: 7, borderRadius: 7, border: "1px solid #cbd5e1" }}>
                      {(embCatalog?.providers || []).map((p) => (
                        <option key={p.id} value={p.id}>{p.name}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label style={{ fontSize: 11, fontWeight: 700, display: "block", marginBottom: 4 }}>EMBEDDING MODEL</label>
                    <input value={embModel} onChange={(e) => setEmbModel(e.target.value)} style={{ width: "100%", padding: 7, borderRadius: 7, border: "1px solid #cbd5e1" }} />
                  </div>
                  <div>
                    <label style={{ fontSize: 11, fontWeight: 700, display: "block", marginBottom: 4 }}>VECTOR DATABASE</label>
                    <select value={vectorBackend} onChange={(e) => setVectorBackend(e.target.value)} style={{ width: "100%", padding: 7, borderRadius: 7, border: "1px solid #cbd5e1" }}>
                      {(vectorInfo?.backends || [{ id: "chromadb", name: "ChromaDB" }, { id: "faiss", name: "FAISS" }]).map((b) => (
                        <option key={b.id} value={b.id}>{b.name}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label style={{ fontSize: 11, fontWeight: 700, display: "block", marginBottom: 4 }}>CHUNK SIZE / OVERLAP</label>
                    <div style={{ display: "flex", gap: 6 }}>
                      <input type="number" value={chunkSize} onChange={(e) => setChunkSize(e.target.value)} style={{ width: "50%", padding: 7, borderRadius: 7, border: "1px solid #cbd5e1" }} />
                      <input type="number" value={chunkOverlap} onChange={(e) => setChunkOverlap(e.target.value)} style={{ width: "50%", padding: 7, borderRadius: 7, border: "1px solid #cbd5e1" }} />
                    </div>
                  </div>
                </div>
                <div>
                  <button type="button" className="rag-btn primary" onClick={handleSaveSettings} disabled={loading}>
                    <RefreshCw size={14} /> Apply & Re-Index Collection
                  </button>
                </div>
              </div>
            )}

            {/* TAB 7: OBSERVABILITY */}
            {activeTab === "observability" && observability?.totals && (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: 10 }}>
                <div className="rag-kpi"><div className="rag-kpi-lbl">Operations</div><div className="rag-kpi-val">{observability.totals.operations}</div></div>
                <div className="rag-kpi"><div className="rag-kpi-lbl">Avg Index</div><div className="rag-kpi-val">{observability.totals.avg_indexing_ms} ms</div></div>
                <div className="rag-kpi"><div className="rag-kpi-lbl">Avg Embed</div><div className="rag-kpi-val">{observability.totals.avg_embedding_ms} ms</div></div>
                <div className="rag-kpi"><div className="rag-kpi-lbl">Avg Retrieve</div><div className="rag-kpi-val">{observability.totals.avg_retrieval_ms} ms</div></div>
                <div className="rag-kpi"><div className="rag-kpi-lbl">Citations</div><div className="rag-kpi-val">{observability.totals.total_citations}</div></div>
                <div className="rag-kpi"><div className="rag-kpi-lbl">Vector Bytes</div><div className="rag-kpi-val">{observability.totals.storage_usage_bytes} B</div></div>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
