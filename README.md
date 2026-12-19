# DataLyze

AI-powered data analysis platform combining a React 19 + Vite interactive analytics UI, a Node.js + Express 5 REST API gateway, and a Python FastMCP + Pandas/LangChain analytical service.

---

## Phase 1 Status: Data Analytics Foundation

- **User Authentication:** JWT registration, login, demo access, and protected `/api/auth/me` profile endpoint with MongoDB + local JSON fallback.
- **CSV / Excel / JSON / XML Ingestion:** Multi-file upload (`POST /api/upload`, up to 11 files) with automated cleaning, deduplication, and MongoDB persistence.
- **Database & Git Connectors:** SQLite (`sample_ecommerce.db`, `DB/Students.db`), PostgreSQL, MySQL, MongoDB collection introspection/analysis, and GitHub repository file & commit ingestion.
- **SQL Query Interface:** Interactive SQL Studio supporting connection testing, table introspection, query execution (`POST /api/sql/query`), and direct dataset analysis (`POST /api/sql/analyze`).
- **Interactive Dashboards & Visualizations:** Dynamic schema detection, Recharts scatter/bar/line/pie charts, Histogram Studio, multi-dataset comparative dashboard, global filtering, and responsive UI.
- **Report Exports:** PNG/JPEG/PDF chart export, CSV/JSON data export, and cleaned dataset download (`GET /api/datasets/:datasetId/download`).

---

## Phase 2 Status: Machine Learning

- **Supervised Learning:** Regression (`DummyRegressor`, `LinearRegression`, `Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`) & Classification (`DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`) with leak-free train/test splitting before fit.
- **Unsupervised & Recommender Systems:** Customer Segmentation (`KMeans` auto-selected via Silhouette Score + 2D PCA projections & segment profiles) and Recommendation Engine (`Cosine Feature Similarity` item recommender).
- **Time-Series & Anomaly Detection:** Chronological Time-Series Forecasting (stationarity diagnostics, lag/calendar features, `TimeSeriesSplit`, 95% forecast intervals) and ML Anomaly Detection (`IsolationForest` + `LocalOutlierFactor` + Z-Score comparison).
- **Preprocessing, Feature Engineering & Tuning:** Automated missingness imputation, scaling (`StandardScaler`/`RobustScaler`), date expansion, interaction ratios, missingness flags, `VarianceThreshold` + `SelectKBest`, K-Fold / Stratified CV, and `RandomizedSearchCV` hyperparameter tuning.
- **Persistence, Prediction APIs & UI:** `.joblib` model registry (`mcp-server/saved_models/`), `/api/ml/*` REST endpoints, responsive **ML Studio** UI with Recharts visualizations, live Prediction Playground, and downloadable Automated ML Reports (Markdown/JSON).

---

## Phase 3 Status: Deep Learning

- **Neural Network Prediction:** Configurable PyTorch Feed-Forward Neural Networks (`ConfigurableMLP` with ReLU/GELU/SiLU/Tanh, BatchNorm, Dropout) for Regression and Classification with Early Stopping and Learning-Rate Scheduling (`ReduceLROnPlateau` / `CosineAnnealingLR`).
- **Text Classification & Sentiment Analysis:** Tokenization, vocabulary embeddings, Bidirectional GRU pooling (`TextEmbeddingClassifier`), multi-class text classification, and binary/multi-class sentiment scoring with calibrated confidence scores and batch inference.
- **Image Classification:** PyTorch `SimpleConvNet` CNN + TorchVision Transfer Learning (`ResNet-18`, `MobileNetV3-Small`) with image preprocessing and dataset augmentation (`RandomHorizontalFlip`, `RandomRotation`, `ColorJitter`).
- **Hugging Face Transformers:** Fine-tuning (`DistilBertForSequenceClassification` / `AutoModelForSequenceClassification`), dense feature extraction (`AutoModel` / `DistilBertModel` embeddings + cosine similarity), and single/batch inference pipelines.
- **Model Management & Visualizations:** Versioned `.pt` checkpoint persistence (`v1`, `v2`, ...) with preprocessor sidecars, `/api/dl/*` REST APIs (train, evaluate, predict, list, delete, download `.pt`), and responsive **Deep Learning Studio** UI plotting Training/Validation Loss, Accuracy, Confusion Matrices, ROC Curves, and Precision-Recall Curves.

---

## Phase 4 Status: LLM Integration

- **Multi-Provider Abstraction & Model Switching:** Unified provider layer (`mcp-server/llm/providers.py`) supporting **Ollama**, **OpenAI-Compatible APIs**, **Hugging Face Inference**, **Local GGUF** (`llama-cpp-python` or `llama.cpp` server), **Google Gemini**, and a built-in deterministic **Grounded Statistical Analyst** fallback across **Llama 3**, **Gemma**, **Mistral**, **Phi**, and **Qwen** model families.
- **AI Dataset Analysis & Business Insights:** Grounded Pandas/ML dataset profiling with missing-value audit, correlations, outlier counts, revenue & customer behavior analysis, risk/opportunity surfacing, KPI breakdowns, and action recommendations (`mcp-server/llm/analyst.py`).
- **Chart Explanation Engine:** Natural-language explanation, trend summary, outlier detection, Pearson correlation insights, and suggested business actions across Bar, Line, Area, Pie, Scatter, Histogram, Box, and Heatmap charts.
- **Conversational AI Copilot & Memory:** Session-isolated JSON conversation persistence (`mcp-server/llm/memory.py`) with configurable context-window token trimming (`LLM_MAX_CONTEXT_TOKENS`), reusable prompt templates (`mcp-server/llm/prompts.py`), SSE streaming chat (`/api/llm/chat/stream`), suggested business prompts, and `[Source: ...]` citations.
- **AI Report Generation:** Automated PDF-ready Markdown reports (`Executive Summary`, `Business Report`, `Data Quality Report`, `KPI Report`, `Trend Report`) with `.md` download and print-to-PDF export in **AI Analyst & LLM Studio** (`frontend/src/components/llm/LLMStudio.jsx`).
- **Security & Observability:** Prompt-injection inspection, HTML/script output sanitization, API-key secret redaction (`mcp-server/llm/security.py`), sliding-window Express rate limiting (`backend/src/middleware/rateLimiter.js`), and token/latency/cost/provider telemetry (`mcp-server/llm/observability.py`).

---

## Phase 5 Status: Natural Language to SQL

- **English-to-SQL & Complex Query Support:** Generates multi-table `JOIN`s, `GROUP BY` + `HAVING` aggregations, analytical window functions (`RANK() OVER`, `SUM() OVER`), nested subqueries/CTEs (`WITH ... AS`), date filtering, dynamic predicates, sorting, and `LIMIT`/`OFFSET` pagination (`mcp-server/nl2sql/agent.py`).
- **LangChain SQLDatabase & SQLAgent:** Implements `DataLyzeSQLDatabase`, `SQLDatabaseToolkit` (`sql_db_list_tables`, `sql_db_schema`, `sql_db_query_checker`, `sql_db_query`, `sql_db_explain`), `ChatPromptTemplate`, conversational memory, automatic query repair/retry, and Phase 4 provider routing.
- **Multi-Database Support & Schema Intelligence:** Supports **SQLite**, **PostgreSQL**, **MySQL**, and **MongoDB** (including SQL-to-MongoDB aggregation pipeline translation in `mcp-server/nl2sql/connections.py`), plus PK/FK detection, relationship inference, and TF-IDF schema vector embeddings (`mcp-server/nl2sql/schema_intel.py`).
- **SQL Validation, Optimization & AI Explanation:** Blocks SQL injection patterns and stacked statements, enforces configurable read-only vs role-checked write permissions, executes `EXPLAIN QUERY PLAN` efficiency scoring (`mcp-server/nl2sql/optimizer.py`), and generates plain-English + business SQL explanations (`mcp-server/nl2sql/explainer.py`).
- **Automatic Visualizations & SQL Copilot UI:** Recommends and renders **Bar Chart**, **Line Chart**, **Pie Chart**, **Scatter Plot**, **Histogram**, **Box Plot**, **Heatmap**, **KPI Cards**, and **Data Tables** in **SQL Copilot AI** (`frontend/src/components/nl2sql/SQLCopilotStudio.jsx`, `SQLVisualizer.jsx`) with syntax highlighting, schema browser, query history, saved queries, observability, and audit logs.

---

## Phase 6 Status: Retrieval-Augmented Generation (RAG)

- **Multi-Format Ingestion & Security Pipeline:** Validates extensions, size limits (`50 MB`), executable magic bytes (`MZ`/`ELF`), and SHA-256 duplicates (`mcp-server/rag/security.py`); extracts pages, metadata, tables, embedded images, OCR fallback text (`pytesseract`), and language tags across **PDF, DOCX, PPTX, XLSX, CSV, TXT, Markdown, HTML, JSON, and XML** with boundary-aware overlapping chunking (`mcp-server/rag/processor.py`).
- **Configurable Embeddings & Dual Vector Databases:** Supports **Sentence Transformers**, **Hugging Face Inference**, **Ollama Embeddings**, and **OpenAI-Compatible Embeddings** (`mcp-server/rag/embeddings.py`), paired with switchable **ChromaDB** (SQLite + vector persistence) and **FAISS** (`IndexFlatIP` similarity index) vector stores supporting incremental upserts, deletions, metadata filtering, and live collection re-indexing (`mcp-server/rag/vectordb.py`).
- **Hybrid Retrieval, Citations & AI Question Answering:** Combines dense vector search + TF-IDF lexical retrieval + phrase/diversity re-ranking (`mcp-server/rag/retriever.py`) and grounded RAG chat returning source citations, confidence scores, highlighted retrieved passages, referenced documents, and citation attribution verification (`mcp-server/rag/intelligence.py`).
- **Document Intelligence & Knowledge Base:** Generates executive summaries, key points, action items, risks, opportunities, KPI extraction, Named Entity Recognition (NER), keywords, K-Means topic clusters, similar document lookup, and cross-document comparison (`mcp-server/rag/intelligence.py`), backed by collections, tags, categories, favorites, version history (`v1`, `v2`), shared/private visibility permissions, search history, and observability telemetry (`mcp-server/rag/knowledge_base.py`, `observability.py`).
- **Frontend Document Intelligence Studio:** Drag-and-drop multi-file & folder upload with background indexing jobs, folder tree explorer, hybrid search, citation highlighting, iframe PDF preview, cross-doc comparison, and embedding/ChromaDB/FAISS settings in `frontend/src/components/rag/DocumentIntelligenceStudio.jsx`.

---

## Phase 7 Status: AI Agents

- **16-Agent Autonomous Data Science Team:** Modular `BaseAgent` system (`mcp-server/multi_agent/agents.py`) featuring Orchestrator, Planning, Data Ingestion, Data Cleaning, Feature Engineering, Machine Learning, Deep Learning, SQL, RAG, Visualization, Business Analyst, Executive Report, Validation, Critic, Security, and Monitoring agents—each encapsulating `role`, `goals`, `tools`, `memory`, `reasoning`, `status`, and `execution_logs`.
- **Interchangeable Multi-Agent Frameworks:** Unified framework adapter (`mcp-server/multi_agent/frameworks.py`) supporting **LangGraph** (`StateGraph` workflow compilation), **CrewAI** (role/task delegation), and **AutoGen** (group-chat turn coordinator), configurable via `AGENT_FRAMEWORK` or `/api/agents/framework`.
- **Autonomous Workflow Engine & Communication:** Dynamically decomposes goals like *"Analyze this sales dataset."* into dependency-ordered DAG tasks (`DependencyTaskQueue`), communicates over a pub/sub `EventBus` and `AgentMessage` envelopes (`mcp-server/multi_agent/communication.py`), performs automatic retries/recovery, reuses Phase 1–6 tools (`mcp-server/multi_agent/tools.py`), and persists hierarchical short-term, long-term, conversation, and workflow memory (`mcp-server/multi_agent/memory.py`).
- **Human-in-the-Loop, Security & Observability:** Supports approval checkpoints, manual parameter overrides, pause/resume/cancel (`mcp-server/multi_agent/orchestrator.py`), explicit per-agent tool authorization matrices, execution limits, audit logs (`mcp-server/multi_agent/security.py`), and latency/retry/token/cost tracking (`mcp-server/multi_agent/observability.py`).
- **AI Agents Studio UI:** Drag-and-drop workflow DAG builder, 16-agent registry, live execution graph & timeline, HITL approval panel, artifacts viewer, memory inspector, history, and telemetry in `frontend/src/components/agents/AgentsStudio.jsx`.

---

## Phase 8 Status: Research Features

- **Explainable AI (SHAP & LIME):** Computes local Monte-Carlo coalition Shapley values (`shap_local`), global mean $|SHAP|$ importances (`shap_global`), exponential-kernel Ridge local surrogate weights (`lime_explanation` with $R^2$ fidelity), and what-if counterfactual suggestions (`mcp-server/research/xai.py`).
- **Hallucination Detection & RAG Evaluation:** Verifies claim grounding, detects fabricated numbers and polarity contradictions (`mcp-server/research/hallucination.py`), and scores RAG pipelines on Faithfulness, Answer Relevance, Context Precision, Context Recall, and Citation Accuracy (`mcp-server/research/rag_eval.py`).
- **AI Safety & Multilingual AI:** Scans prompts/responses for PII (email, phone, SSN, credit card), secret keys, prompt injection, jailbreaks, toxicity, and bias (`mcp-server/research/safety.py`); detects and translates/answers across 8 languages (`en`, `es`, `fr`, `de`, `hi`, `pt`, `ja`, `zh`) in `mcp-server/research/multilingual.py`.
- **Benchmarks, Efficient Inference & Experiment Tracking:** Benchmarks ML regressors, vector top-K search, PyTorch Dynamic **INT8 Quantization**, **TorchScript JIT Tracing**, micro-batching, and hash caching (`mcp-server/research/benchmarks.py`, `inference.py`), logging and comparing experiment runs (`mcp-server/research/experiments.py`) inside **Research Studio** (`frontend/src/components/research/ResearchStudio.jsx`).

---

## Architecture

```text
DataLyze/
├── backend/                  # Express 5 REST API (:5000)
│   ├── src/
│   │   ├── config/           # Environment & JWT secret config
│   │   ├── controllers/      # Auth request handlers
│   │   ├── middleware/       # JWT auth protection & LLM rateLimiter
│   │   ├── models/           # Mongoose User schema
│   │   ├── routes/           # /api/auth, /api/ml, /api/dl, /api/llm, /api/nl2sql, /api/rag, /api/agents, and /api/research routes
│   │   ├── services/         # SQL, GitHub, Python agent, prompt, ingestion, ML, DL, LLM, NL2SQL, RAG, Agents, Research services
│   │   ├── utils/            # Shared safeJson parser & pythonRunner
│   │   └── server.js         # Express app & REST endpoints
│   └── tests/                # Node integration & security tests
├── frontend/                 # React 19 + Vite 8 SPA (:5173)
│   ├── src/
│   │   ├── components/analytics/  # VisualizationEngine, UniversalChartVisualizer, CombinedComparativeDashboard
│   │   ├── components/ml/         # MLStudio, MLVisualizations, mlApi client
│   │   ├── components/dl/         # DLStudio, DLVisualizations, dlApi client
│   │   ├── components/llm/        # LLMStudio AI Copilot & llmApi SSE client
│   │   ├── components/nl2sql/     # SQLCopilotStudio, SQLVisualizer & nl2sqlApi client
│   │   ├── components/rag/        # DocumentIntelligenceStudio & ragApi client
│   │   ├── components/agents/     # AgentsStudio DAG builder & agentApi client
│   │   ├── components/research/   # ResearchStudio (XAI, Eval, Safety, Benchmarks) & researchApi client
│   │   ├── pages/            # LandingPage, Auth
│   │   └── App.jsx           # Main analytics workspace
│   └── tests/                # Analytics, ML, DL, LLM, NL2SQL, RAG, Agents, and Research frontend tests
├── mcp-server/               # Python 3.11 FastMCP & analytics agents (:8000)
│   ├── agents/               # Phase 1 analysis/prompt/copilot agents
│   ├── ml/                   # Phase 2 ML preprocessing, pipelines, registry, reporting, runner
│   ├── dl/                   # Phase 3 Deep Learning (PyTorch, TorchVision, Transformers)
│   ├── llm/                  # Phase 4 LLM providers, prompts, memory, security, observability, analyst
│   ├── nl2sql/               # Phase 5 LangChain SQLAgent, schema intel, optimizer, explainer, visualizer
│   ├── rag/                  # Phase 6 RAG processor, embeddings, ChromaDB/FAISS stores, retriever, intelligence
│   ├── multi_agent/          # Phase 7 16-agent team, LangGraph/CrewAI/AutoGen runner, HITL workflow engine
│   ├── research/             # Phase 8 XAI, hallucination detection, RAG eval, safety, multilingual, benchmarks, experiments
│   ├── utils/                # SQLite query runner
│   ├── tests/                # Phase 1 through Phase 8 unit tests
│   └── server.py             # FastMCP tool definitions
├── DB/                       # Sample SQLite database (Students.db)
└── scripts/                  # Repository formatting & syntax check utility
```

---

## Local Setup

### 1. Environment Variables
Copy the example templates and configure your secrets:

```bash
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
cp mcp-server/.env.example mcp-server/.env
```

- `backend/.env`: `PORT`, `MONGODB_URI`, `FRONTEND_URL`, `JWT_SECRET`, `ENABLE_DEV_SEED`, `LLM_RATE_LIMIT_WINDOW_MS`, `LLM_RATE_LIMIT_MAX`
- `frontend/.env`: `VITE_API_BASE_URL`
- `mcp-server/.env`: `GEMINI_API_KEY`, `MONGODB_URI`, `LLM_DEFAULT_PROVIDER`, `LLM_DEFAULT_MODEL`, `OLLAMA_BASE_URL`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `HF_INFERENCE_BASE_URL`, `HF_API_TOKEN`, `GGUF_MODEL_PATH`, `LLAMA_SERVER_URL`, `LLM_TEMPERATURE`, `LLM_MAX_OUTPUT_TOKENS`, `LLM_MAX_CONTEXT_TOKENS`, `NL2SQL_ALLOW_WRITE`, `NL2SQL_QUERY_TIMEOUT_SEC`, `RAG_EMBEDDING_PROVIDER`, `RAG_EMBEDDING_MODEL`, `RAG_VECTOR_DB`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_MAX_FILE_SIZE_MB`, `AGENT_FRAMEWORK`, `AGENT_MAX_STEPS`, `AGENT_MAX_RUNTIME_SEC`, `AGENT_MAX_RETRIES`, `RESEARCH_DEFAULT_LANGUAGE`, `RESEARCH_INFERENCE_CACHE`

### Multi-Agent Framework Guide (`LangGraph` / `CrewAI` / `AutoGen`)

- **Default (`langgraph`):** Uses compiled `langgraph.graph.StateGraph` conditional edges so checkpoints halt gracefully and persist state until approved.
- **Framework Switching:** Set `AGENT_FRAMEWORK=crewai` or `AGENT_FRAMEWORK=autogen` (or call `POST /api/agents/framework`) to switch orchestration backends without changing workflow definitions or agent tools.

### RAG Architecture, Embeddings & Vector Database Setup

- **Supported Document Formats:** `.pdf`, `.docx`, `.pptx`, `.xlsx`/`.xls`, `.csv`, `.txt`, `.md`/`.markdown`, `.html`/`.htm`, `.json`, and `.xml` (with OCR hooks via `pytesseract` + embedded image & table extraction).
- **Embedding Setup:** Configure `RAG_EMBEDDING_PROVIDER` to `sentence_transformers` (`all-MiniLM-L6-v2` / `BAAI/bge-small-en-v1.5`), `huggingface` (`HF_API_TOKEN`), `ollama` (`ollama pull nomic-embed-text`), or `openai_compatible` (`OPENAI_API_KEY`, `text-embedding-3-small`), or switch live via `POST /api/rag/embeddings/config`.
- **ChromaDB Setup (Default):** `RAG_VECTOR_DB=chromadb` stores SQLite metadata + persisted chunk vectors under `mcp-server/data/rag_vectors/chromadb/<collection>/` (automatically uses native `chromadb` if installed).
- **FAISS Setup:** Set `RAG_VECTOR_DB=faiss` (or re-index live via `POST /api/rag/vectordb/reindex`) to build high-throughput `IndexFlatIP` vector indices under `mcp-server/data/rag_vectors/faiss/<collection>/`.

### SQL Agent & NL2SQL Workflow Guide

1. **Select or Add Database:** Choose built-in `sample_ecommerce` (SQLite), `students_db`, or register a **SQLite**, **PostgreSQL**, **MySQL**, or **MongoDB** connection via `/api/nl2sql/connections`.
2. **Inspect Schema & Relationships:** Schema Intelligence inspects columns, primary/foreign keys, inferred cross-table join keys, and builds TF-IDF schema embeddings (`POST /api/nl2sql/schema`).
3. **Ask in Natural Language:** Run `POST /api/nl2sql/ask` — LangChain `SQLAgent` selects relevant tables, plans joins/window functions/CTEs, validates safety rules, auto-repairs typos on retry, executes with timeout enforcement, scores the execution plan, explains the SQL in plain English, and recommends one of 9 chart types.
4. **MongoDB SQL Translation:** Queries executed against a `mongodb` connection automatically translate `SELECT / WHERE / GROUP BY / ORDER BY / LIMIT` into a MongoDB aggregation pipeline (`$match` -> `$group` -> `$project` -> `$sort` -> `$limit`).

### LLM Model Setup Guide

1. **Ollama (Local — Default):** Install [Ollama](https://ollama.com/), pull any supported family (`ollama pull llama3.2`, `gemma2`, `mistral`, `phi3`, `qwen2.5`), and verify `OLLAMA_BASE_URL=http://127.0.0.1:11434`.
2. **OpenAI-Compatible APIs (OpenAI, Groq, Together, LM Studio, vLLM):** Set `OPENAI_BASE_URL` and `OPENAI_API_KEY` in `mcp-server/.env` and select **OpenAI-Compatible API** in **AI Analyst LLM**.
3. **Hugging Face Inference API:** Set `HF_API_TOKEN` (and optional `HF_INFERENCE_BASE_URL`) in `mcp-server/.env` to route to `Llama 3`, `Gemma`, `Mistral`, `Phi`, or `Qwen`.
4. **Local GGUF Models:** Either point `GGUF_MODEL_PATH` to a quantized `.gguf` file with `llama-cpp-python` installed or run `llama-server` at `LLAMA_SERVER_URL=http://127.0.0.1:8080`.
5. **Grounded Deterministic Fallback:** If an external provider is offline or unconfigured, DataLyze automatically synthesizes grounded, citation-backed responses from live dataset statistics so workflows stay available without network access.

### 2. Install & Run

**Backend**
```bash
cd backend
npm install
npm run dev
```

**Frontend**
```bash
cd frontend
npm install
npm run dev
```

**Python MCP Server**
```bash
cd mcp-server
python -m venv venv
# Windows: venv\Scripts\activate
pip install -r requirements.txt
python server.py
```

---

## Verification Commands

```bash
# Formatting & syntax check
python scripts/check_quality.py

# Backend lint & tests
npm --prefix backend run lint
npm --prefix backend test

# Frontend lint, tests & production build
npm --prefix frontend run lint
npm --prefix frontend test
npm --prefix frontend run build

# Python MCP server tests
mcp-server/venv/Scripts/python.exe mcp-server/tests/test_phase1_pipeline.py
mcp-server/venv/Scripts/python.exe mcp-server/tests/test_phase2_ml.py
mcp-server/venv/Scripts/python.exe mcp-server/tests/test_phase3_dl.py
mcp-server/venv/Scripts/python.exe mcp-server/tests/test_phase4_llm.py
mcp-server/venv/Scripts/python.exe mcp-server/tests/test_phase5_nl2sql.py
mcp-server/venv/Scripts/python.exe mcp-server/tests/test_phase6_rag.py
mcp-server/venv/Scripts/python.exe mcp-server/tests/test_phase7_agents.py
mcp-server/venv/Scripts/python.exe mcp-server/tests/test_phase8_research.py
mcp-server/venv/Scripts/python.exe mcp-server/test_copilot_rag.py
mcp-server/venv/Scripts/python.exe mcp-server/test_nl_query_engine.py
```

---

## Key API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend and MongoDB health status |
| `POST` | `/api/auth/register` / `login` / `demo` | User authentication and JWT issuance |
| `GET` | `/api/auth/me` | Authenticated user profile (Bearer token) |
| `POST` | `/api/upload` | Multi-file CSV/Excel/JSON/XML upload & analysis |
| `GET` / `DELETE` | `/api/datasets`, `/api/datasets/:id` | List, retrieve, export CSV, or delete persisted datasets |
| `POST` | `/api/sql/test`, `/api/sql/tables`, `/api/sql/query`, `/api/sql/analyze` | SQLite, MySQL, and PostgreSQL introspection & analysis |
| `GET` / `POST` | `/api/mongodb-collections`, `/api/analyze-mongodb/:collection` | MongoDB inspection & direct AI analysis |
| `POST` | `/api/git/scan`, `/api/git/analyze-file`, `/api/git/analyze-activity`, `/api/git/analyze-raw` | GitHub repository & commit analytics |
| `POST` | `/api/prompt/generate`, `/api/prompt/chat` | Synthetic dataset generation & dataset Q&A |
| `POST` | `/api/ml/preprocess-preview`, `/api/ml/train` | ML dataset profiling, feature engineering & model training |
| `POST` | `/api/ml/predict`, `/api/ml/recommend` | Live inference & top-N recommendations from saved models |
| `GET` / `DELETE` | `/api/ml/models`, `/api/ml/models/:id`, `/api/ml/models/:id/report` | Saved ML model registry & Markdown/JSON report exports |
| `POST` | `/api/dl/train`, `/api/dl/predict` | Train & run inference with PyTorch MLP, Text BiGRU, Vision CNN/ResNet, and Transformers |
| `POST` | `/api/dl/sentiment`, `/api/dl/transformers/features` | Batch sentiment analysis & Hugging Face Transformer feature extraction |
| `GET` / `DELETE` | `/api/dl/models`, `/api/dl/models/:id/evaluate`, `/api/dl/models/:id/download` | Versioned `.pt` model management, evaluation & binary checkpoint download |
| `POST` | `/api/llm/chat`, `/api/llm/chat/stream` | Conversational AI Copilot chat & SSE streaming responses with memory & citations |
| `POST` | `/api/llm/summarize`, `/api/llm/explain-chart` | Grounded dataset summarization & chart trend/outlier/correlation explanations |
| `POST` | `/api/llm/trends`, `/api/llm/recommendations`, `/api/llm/report` | AI business insights, strategic recommendations & PDF-ready Markdown reports |
| `GET` / `DELETE` | `/api/llm/conversations`, `/api/llm/conversations/:sessionId` | Conversation history listing, retrieval & session deletion |
| `GET` / `POST` | `/api/llm/providers`, `/api/llm/config`, `/api/llm/prompts`, `/api/llm/observability` | Provider/model switching, reusable prompt templates & token/latency/cost metrics |
| `POST` | `/api/nl2sql/ask`, `/api/nl2sql/generate`, `/api/nl2sql/validate`, `/api/nl2sql/execute` | English-to-SQL generation, validation, safe execution & auto-repair across DBs |
| `POST` | `/api/nl2sql/explain`, `/api/nl2sql/optimize`, `/api/nl2sql/visualize`, `/api/nl2sql/schema` | AI SQL explanation, EXPLAIN plan scoring, 9-type charts & PK/FK schema discovery |
| `GET` / `POST` / `DELETE` | `/api/nl2sql/connections`, `/api/nl2sql/history`, `/api/nl2sql/saved`, `/api/nl2sql/observability` | DB connection management, query history, saved queries & observability/audit logs |
| `POST` / `GET` | `/api/rag/upload`, `/api/rag/index`, `/api/rag/jobs/:jobId` | Multi-file/folder document upload (10 formats), security checks & background indexing |
| `GET` / `PATCH` / `DELETE` | `/api/rag/documents`, `/api/rag/documents/:id`, `/api/rag/documents/:id/preview` | Document explorer, PDF/file preview, tags/category/visibility updates, favorites & deletion |
| `POST` | `/api/rag/search`, `/api/rag/chat`, `/api/rag/compare`, `/api/rag/documents/:id/intelligence` | Hybrid search, grounded citation Q&A, cross-document comparison, NER/KPIs/summaries |
| `GET` / `POST` / `DELETE` | `/api/rag/collections`, `/api/rag/embeddings`, `/api/rag/vectordb`, `/api/rag/observability` | Knowledge base collections, embedding config, ChromaDB/FAISS re-indexing & telemetry |
| `GET` / `POST` | `/api/agents/registry`, `/api/agents/framework`, `/api/agents/workflows` | List 16 specialist agents, switch LangGraph/CrewAI/AutoGen & create/list workflows |
| `POST` | `/api/agents/workflows/run`, `.../pause`, `.../resume`, `.../cancel`, `.../approve` | Run autonomous workflows & Human-in-the-Loop approvals, overrides & checkpoints |
| `GET` | `/api/agents/workflows/:id`, `.../logs`, `.../trace`, `.../artifacts`, `.../memory`, `/api/agents/observability` | Workflow timeline, traces, agent logs, generated artifacts, hierarchical memory & audit logs |
| `POST` | `/api/research/xai/explain`, `/api/research/hallucination`, `/api/research/rag-eval` | Explainable AI (SHAP/LIME), hallucination claim checks & RAG evaluation metrics |
| `POST` | `/api/research/safety`, `/api/research/multilingual`, `/api/research/benchmarks`, `/api/research/inference` | Safety/PII screening, 8-language QA, ML/Vector/INT8 benchmarks & TorchScript JIT inference |
| `GET` / `POST` / `DELETE` | `/api/research/experiments`, `/api/research/experiments/compare`, `/api/research/experiments/:id` | Persistent experiment tracking, run metric comparison & lifecycle management |

---

### Deep Learning & LLM API Examples

```bash
# Train a configurable PyTorch Neural Network Regressor
curl -X POST http://localhost:5000/api/dl/train \
  -H "Content-Type: application/json" \
  -d '{
    "taskType": "nn_regression",
    "targetColumn": "revenue",
    "hiddenLayers": [64, 32],
    "activation": "gelu",
    "epochs": 25,
    "patience": 6,
    "rows": [{"spend": 4200, "visits": 185, "revenue": 18400}, ...]
  }'

# Batch Sentiment Analysis (binary or multiclass)
curl -X POST http://localhost:5000/api/dl/sentiment \
  -H "Content-Type: application/json" \
  -d '{"mode": "multiclass", "texts": ["Excellent charts!", "Crash on upload"]}'

# Conversational AI Copilot & Executive Report Generation (Phase 4)
curl -X POST http://localhost:5000/api/llm/chat \
  -H "Content-Type: application/json" \
  -d '{
    "sessionId": "exec_q2_review",
    "provider": "ollama",
    "model": "llama3",
    "question": "Why did revenue decrease and which customers are most valuable?",
    "rows": [{"region": "North", "segment": "Enterprise", "revenue": 28400}]
  }'

curl -X POST http://localhost:5000/api/llm/report \
  -H "Content-Type: application/json" \
  -d '{"reportType": "executive_summary", "rows": [{"region": "North", "revenue": 28400}]}'

# Phase 5 Natural Language to SQL (NL2SQL) Example
curl -X POST http://localhost:5000/api/nl2sql/ask \
  -H "Content-Type: application/json" \
  -d '{
    "connectionId": "sample_ecommerce",
    "sessionId": "sales_session_1",
    "question": "Show total revenue by customer segment top 5"
  }'

# Phase 6 RAG Document Upload & Grounded Citation Q&A Example
curl -X POST http://localhost:5000/api/rag/upload \
  -F "collection=research_papers" \
  -F "files=@report.pdf"

curl -X POST http://localhost:5000/api/rag/chat \
  -H "Content-Type: application/json" \
  -d '{"collection": "research_papers", "question": "What are the main findings and ARR figures?"}'

# Phase 7 Autonomous Multi-Agent Workflow Example
curl -X POST http://localhost:5000/api/agents/workflows \
  -H "Content-Type: application/json" \
  -d '{"goal": "Analyze this sales dataset.", "framework": "langgraph", "requireApproval": true, "autoRun": true}'

# Phase 8 Research Studio (XAI SHAP/LIME & RAG Evaluation) Example
curl -X POST http://localhost:5000/api/research/xai/explain -H "Content-Type: application/json" -d '{"rowIndex": 0}'
curl -X POST http://localhost:5000/api/research/rag-eval -H "Content-Type: application/json" -d '{}'
```

### Deployment Notes (Phases 4–8)

- Deploy the Express API gateway (`backend/src/server.js`) alongside the Python `mcp-server` virtualenv with persistent write access for `mcp-server/data/` (conversations, NL2SQL connections/history, RAG collections/vectors, multi-agent workflow checkpoints/long-term memory) and `backend/uploads/rag/`.
- Configure `LLM_RATE_LIMIT_MAX`, `AGENT_MAX_STEPS`, `AGENT_MAX_RUNTIME_SEC`, `RAG_VECTOR_DB`, and `NL2SQL_ALLOW_WRITE=false` per environment and never commit `.env` files containing provider tokens.
