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

## Architecture

```text
DataLyze/
├── backend/                  # Express 5 REST API (:5000)
│   ├── src/
│   │   ├── config/           # Environment & JWT secret config
│   │   ├── controllers/      # Auth request handlers
│   │   ├── middleware/       # JWT auth protection & LLM rateLimiter
│   │   ├── models/           # Mongoose User schema
│   │   ├── routes/           # /api/auth, /api/ml, /api/dl, and /api/llm routes
│   │   ├── services/         # SQL, GitHub, Python agent, prompt, ingestion, ML, DL, LLM services
│   │   ├── utils/            # Shared safeJson parser & pythonRunner
│   │   └── server.js         # Express app & REST endpoints
│   └── tests/                # Node integration & security tests
├── frontend/                 # React 19 + Vite 8 SPA (:5173)
│   ├── src/
│   │   ├── components/analytics/  # VisualizationEngine, UniversalChartVisualizer, CombinedComparativeDashboard
│   │   ├── components/ml/         # MLStudio, MLVisualizations, mlApi client
│   │   ├── components/dl/         # DLStudio, DLVisualizations, dlApi client
│   │   ├── components/llm/        # LLMStudio AI Copilot & llmApi SSE client
│   │   ├── pages/            # LandingPage, Auth
│   │   └── App.jsx           # Main analytics workspace
│   └── tests/                # Analytics, ML, DL, and LLM frontend tests
├── mcp-server/               # Python 3.11 FastMCP & analytics agents (:8000)
│   ├── agents/               # orchestrator, analysis_agent, insights_agent, prompt_agent, copilot_engine, ingestion_pipeline
│   ├── ml/                   # Phase 2 ML preprocessing, pipelines, registry, reporting, runner
│   ├── dl/                   # Phase 3 Deep Learning (PyTorch, TorchVision, Transformers)
│   ├── llm/                  # Phase 4 LLM providers, prompts, memory, security, observability, analyst
│   ├── utils/                # SQLite query runner
│   ├── tests/                # Phase 1, Phase 2, Phase 3, and Phase 4 unit tests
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
- `mcp-server/.env`: `GEMINI_API_KEY`, `MONGODB_URI`, `LLM_DEFAULT_PROVIDER`, `LLM_DEFAULT_MODEL`, `OLLAMA_BASE_URL`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `HF_INFERENCE_BASE_URL`, `HF_API_TOKEN`, `GGUF_MODEL_PATH`, `LLAMA_SERVER_URL`, `LLM_TEMPERATURE`, `LLM_MAX_OUTPUT_TOKENS`, `LLM_MAX_CONTEXT_TOKENS`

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
```

### Deployment Notes (Phase 4)

- Deploy the Express API gateway (`backend/src/server.js`) alongside the Python `mcp-server` virtualenv with persistent write access for `mcp-server/data/conversations/` and `mcp-server/saved_models/`.
- Configure `LLM_RATE_LIMIT_MAX` and `LLM_MAX_CONTEXT_TOKENS` per environment and never commit `.env` files containing provider tokens (`OPENAI_API_KEY`, `HF_API_TOKEN`, `GEMINI_API_KEY`).
