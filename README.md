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

## Architecture

```text
DataLyze/
├── backend/                  # Express 5 REST API (:5000)
│   ├── src/
│   │   ├── config/           # Environment & JWT secret config
│   │   ├── controllers/      # Auth request handlers
│   │   ├── middleware/       # JWT auth protection
│   │   ├── models/           # Mongoose User schema
│   │   ├── routes/           # /api/auth routes
│   │   ├── services/         # SQL, GitHub, Python agent, prompt, ingestion, user services
│   │   ├── utils/            # Shared safeJson parser
│   │   └── server.js         # Express app & REST endpoints
│   └── tests/                # Node integration & security tests
├── frontend/                 # React 19 + Vite 8 SPA (:5173)
│   ├── src/
│   │   ├── components/analytics/  # VisualizationEngine, UniversalChartVisualizer, CombinedComparativeDashboard
│   │   ├── components/ml/         # MLStudio, MLVisualizations, mlApi client
│   │   ├── pages/            # LandingPage, Auth
│   │   └── App.jsx           # Main analytics workspace
│   └── tests/                # Analytics & schema inference tests
├── mcp-server/               # Python 3.11 FastMCP & analytics agents (:8000)
│   ├── agents/               # orchestrator, analysis_agent, insights_agent, prompt_agent, copilot_engine, ingestion_pipeline
│   ├── ml/                   # Phase 2 ML preprocessing, pipelines, registry, reporting, runner
│   ├── utils/                # SQLite query runner
│   ├── tests/                # Phase 1 & Phase 2 unit tests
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

- `backend/.env`: `PORT`, `MONGODB_URI`, `FRONTEND_URL`, `JWT_SECRET`, `ENABLE_DEV_SEED`
- `frontend/.env`: `VITE_API_BASE_URL`
- `mcp-server/.env`: `GEMINI_API_KEY`, `MONGODB_URI`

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
