# Changelog

All notable changes to **DataLyze** are documented in this file.

## [1.0-phase8] - 2026-12-19

### Added
- **Phase 8 – Research Features** complete:
  - Explainable AI (`explain_model_predictions`) computing Monte-Carlo coalition Shapley (SHAP) local & global attributions, kernel-weighted Ridge LIME explanations with local fidelity $R^2$, and counterfactual recommendations in [mcp-server/research/xai.py](mcp-server/research/xai.py).
  - Hallucination Detection (`detect_hallucinations`) verifying claim grounding, fabricated numeric detection, and polarity contradiction checks in [mcp-server/research/hallucination.py](mcp-server/research/hallucination.py).
  - RAG Evaluation Framework (`evaluate_rag_pipeline`) computing Faithfulness, Answer Relevance, Context Precision, Context Recall, and Citation Accuracy in [mcp-server/research/rag_eval.py](mcp-server/research/rag_eval.py).
  - AI Safety Framework (`evaluate_ai_safety`) with PII redaction, prompt-injection/jailbreak scanning, toxicity screening, and demographic bias checks in [mcp-server/research/safety.py](mcp-server/research/safety.py).
  - Multilingual AI Engine (`process_multilingual_query`) supporting 8 languages (`en`, `es`, `fr`, `de`, `hi`, `pt`, `ja`, `zh`) with cross-lingual query normalization & grounded QA in [mcp-server/research/multilingual.py](mcp-server/research/multilingual.py).
  - Benchmarking Suite & Efficient Inference Pipelines (`run_benchmark_suite`, `run_efficient_inference_pipeline`) measuring ML/Vector throughput plus PyTorch Dynamic INT8 Quantization, TorchScript JIT Tracing, and result caching in [mcp-server/research/benchmarks.py](mcp-server/research/benchmarks.py) and [mcp-server/research/inference.py](mcp-server/research/inference.py).
  - Persistent Experiment Tracking (`log_experiment_run`, `compare_experiment_runs`) in [mcp-server/research/experiments.py](mcp-server/research/experiments.py), CLI runner & MCP tools in [mcp-server/research/runner.py](mcp-server/research/runner.py) and [mcp-server/server.py](mcp-server/server.py).
  - Express `/api/research/*` REST APIs in [backend/src/routes/researchRoutes.js](backend/src/routes/researchRoutes.js), [backend/src/controllers/researchController.js](backend/src/controllers/researchController.js), and [backend/src/services/researchService.js](backend/src/services/researchService.js).
  - Responsive **Research Studio** ([frontend/src/components/research/ResearchStudio.jsx](frontend/src/components/research/ResearchStudio.jsx), [frontend/src/components/research/researchApi.js](frontend/src/components/research/researchApi.js)) integrated into [frontend/src/App.jsx](frontend/src/App.jsx).
  - Phase 8 automated tests: [mcp-server/tests/test_phase8_research.py](mcp-server/tests/test_phase8_research.py), [backend/tests/research.test.js](backend/tests/research.test.js), and [frontend/tests/researchApi.test.js](frontend/tests/researchApi.test.js).

## [1.0-phase7] - 2026-12-19

### Added
- **Phase 7 – AI Agents** complete:
  - 16-agent autonomous AI Data Science Team (`Orchestrator`, `Planning`, `DataIngestion`, `DataCleaning`, `FeatureEngineering`, `MachineLearning`, `DeepLearning`, `SQL`, `RAG`, `Visualization`, `BusinessAnalyst`, `ExecutiveReport`, `Validation`, `Critic`, `Security`, `Monitoring`) in [mcp-server/multi_agent/agents.py](mcp-server/multi_agent/agents.py) reusing Phase 1–6 tools via [mcp-server/multi_agent/tools.py](mcp-server/multi_agent/tools.py).
  - Interchangeable multi-agent framework backends (`LangGraph` `StateGraph`, `CrewAI`, `AutoGen`) in [mcp-server/multi_agent/frameworks.py](mcp-server/multi_agent/frameworks.py).
  - Dependency-aware orchestrator, pub/sub `EventBus`, `AgentMessage` communication, hierarchical short-term/long-term/workflow/conversation memory, automatic retries, and Human-in-the-Loop approvals, manual overrides, pause/resume/cancel in [mcp-server/multi_agent/orchestrator.py](mcp-server/multi_agent/orchestrator.py), [mcp-server/multi_agent/communication.py](mcp-server/multi_agent/communication.py), and [mcp-server/multi_agent/memory.py](mcp-server/multi_agent/memory.py).
  - Per-agent tool authorization matrix, execution limits, immutable audit logs, and workflow/agent latency/token/cost telemetry in [mcp-server/multi_agent/security.py](mcp-server/multi_agent/security.py) and [mcp-server/multi_agent/observability.py](mcp-server/multi_agent/observability.py), plus CLI runner & MCP tools (`agents_list`, `agents_run_workflow`, `agents_workflow_status`) in [mcp-server/multi_agent/runner.py](mcp-server/multi_agent/runner.py) and [mcp-server/server.py](mcp-server/server.py).
  - Express `/api/agents/*` workflow & orchestration APIs in [backend/src/routes/multiAgentRoutes.js](backend/src/routes/multiAgentRoutes.js), [backend/src/controllers/multiAgentController.js](backend/src/controllers/multiAgentController.js), and [backend/src/services/multiAgentService.js](backend/src/services/multiAgentService.js).
  - Responsive **Autonomous Multi-Agent AI Studio** with drag-and-drop DAG builder, 16-agent registry, live execution graph, HITL approval panel, artifact/memory inspector, and metrics in [frontend/src/components/agents/AgentsStudio.jsx](frontend/src/components/agents/AgentsStudio.jsx) and [frontend/src/components/agents/agentApi.js](frontend/src/components/agents/agentApi.js), integrated into [frontend/src/App.jsx](frontend/src/App.jsx).
  - Phase 7 tests: [mcp-server/tests/test_phase7_agents.py](mcp-server/tests/test_phase7_agents.py), [backend/tests/agents.test.js](backend/tests/agents.test.js), and [frontend/tests/agentApi.test.js](frontend/tests/agentApi.test.js).

## [1.0-phase6] - 2026-12-19

### Added
- **Phase 6 – Retrieval-Augmented Generation (RAG)** complete:
  - Multi-format document ingestion & smart overlapping chunking across PDF, DOCX, PPTX, XLSX/XLS, CSV, TXT, Markdown, HTML, JSON, and XML with page segmentation, table/image extraction, metadata extraction, OCR hooks (`pytesseract`), and language detection in [mcp-server/rag/processor.py](mcp-server/rag/processor.py).
  - Security & validation pipeline with magic-byte malware checks, 50MB size enforcement, SHA-256 duplicate tracking, prompt-injection defense, RBAC document visibility checks, and citation attribution verification in [mcp-server/rag/security.py](mcp-server/rag/security.py).
  - Configurable embedding providers (`SentenceTransformerEmbeddingProvider`, `HuggingFaceEmbeddingProvider`, `OllamaEmbeddingProvider`, `OpenAIEmbeddingProvider`) in [mcp-server/rag/embeddings.py](mcp-server/rag/embeddings.py) and switchable **ChromaDB** + **FAISS** vector stores with incremental upsert, delete, metadata filters, and live re-indexing in [mcp-server/rag/vectordb.py](mcp-server/rag/vectordb.py).
  - Hybrid search & re-ranking retrieval engine in [mcp-server/rag/retriever.py](mcp-server/rag/retriever.py), plus grounded RAG Q&A, Executive Summaries, KPI extraction, NER, keywords, K-Means topic clustering, cross-document comparison, and similar-document matching in [mcp-server/rag/intelligence.py](mcp-server/rag/intelligence.py).
  - Knowledge Base collections, tags, categories, favorites, version history, search history, RAG observability telemetry, CLI runner, and MCP tools (`rag_search_documents`, `rag_chat_documents`, `rag_analyze_document`) in [mcp-server/rag/knowledge_base.py](mcp-server/rag/knowledge_base.py), [mcp-server/rag/observability.py](mcp-server/rag/observability.py), [mcp-server/rag/runner.py](mcp-server/rag/runner.py), and [mcp-server/server.py](mcp-server/server.py).
  - Express `/api/rag/*` APIs with multi-file & folder Multer uploads, raw PDF/file preview, and background indexing jobs in [backend/src/routes/ragRoutes.js](backend/src/routes/ragRoutes.js), [backend/src/controllers/ragController.js](backend/src/controllers/ragController.js), and [backend/src/services/ragService.js](backend/src/services/ragService.js).
  - Responsive **Document Intelligence Studio** ([frontend/src/components/rag/DocumentIntelligenceStudio.jsx](frontend/src/components/rag/DocumentIntelligenceStudio.jsx), [frontend/src/components/rag/ragApi.js](frontend/src/components/rag/ragApi.js)) integrated into [frontend/src/App.jsx](frontend/src/App.jsx).
  - Phase 6 tests: [mcp-server/tests/test_phase6_rag.py](mcp-server/tests/test_phase6_rag.py), [backend/tests/rag.test.js](backend/tests/rag.test.js), and [frontend/tests/ragApi.test.js](frontend/tests/ragApi.test.js).

## [1.0-phase5] - 2026-12-19

### Added
- **Phase 5 – Natural Language to SQL** complete:
  - LangChain-integrated `DataLyzeSQLDatabase`, `SQLDatabaseToolkit`, `ChatPromptTemplate`, conversational memory, and multi-step self-repairing `SQLAgent` in [mcp-server/nl2sql/agent.py](mcp-server/nl2sql/agent.py) supporting multi-table joins, `GROUP BY` + `HAVING`, window functions, CTEs/subqueries, date filtering, sorting, and pagination.
  - Multi-database isolated connection manager (SQLite, PostgreSQL, MySQL, MongoDB + SQL-to-MongoDB aggregation translation) in [mcp-server/nl2sql/connections.py](mcp-server/nl2sql/connections.py).
  - Schema discovery with PK/FK detection, relationship inference, and TF-IDF schema vector embeddings in [mcp-server/nl2sql/schema_intel.py](mcp-server/nl2sql/schema_intel.py).
  - SQL syntax validation, injection prevention, read-only / RBAC write policy enforcement, query timeout guards, and immutable audit logging in [mcp-server/nl2sql/security.py](mcp-server/nl2sql/security.py).
  - Execution plan analyzer (`EXPLAIN QUERY PLAN`), optimization recommendations, AI SQL explanation, and 9-type auto-visualization engine (`bar`, `line`, `pie`, `scatter`, `histogram`, `box`, `heatmap`, `kpi`, `table`) in [mcp-server/nl2sql/optimizer.py](mcp-server/nl2sql/optimizer.py), [mcp-server/nl2sql/explainer.py](mcp-server/nl2sql/explainer.py), and [mcp-server/nl2sql/visualizer.py](mcp-server/nl2sql/visualizer.py).
  - Query history, saved queries, telemetry observability, CLI runner, and MCP tools (`nl2sql_ask`, `nl2sql_inspect_schema`, `nl2sql_explain_sql`) in [mcp-server/nl2sql/storage.py](mcp-server/nl2sql/storage.py), [mcp-server/nl2sql/observability.py](mcp-server/nl2sql/observability.py), [mcp-server/nl2sql/runner.py](mcp-server/nl2sql/runner.py), and [mcp-server/server.py](mcp-server/server.py).
  - Express `/api/nl2sql/*` REST APIs behind rate limiting in [backend/src/routes/nl2sqlRoutes.js](backend/src/routes/nl2sqlRoutes.js), [backend/src/controllers/nl2sqlController.js](backend/src/controllers/nl2sqlController.js), and [backend/src/services/nl2sqlService.js](backend/src/services/nl2sqlService.js).
  - Responsive frontend **SQL Copilot Studio** ([frontend/src/components/nl2sql/SQLCopilotStudio.jsx](frontend/src/components/nl2sql/SQLCopilotStudio.jsx), [frontend/src/components/nl2sql/SQLVisualizer.jsx](frontend/src/components/nl2sql/SQLVisualizer.jsx), [frontend/src/components/nl2sql/nl2sqlApi.js](frontend/src/components/nl2sql/nl2sqlApi.js)) integrated into [frontend/src/App.jsx](frontend/src/App.jsx).
  - Phase 5 automated tests: [mcp-server/tests/test_phase5_nl2sql.py](mcp-server/tests/test_phase5_nl2sql.py), [backend/tests/nl2sql.test.js](backend/tests/nl2sql.test.js), and [frontend/tests/nl2sqlApi.test.js](frontend/tests/nl2sqlApi.test.js).

## [1.0-phase4] - 2026-12-19

### Added
- **Phase 4 – LLM Integration** complete:
  - Multi-provider LLM abstraction (`OllamaProvider`, `OpenAICompatibleProvider`, `HuggingFaceInferenceProvider`, `LocalGGUFProvider`, `GeminiProvider`, plus built-in deterministic `grounded_analyst` fallback) supporting `llama3`, `gemma`, `mistral`, `phi`, and `qwen` in [mcp-server/llm/providers.py](mcp-server/llm/providers.py).
  - Grounded AI analyst engine in [mcp-server/llm/analyst.py](mcp-server/llm/analyst.py) delivering dataset summarization, quality & missing-value audits, chart explanations across all chart types, business insights (revenue, customers, KPIs, risks, opportunities), PDF-ready Markdown reports, and SSE streaming conversational chat.
  - Session-isolated JSON conversation memory with context-window token trimming in [mcp-server/llm/memory.py](mcp-server/llm/memory.py), 8 reusable prompt templates in [mcp-server/llm/prompts.py](mcp-server/llm/prompts.py), and token/latency/cost observability in [mcp-server/llm/observability.py](mcp-server/llm/observability.py).
  - Prompt-injection guardrails, HTML/script output sanitization, and API-key redaction in [mcp-server/llm/security.py](mcp-server/llm/security.py), plus MCP tool bindings (`llm_summarize_dataset`, `llm_explain_chart`, `llm_chat`) in [mcp-server/server.py](mcp-server/server.py).
  - Express `/api/llm/*` REST & SSE streaming endpoints behind sliding-window rate limiting in [backend/src/routes/llmRoutes.js](backend/src/routes/llmRoutes.js), [backend/src/controllers/llmController.js](backend/src/controllers/llmController.js), [backend/src/services/llmService.js](backend/src/services/llmService.js), and [backend/src/middleware/rateLimiter.js](backend/src/middleware/rateLimiter.js).
  - Frontend **AI Analyst & LLM Studio** ([frontend/src/components/llm/LLMStudio.jsx](frontend/src/components/llm/LLMStudio.jsx), [frontend/src/components/llm/llmApi.js](frontend/src/components/llm/llmApi.js)) integrated into [frontend/src/App.jsx](frontend/src/App.jsx) with provider/model selectors, streaming Markdown/code/citation chat, conversation history, chart explanation, business insights, Markdown/PDF report exports, and observability dashboard.
  - Phase 4 automated tests: [mcp-server/tests/test_phase4_llm.py](mcp-server/tests/test_phase4_llm.py), [backend/tests/llm.test.js](backend/tests/llm.test.js), and [frontend/tests/llmApi.test.js](frontend/tests/llmApi.test.js).

## [1.0-phase3] - 2026-12-19

### Added
- **Phase 3 – Deep Learning** complete:
  - PyTorch neural network prediction (`ConfigurableMLP` regression & classification with Early Stopping and LR Scheduling) in [mcp-server/dl/tabular_nn.py](mcp-server/dl/tabular_nn.py).
  - Text classification (`TextEmbeddingClassifier` BiGRU + tokenization + embeddings) and binary/multi-class sentiment analysis with batch inference & confidence scores in [mcp-server/dl/text_nlp.py](mcp-server/dl/text_nlp.py).
  - Image classification (`SimpleConvNet`, `ResNet18`, `MobileNetV3-Small` transfer learning, TorchVision preprocessing & augmentation) in [mcp-server/dl/vision_cnn.py](mcp-server/dl/vision_cnn.py).
  - Hugging Face Transformers fine-tuning, feature extraction, and inference pipeline in [mcp-server/dl/transformers_hub.py](mcp-server/dl/transformers_hub.py).
  - Evaluation & visualization curves (Training/Validation Loss, Accuracy, Confusion Matrix, ROC Curves, Precision-Recall Curves) in [mcp-server/dl/metrics.py](mcp-server/dl/metrics.py), plus versioned `.pt` checkpoint registry in [mcp-server/dl/registry.py](mcp-server/dl/registry.py).
  - Backend `/api/dl/*` REST endpoints (`train`, `evaluate`, `predict`, `sentiment`, `transformers/features`, `models`, `download`, `delete`) in [backend/src/routes/dlRoutes.js](backend/src/routes/dlRoutes.js), [backend/src/controllers/dlController.js](backend/src/controllers/dlController.js), and [backend/src/services/dlService.js](backend/src/services/dlService.js), sharing [backend/src/utils/pythonRunner.js](backend/src/utils/pythonRunner.js) with ML services.
  - Responsive frontend **Deep Learning Studio** ([frontend/src/components/dl/DLStudio.jsx](frontend/src/components/dl/DLStudio.jsx), [frontend/src/components/dl/DLVisualizations.jsx](frontend/src/components/dl/DLVisualizations.jsx), [frontend/src/components/dl/dlApi.js](frontend/src/components/dl/dlApi.js)) integrated into [frontend/src/App.jsx](frontend/src/App.jsx).
  - Phase 3 test suites: [mcp-server/tests/test_phase3_dl.py](mcp-server/tests/test_phase3_dl.py), [backend/tests/dl.test.js](backend/tests/dl.test.js), and [frontend/tests/dlApi.test.js](frontend/tests/dlApi.test.js).

## [1.0-phase2] - 2026-12-18

### Added
- **Phase 2 – Machine Learning** complete:
  - Leak-free ML preprocessing, feature engineering (`FeatureEngineeringTransformer`, `AutoTabularPreprocessor`), and `VarianceThreshold` + `SelectKBest` feature selection ([mcp-server/ml/preprocessing.py](mcp-server/ml/preprocessing.py)).
  - 6 ML pipelines in [mcp-server/ml/pipelines.py](mcp-server/ml/pipelines.py): Regression, Classification, Customer Segmentation (K-Means + Silhouette auto-k + 2D PCA), Recommendation Engine (Cosine Similarity), Time-Series Forecasting (`TimeSeriesSplit` + 95% confidence bounds), and Anomaly Detection (`IsolationForest` + `LocalOutlierFactor` + Z-Score).
  - Cross-validation (`KFold`, `StratifiedKFold`, `TimeSeriesSplit`), hyperparameter tuning (`RandomizedSearchCV`), `.joblib` model persistence & prediction engine ([mcp-server/ml/registry.py](mcp-server/ml/registry.py)), and Automated ML Report builder ([mcp-server/ml/reporting.py](mcp-server/ml/reporting.py)).
  - Backend ML service, controller, and REST APIs (`/api/ml/*`) in [backend/src/routes/mlRoutes.js](backend/src/routes/mlRoutes.js), [backend/src/controllers/mlController.js](backend/src/controllers/mlController.js), and [backend/src/services/mlService.js](backend/src/services/mlService.js), plus FastMCP ML tools in [mcp-server/server.py](mcp-server/server.py).
  - Responsive frontend **ML Studio** ([frontend/src/components/ml/MLStudio.jsx](frontend/src/components/ml/MLStudio.jsx), [frontend/src/components/ml/MLVisualizations.jsx](frontend/src/components/ml/MLVisualizations.jsx), [frontend/src/components/ml/mlApi.js](frontend/src/components/ml/mlApi.js)) integrated into [frontend/src/App.jsx](frontend/src/App.jsx) with prediction visualizations, live inference playground, model registry, and Markdown/JSON report downloads.
  - Phase 2 test suites: [mcp-server/tests/test_phase2_ml.py](mcp-server/tests/test_phase2_ml.py) and [backend/tests/ml.test.js](backend/tests/ml.test.js).

## [1.0-phase1] - 2026-12-18

### Added
- **Phase 1 – Data Analytics Foundation** complete and verified:
  - Backend integration & security tests ([backend/tests/api.test.js](backend/tests/api.test.js)) using Node's native test runner.
  - Frontend analytics engine & schema inference tests ([frontend/tests/analytics.test.js](frontend/tests/analytics.test.js)).
  - Python MCP server & ingestion pipeline unit tests ([mcp-server/tests/test_phase1_pipeline.py](mcp-server/tests/test_phase1_pipeline.py)).
  - Repository formatting, BOM, and syntax verification script ([scripts/check_quality.py](scripts/check_quality.py)) plus `lint`, `format`, and `test` npm scripts.
  - Centralized JWT configuration helper ([backend/src/config/env.js](backend/src/config/env.js)), shared `safeJsonParse` helper ([backend/src/utils/safeJson.js](backend/src/utils/safeJson.js)), and `.env.example` templates.
  - Project [README.md](README.md) and [CHANGELOG.md](CHANGELOG.md).

### Changed
- Exported Express `app` and `startServer` cleanly from [backend/src/server.js](backend/src/server.js).
- Forwarded query `limit` parameter from [backend/src/services/sqlService.js](backend/src/services/sqlService.js) to [mcp-server/utils/sql_runner.py](mcp-server/utils/sql_runner.py).
- Switched frontend `API_URL` to `import.meta.env.VITE_API_BASE_URL` in [frontend/src/App.jsx](frontend/src/App.jsx) and [frontend/src/pages/Auth.jsx](frontend/src/pages/Auth.jsx).
- Cleaned and pinned dependencies in [backend/package.json](backend/package.json), [frontend/package.json](frontend/package.json), and [mcp-server/requirements.txt](mcp-server/requirements.txt).

### Removed
- Removed duplicate markdown dumps (`Output`, `Output.md`), accumulated temporary uploads, unused root `puppeteer-core` installation, redundant `frontend/src/components/ChartErrorBoundary.jsx` wrapper, dead `_natural_language_data_query` code in `mcp-server/agents/prompt_agent.py`, and unused imports in `App.jsx` and `LandingPage.jsx`.

### Security
- Eliminated hardcoded JWT fallback secrets in source code.
- Restricted CORS origin validation, added `uploadDir` containment check on `/api/analyze`, validated SQL table identifiers on `/api/sql/analyze`, restricted `/api/git/analyze-raw` to HTTPS allowlisted Git hosts, and sanitized `Content-Disposition` filenames on CSV downloads.
