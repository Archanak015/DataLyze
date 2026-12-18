# Changelog

All notable changes to **DataLyze** are documented in this file.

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
