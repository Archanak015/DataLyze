"""
CLI Runner for Phase 8 Research Features Platform (with lazy module imports per action).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

MCP_ROOT = Path(__file__).resolve().parent.parent
if str(MCP_ROOT) not in sys.path:
    sys.path.insert(0, str(MCP_ROOT))


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "item"):
        return _sanitize_json(obj.item())
    return obj


def execute_research_action(action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = payload or {}

    if action == "xai_explain":
        from research.xai import explain_model_predictions
        return explain_model_predictions(
            rows=payload.get("rows"),
            target_column=payload.get("targetColumn"),
            row_index=int(payload.get("rowIndex") or 0),
            dataset_name=payload.get("datasetName") or "xai_dataset",
            log_experiment=bool(payload.get("logExperiment", True)),
        )

    if action == "hallucination_check":
        from research.hallucination import detect_hallucinations
        return detect_hallucinations(
            answer=payload.get("answer") or "",
            contexts=payload.get("contexts") or [],
            question=payload.get("question") or "",
            log_experiment=bool(payload.get("logExperiment", True)),
        )

    if action == "rag_eval":
        from research.rag_eval import evaluate_rag_pipeline
        return evaluate_rag_pipeline(
            samples=payload.get("samples"),
            collection=payload.get("collection"),
            log_experiment=bool(payload.get("logExperiment", True)),
        )

    if action == "safety_audit":
        from research.safety import evaluate_ai_safety
        return evaluate_ai_safety(
            payload.get("text") or "",
            log_experiment=bool(payload.get("logExperiment", True)),
        )

    if action == "multilingual_process":
        from research.multilingual import process_multilingual_query
        return process_multilingual_query(
            query=payload.get("query") or "",
            target_language=payload.get("targetLanguage"),
            execute_analytics=bool(payload.get("executeAnalytics", True)),
            provider=payload.get("provider"),
            model=payload.get("model"),
        )

    if action == "benchmark_run":
        from research.benchmarks import run_benchmark_suite
        return run_benchmark_suite(
            dataset_size=int(payload.get("datasetSize") or 240),
            log_experiment=bool(payload.get("logExperiment", True)),
        )

    if action == "efficient_inference":
        from research.inference import run_efficient_inference_pipeline
        return run_efficient_inference_pipeline(
            batch_size=int(payload.get("batchSize") or 32),
            input_dim=int(payload.get("inputDim") or 64),
            hidden_dim=int(payload.get("hiddenDim") or 128),
            use_cache=bool(payload.get("useCache", True)),
            log_experiment=bool(payload.get("logExperiment", True)),
        )

    if action == "experiments_list":
        from research.experiments import list_experiment_runs
        return {
            "success": True,
            "runs": list_experiment_runs(
                run_type=payload.get("runType"),
                experiment_name=payload.get("experimentName"),
            ),
        }

    if action == "experiments_log":
        from research.experiments import log_experiment_run
        run = log_experiment_run(
            experiment_name=payload.get("experimentName") or "Custom Experiment",
            run_type=payload.get("runType") or "custom",
            params=payload.get("params"),
            metrics=payload.get("metrics"),
            tags=payload.get("tags"),
            notes=payload.get("notes") or "",
        )
        return {"success": True, "run": run}

    if action == "experiments_compare":
        from research.experiments import compare_experiment_runs
        return compare_experiment_runs(payload.get("runIds") or [])

    if action == "experiments_delete":
        from research.experiments import delete_experiment_run
        deleted = delete_experiment_run(payload.get("runId") or "")
        return {"success": deleted, "deleted": deleted}

    raise ValueError(f"Unknown research action: {action}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if len(sys.argv) < 2:
        print(json.dumps({"success": False, "error": "Research action required"}))
        return 1

    action = sys.argv[1]
    payload: Dict[str, Any] = {}
    if len(sys.argv) >= 3 and sys.argv[2] and os.path.exists(sys.argv[2]):
        with open(sys.argv[2], "r", encoding="utf-8") as f:
            payload = json.load(f)

    try:
        result = execute_research_action(action, payload)
        print(json.dumps(_sanitize_json(result), ensure_ascii=False, default=str))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
