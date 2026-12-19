"""
Phase 8: Research Features Platform (lazy exports to minimize CLI startup latency).
"""

__all__ = [
    "explain_model_predictions",
    "detect_hallucinations",
    "evaluate_rag_pipeline",
    "evaluate_ai_safety",
    "process_multilingual_query",
    "run_benchmark_suite",
    "run_efficient_inference_pipeline",
    "log_experiment_run",
    "list_experiment_runs",
    "compare_experiment_runs",
    "delete_experiment_run",
]


def __getattr__(name: str):
    if name == "explain_model_predictions":
        from .xai import explain_model_predictions
        return explain_model_predictions
    if name == "detect_hallucinations":
        from .hallucination import detect_hallucinations
        return detect_hallucinations
    if name == "evaluate_rag_pipeline":
        from .rag_eval import evaluate_rag_pipeline
        return evaluate_rag_pipeline
    if name == "evaluate_ai_safety":
        from .safety import evaluate_ai_safety
        return evaluate_ai_safety
    if name == "process_multilingual_query":
        from .multilingual import process_multilingual_query
        return process_multilingual_query
    if name == "run_benchmark_suite":
        from .benchmarks import run_benchmark_suite
        return run_benchmark_suite
    if name == "run_efficient_inference_pipeline":
        from .inference import run_efficient_inference_pipeline
        return run_efficient_inference_pipeline
    if name in {"log_experiment_run", "list_experiment_runs", "compare_experiment_runs", "delete_experiment_run"}:
        from . import experiments
        return getattr(experiments, name)
    raise AttributeError(f"module 'research' has no attribute {name!r}")
