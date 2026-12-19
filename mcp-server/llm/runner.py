"""
CLI runner for Phase 4 LLM Integration Platform.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

MCP_ROOT = Path(__file__).resolve().parent.parent
if str(MCP_ROOT) not in sys.path:
    sys.path.insert(0, str(MCP_ROOT))

import server  # noqa: E402
from llm.analyst import (  # noqa: E402
    analyze_business_insights,
    conversational_chat,
    explain_chart,
    generate_ai_report,
    stream_conversational_chat,
    summarize_dataset,
)
from llm.memory import delete_conversation, list_conversations, load_conversation  # noqa: E402
from llm.observability import get_observability_summary  # noqa: E402
from llm.prompts import list_prompt_templates  # noqa: E402
from llm.providers import get_provider_catalog, set_active_llm_config  # noqa: E402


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


def _load_optional_df(payload: Dict[str, Any]) -> Optional[pd.DataFrame]:
    rows = payload.get("rows")
    if isinstance(rows, list) and len(rows) > 0:
        return pd.DataFrame(rows)

    dataset_id = payload.get("datasetId")
    collection_name = payload.get("collectionName")
    if dataset_id or collection_name:
        try:
            from agents.copilot_engine import _load_dataframe_from_mongodb
            mongo_df, _ = _load_dataframe_from_mongodb(dataset_id, collection_name)
            if mongo_df is not None and not mongo_df.empty:
                return mongo_df
        except Exception:
            pass

    file_path = payload.get("filePath")
    if file_path and os.path.exists(file_path):
        return server.load_dataset(file_path)

    return None


def _require_df(payload: Dict[str, Any]) -> pd.DataFrame:
    df = _load_optional_df(payload)
    if df is None or df.empty:
        raise ValueError("No dataset rows, MongoDB datasetId, or valid filePath supplied.")
    return df


def execute_llm_action(action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = payload or {}
    dataset_name = payload.get("datasetName") or "Active Dataset"
    provider = payload.get("provider") or None
    model = payload.get("model") or None

    if action == "providers":
        return get_provider_catalog()

    if action == "config":
        updated = set_active_llm_config(
            provider=payload.get("provider"),
            model=payload.get("model"),
            temperature=payload.get("temperature"),
            max_tokens=payload.get("maxTokens"),
        )
        return {"success": True, "active": updated}

    if action == "prompts":
        return {"success": True, "templates": list_prompt_templates()}

    if action == "observability":
        return get_observability_summary()

    if action == "list_conversations":
        return {"success": True, "conversations": list_conversations()}

    if action == "get_conversation":
        conv = load_conversation(payload.get("sessionId") or "default")
        return {"success": True, "conversation": conv}

    if action == "delete_conversation":
        deleted = delete_conversation(payload.get("sessionId") or "default")
        return {"success": deleted, "deleted": deleted}

    if action == "summarize":
        df = _require_df(payload)
        return summarize_dataset(df, dataset_name=dataset_name, provider=provider, model=model)

    if action == "explain_chart":
        df = _require_df(payload)
        return explain_chart(
            df,
            chart_type=payload.get("chartType", "bar"),
            x_column=payload.get("xColumn"),
            y_column=payload.get("yColumn"),
            dataset_name=dataset_name,
            provider=provider,
            model=model,
        )

    if action in {"trends", "recommendations", "business"}:
        df = _require_df(payload)
        return analyze_business_insights(
            df,
            dataset_name=dataset_name,
            focus=action,
            provider=provider,
            model=model,
        )

    if action == "report":
        df = _require_df(payload)
        return generate_ai_report(
            df,
            dataset_name=dataset_name,
            report_type=payload.get("reportType", "executive_summary"),
            provider=provider,
            model=model,
        )

    if action == "chat":
        df = _load_optional_df(payload)
        return conversational_chat(
            question=payload.get("question", ""),
            df=df,
            dataset_name=dataset_name,
            session_id=payload.get("sessionId") or "default",
            chart_context=payload.get("chartContext"),
            provider=provider,
            model=model,
        )

    raise ValueError(f"Unknown LLM runner action: {action}")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if len(sys.argv) < 2:
        print(json.dumps({"success": False, "error": "LLM runner action required"}))
        return 1

    action = sys.argv[1]
    payload: Dict[str, Any] = {}
    if len(sys.argv) >= 3 and sys.argv[2] and os.path.exists(sys.argv[2]):
        with open(sys.argv[2], "r", encoding="utf-8") as f:
            payload = json.load(f)

    try:
        if action == "chat_stream":
            df = _load_optional_df(payload)
            for chunk in stream_conversational_chat(
                question=payload.get("question", ""),
                df=df,
                dataset_name=payload.get("datasetName") or "Active Dataset",
                session_id=payload.get("sessionId") or "default",
                chart_context=payload.get("chartContext"),
                provider=payload.get("provider") or None,
                model=payload.get("model") or None,
            ):
                print(json.dumps(_sanitize_json(chunk), ensure_ascii=False), flush=True)
            return 0

        result = execute_llm_action(action, payload)
        print(json.dumps(_sanitize_json(result), ensure_ascii=False))
        return 0
    except Exception as exc:
        if action == "chat_stream":
            print(json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=False), flush=True)
        else:
            print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
