"""
ingestion_pipeline.py
Schema-independent data cleaning, normalization, and metadata extraction
for any tabular dataset (CSV, Excel, JSON, SQL, etc.) prior to MongoDB persistence.
"""

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from .copilot_engine import infer_dataset_schema, clean_numeric_value


NULL_MARKERS = {"", "na", "n/a", "null", "none", "nan", "nil", "undefined"}


def _sanitize_mongo_key(col_name: str, used_keys: set) -> str:
    """Sanitizes column names so they are safe MongoDB field names & index paths."""
    raw = str(col_name).strip() or "column"
    safe = raw.replace(".", "_").replace("$", "_")
    if safe == "_id":
        safe = "record_id"
    candidate = safe
    suffix = 1
    while candidate in used_keys:
        candidate = f"{safe}_{suffix}"
        suffix += 1
    used_keys.add(candidate)
    return candidate


def _json_safe_value(val: Any) -> Any:
    """Converts numpy/pandas scalars and NaN/Inf into JSON/MongoDB-safe primitives."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int,)):
        return int(val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        if val.is_integer():
            return int(val)
        return round(float(val), 6)
    try:
        if pd.isna(val):
            return None
    except Exception:
        pass
    if hasattr(val, "item"):
        try:
            return _json_safe_value(val.item())
        except Exception:
            pass
    if hasattr(val, "isoformat"):
        try:
            return val.isoformat()
        except Exception:
            pass
    return str(val).strip()


def clean_and_normalize_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Cleans, normalizes, and extracts schema + statistical metadata from any DataFrame.
    Returns:
      {
        "original_records": [...],
        "cleaned_records": [...],
        "metadata": { ... }
      }
    """
    if df is None or df.empty:
        return {
            "original_records": [],
            "cleaned_records": [],
            "metadata": {
                "total_rows_original": 0,
                "total_rows_cleaned": 0,
                "total_columns": 0,
                "duplicates_removed": 0,
                "missing_cells_original": 0,
                "missing_cells_cleaned": 0,
                "column_names": [],
                "field_map": {},
                "schema_types": {},
                "numeric_columns": [],
                "text_columns": [],
                "date_columns": [],
                "boolean_columns": [],
                "id_columns": [],
                "recommended_indexes": [],
                "column_stats": {}
            }
        }

    # 1. Preserve original records (JSON-safe)
    used_keys = set()
    field_map: Dict[str, str] = {}
    for col in df.columns:
        field_map[str(col)] = _sanitize_mongo_key(str(col), used_keys)

    original_records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        rec = {}
        for col in df.columns:
            mongo_key = field_map[str(col)]
            rec[mongo_key] = _json_safe_value(row[col])
        original_records.append(rec)

    missing_cells_original = int(df.isnull().sum().sum())

    # 2. Clean & Normalize working copy
    clean_df = df.copy()
    clean_df.columns = [field_map[str(c)] for c in clean_df.columns]

    # Trim strings & normalize missing value markers
    for col in clean_df.columns:
        if clean_df[col].dtype == object or str(clean_df[col].dtype) == "string":
            def _clean_cell(v):
                if v is None:
                    return None
                try:
                    if pd.isna(v):
                        return None
                except Exception:
                    pass
                s = str(v).strip()
                if s.lower() in NULL_MARKERS:
                    return None
                return s
            clean_df[col] = clean_df[col].map(_clean_cell)

    missing_cells_cleaned = int(clean_df.isnull().sum().sum())

    # Deduplicate exact duplicate rows
    before_dedup = len(clean_df)
    clean_df = clean_df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(clean_df))

    # 3. Infer schema on cleaned dataframe
    schema = infer_dataset_schema(clean_df)

    # Apply normalized typed values back into clean_df
    for col in schema["numeric_cols"]:
        clean_df[col] = schema["cleaned_numeric"][col]

    for col in schema["boolean_cols"]:
        clean_df[col] = schema["cleaned_booleans"][col]

    for col in schema["date_cols"]:
        dt_s = schema["cleaned_dates"][col]
        clean_df[col] = dt_s.map(lambda d: d.strftime("%Y-%m-%d") if pd.notna(d) else None)

    # Build cleaned records list
    cleaned_records: List[Dict[str, Any]] = []
    for _, row in clean_df.iterrows():
        rec = {}
        for col in clean_df.columns:
            rec[col] = _json_safe_value(row[col])
        cleaned_records.append(rec)

    # 4. Compute per-column metadata & select recommended MongoDB indexes
    column_stats: Dict[str, Any] = {}
    recommended_indexes: List[str] = []

    for col in clean_df.columns:
        ctype = schema["col_types"].get(col, "text")
        null_cnt = int(clean_df[col].isnull().sum())
        non_null = clean_df[col].dropna()
        uniq_cnt = int(non_null.nunique())

        col_meta: Dict[str, Any] = {
            "type": ctype,
            "is_id": col in schema["id_cols"],
            "null_count": null_cnt,
            "unique_count": uniq_cnt
        }

        if ctype == "numeric" and not non_null.empty:
            num_s = pd.to_numeric(non_null, errors="coerce").dropna()
            if not num_s.empty:
                col_meta["min"] = _json_safe_value(float(num_s.min()))
                col_meta["max"] = _json_safe_value(float(num_s.max()))
                col_meta["mean"] = round(float(num_s.mean()), 4)
                col_meta["median"] = round(float(num_s.median()), 4)
                recommended_indexes.append(col)
        elif ctype in {"date", "boolean"}:
            recommended_indexes.append(col)
        elif ctype == "text":
            if col in schema["id_cols"] or uniq_cnt <= max(50, int(len(clean_df) * 0.5)):
                recommended_indexes.append(col)

        column_stats[col] = col_meta

    # Cap auto-indexes at 15 most relevant fields (preserving IDs, numeric, dates, categories)
    if len(recommended_indexes) > 15:
        priority = (
            [c for c in schema["id_cols"] if c in recommended_indexes]
            + [c for c in schema["numeric_cols"] if c in recommended_indexes]
            + [c for c in schema["date_cols"] if c in recommended_indexes]
            + [c for c in schema["text_cols"] if c in recommended_indexes]
        )
        seen_idx = set()
        recommended_indexes = [c for c in priority if not (c in seen_idx or seen_idx.add(c))][:15]

    metadata = {
        "total_rows_original": int(before_dedup),
        "total_rows_cleaned": int(len(clean_df)),
        "total_columns": int(clean_df.shape[1]),
        "duplicates_removed": duplicates_removed,
        "missing_cells_original": missing_cells_original,
        "missing_cells_cleaned": missing_cells_cleaned,
        "column_names": list(clean_df.columns),
        "original_column_names": [str(c) for c in df.columns],
        "field_map": field_map,
        "schema_types": schema["col_types"],
        "numeric_columns": schema["numeric_cols"],
        "text_columns": schema["text_cols"],
        "date_columns": schema["date_cols"],
        "boolean_columns": schema["boolean_cols"],
        "id_columns": schema["id_cols"],
        "recommended_indexes": recommended_indexes,
        "column_stats": column_stats
    }

    return {
        "original_records": original_records,
        "cleaned_records": cleaned_records,
        "metadata": metadata
    }


def prepare_ingestion_bundle(file_path: str, bundle_output_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Loads dataset from file_path, performs cleaning/normalization/metadata extraction,
    and writes the full ingestion bundle to a temporary JSON file for fast Node/MongoDB insertion.
    """
    import server
    df = server.load_dataset(file_path)
    result = clean_and_normalize_dataframe(df)

    if bundle_output_path is None:
        src = Path(file_path)
        bundle_output_path = str(src.with_name(f"{src.stem}.ingestion_bundle.json"))

    with open(bundle_output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)

    return {
        "bundle_path": bundle_output_path,
        "metadata": result["metadata"],
        "preview_rows": result["cleaned_records"][:50]
    }
