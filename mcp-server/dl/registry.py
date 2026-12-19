"""
Model Management & Versioning Registry for Phase 3 Deep Learning models.
Stores PyTorch state_dict checkpoints (.pt), optional preprocessor sidecars (.joblib),
model versions (v1, v2, ...), architecture metadata, training curves, and metrics.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import torch

DEFAULT_DL_MODELS_DIR = Path(__file__).resolve().parent.parent / "saved_dl_models"


def get_dl_models_dir() -> Path:
    env_dir = os.getenv("DATALYZE_DL_MODELS_DIR")
    target = Path(env_dir) if env_dir else DEFAULT_DL_MODELS_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def _registry_path() -> Path:
    return get_dl_models_dir() / "registry.json"


def _load_registry() -> List[Dict[str, Any]]:
    path = _registry_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_registry(entries: List[Dict[str, Any]]) -> None:
    _registry_path().write_text(json.dumps(entries, indent=2), encoding="utf-8")


def sanitize_dl_model_id(raw_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(raw_id or "")).strip("_")
    if not cleaned:
        raise ValueError("Invalid Deep Learning modelId")
    return cleaned


def _compute_next_version(entries: List[Dict[str, Any]], model_family: str) -> int:
    versions = [
        int(e.get("version", 1))
        for e in entries
        if e.get("model_family") == model_family
    ]
    return (max(versions) + 1) if versions else 1


def save_dl_model(
    *,
    model_id: str,
    model_family: str,
    state_dict: Dict[str, Any],
    checkpoint_config: Dict[str, Any],
    metadata: Dict[str, Any],
    preprocessor: Any = None,
) -> Dict[str, Any]:
    """Saves PyTorch weights (.pt), optional preprocessor sidecar, and versioned registry entry."""
    safe_id = sanitize_dl_model_id(model_id)
    models_dir = get_dl_models_dir()
    pt_path = models_dir / f"{safe_id}.pt"

    torch.save(
        {
            "state_dict": state_dict,
            "config": checkpoint_config,
        },
        pt_path,
    )

    prep_filename = None
    if preprocessor is not None:
        prep_filename = f"{safe_id}.prep.joblib"
        joblib.dump(preprocessor, models_dir / prep_filename, compress=3)

    existing = _load_registry()
    version = _compute_next_version(existing, model_family)

    entry = {
        **metadata,
        "model_id": safe_id,
        "model_family": model_family,
        "version": version,
        "version_label": f"v{version}",
        "artifact_file": pt_path.name,
        "preprocessor_file": prep_filename,
        "artifact_size_bytes": pt_path.stat().st_size,
        "checkpoint_config": checkpoint_config,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }

    updated = [e for e in existing if e.get("model_id") != safe_id]
    updated.insert(0, entry)
    _save_registry(updated)
    return entry


def list_dl_models() -> List[Dict[str, Any]]:
    models_dir = get_dl_models_dir()
    return [
        e for e in _load_registry()
        if (models_dir / e.get("artifact_file", "")).exists()
    ]


def get_dl_model_entry(model_id: str) -> Optional[Dict[str, Any]]:
    safe_id = sanitize_dl_model_id(model_id)
    for e in list_dl_models():
        if e.get("model_id") == safe_id:
            return e
    return None


def get_dl_model_artifact_path(model_id: str) -> Path:
    safe_id = sanitize_dl_model_id(model_id)
    pt_path = get_dl_models_dir() / f"{safe_id}.pt"
    if not pt_path.exists():
        raise FileNotFoundError(f"Deep Learning model '{safe_id}' not found.")
    return pt_path


def load_dl_model_bundle(model_id: str) -> Dict[str, Any]:
    safe_id = sanitize_dl_model_id(model_id)
    entry = get_dl_model_entry(safe_id)
    if not entry:
        raise FileNotFoundError(f"Deep Learning model '{safe_id}' not found.")

    models_dir = get_dl_models_dir()
    pt_path = models_dir / entry["artifact_file"]
    checkpoint = torch.load(pt_path, map_location="cpu", weights_only=False)

    preprocessor = None
    if entry.get("preprocessor_file"):
        prep_path = models_dir / entry["preprocessor_file"]
        if prep_path.exists():
            preprocessor = joblib.load(prep_path)

    return {
        "entry": entry,
        "state_dict": checkpoint["state_dict"],
        "config": checkpoint["config"],
        "preprocessor": preprocessor,
    }


def delete_dl_model(model_id: str) -> bool:
    safe_id = sanitize_dl_model_id(model_id)
    entries = _load_registry()
    target = next((e for e in entries if e.get("model_id") == safe_id), None)
    remaining = [e for e in entries if e.get("model_id") != safe_id]

    models_dir = get_dl_models_dir()
    pt_path = models_dir / f"{safe_id}.pt"
    prep_path = models_dir / f"{safe_id}.prep.joblib"

    existed = pt_path.exists() or target is not None
    if pt_path.exists():
        pt_path.unlink()
    if prep_path.exists():
        prep_path.unlink()
    _save_registry(remaining)
    return existed
