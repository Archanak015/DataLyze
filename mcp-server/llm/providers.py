"""
Multi-Provider LLM Abstraction Layer:
- Ollama
- OpenAI-compatible APIs (OpenAI, Groq, Together, LM Studio, vLLM)
- Hugging Face Inference API
- Local GGUF models (llama-cpp-python / llama.cpp server)
- Google Gemini
- Grounded Statistical Analyst (zero-latency offline deterministic synthesizer)
"""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from .observability import estimate_tokens, record_llm_event
from .security import redact_secrets, sanitize_output_markdown

DEFAULT_CONFIG_FILE = Path(__file__).resolve().parent.parent / "data" / "llm_config.json"

SUPPORTED_MODELS: Dict[str, Dict[str, Any]] = {
    "llama3": {
        "id": "llama3",
        "label": "Llama 3",
        "family": "Meta Llama",
        "aliases": {
            "ollama": "llama3.2",
            "openai_compatible": "llama-3.1-8b-instant",
            "huggingface": "meta-llama/Meta-Llama-3-8B-Instruct",
            "gguf": "llama-3.2-3b-instruct.Q4_K_M.gguf",
            "gemini": "gemini-2.5-flash",
            "grounded_analyst": "llama3-grounded",
        },
    },
    "gemma": {
        "id": "gemma",
        "label": "Gemma",
        "family": "Google Gemma",
        "aliases": {
            "ollama": "gemma2",
            "openai_compatible": "gemma2-9b-it",
            "huggingface": "google/gemma-2-9b-it",
            "gguf": "gemma-2-9b-it.Q4_K_M.gguf",
            "gemini": "gemini-2.5-flash",
            "grounded_analyst": "gemma-grounded",
        },
    },
    "mistral": {
        "id": "mistral",
        "label": "Mistral",
        "family": "Mistral AI",
        "aliases": {
            "ollama": "mistral",
            "openai_compatible": "mistral-small-latest",
            "huggingface": "mistralai/Mistral-7B-Instruct-v0.3",
            "gguf": "mistral-7b-instruct.Q4_K_M.gguf",
            "gemini": "gemini-2.5-flash",
            "grounded_analyst": "mistral-grounded",
        },
    },
    "phi": {
        "id": "phi",
        "label": "Phi",
        "family": "Microsoft Phi",
        "aliases": {
            "ollama": "phi3",
            "openai_compatible": "phi-3-mini-4k-instruct",
            "huggingface": "microsoft/Phi-3-mini-4k-instruct",
            "gguf": "phi-3-mini-4k-instruct.Q4_K_M.gguf",
            "gemini": "gemini-2.5-flash",
            "grounded_analyst": "phi-grounded",
        },
    },
    "qwen": {
        "id": "qwen",
        "label": "Qwen",
        "family": "Alibaba Qwen",
        "aliases": {
            "ollama": "qwen2.5",
            "openai_compatible": "qwen2.5-7b-instruct",
            "huggingface": "Qwen/Qwen2.5-7B-Instruct",
            "gguf": "qwen2.5-7b-instruct.Q4_K_M.gguf",
            "gemini": "gemini-2.5-flash",
            "grounded_analyst": "qwen-grounded",
        },
    },
}


def get_config_path() -> Path:
    env_p = os.getenv("DATALYZE_LLM_CONFIG_PATH")
    p = Path(env_p) if env_p else DEFAULT_CONFIG_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def get_active_llm_config() -> Dict[str, Any]:
    default_cfg = {
        "provider": os.getenv("LLM_DEFAULT_PROVIDER", "ollama"),
        "model": os.getenv("LLM_DEFAULT_MODEL", "llama3"),
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0.2")),
        "max_tokens": int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "900")),
    }
    path = get_config_path()
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                default_cfg.update({k: v for k, v in saved.items() if v is not None})
        except Exception:
            pass
    return default_cfg


def set_active_llm_config(
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    cfg = get_active_llm_config()
    if provider:
        cfg["provider"] = provider.strip().lower()
    if model:
        cfg["model"] = model.strip()
    if temperature is not None:
        cfg["temperature"] = min(max(float(temperature), 0.0), 1.5)
    if max_tokens is not None:
        cfg["max_tokens"] = min(max(int(max_tokens), 64), 4096)
    get_config_path().write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def resolve_model_name(provider: str, model: str) -> str:
    m_low = (model or "llama3").strip().lower()
    if m_low in SUPPORTED_MODELS:
        return SUPPORTED_MODELS[m_low]["aliases"].get(provider, model)
    return model


class BaseLLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def is_configured(self) -> bool:
        pass

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> Dict[str, Any]:
        pass


class OllamaProvider(BaseLLMProvider):
    name = "ollama"

    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "12"))

    def is_configured(self) -> bool:
        return bool(self.base_url)

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> Dict[str, Any]:
        resolved_model = resolve_model_name(self.name, model)
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": resolved_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = (data.get("message") or {}).get("content") or data.get("response") or ""
        prompt_toks = int(data.get("prompt_eval_count") or estimate_tokens(json.dumps(messages)))
        comp_toks = int(data.get("eval_count") or estimate_tokens(text))
        return {
            "text": text,
            "model": resolved_model,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
        }


class OpenAICompatibleProvider(BaseLLMProvider):
    name = "openai_compatible"

    def __init__(self) -> None:
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "15"))

    def is_configured(self) -> bool:
        return bool(self.api_key or "localhost" in self.base_url or "127.0.0.1" in self.base_url)

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> Dict[str, Any]:
        if not self.is_configured():
            raise RuntimeError("OPENAI_API_KEY is not configured for OpenAI-compatible provider.")
        resolved_model = resolve_model_name(self.name, model)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": resolved_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        usage = data.get("usage") or {}
        return {
            "text": text,
            "model": resolved_model,
            "prompt_tokens": int(usage.get("prompt_tokens") or estimate_tokens(json.dumps(messages))),
            "completion_tokens": int(usage.get("completion_tokens") or estimate_tokens(text)),
        }


class HuggingFaceInferenceProvider(BaseLLMProvider):
    name = "huggingface"

    def __init__(self) -> None:
        self.base_url = os.getenv("HF_INFERENCE_BASE_URL", "https://api-inference.huggingface.co/models").rstrip("/")
        self.api_token = os.getenv("HF_API_TOKEN", "").strip()
        self.timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "15"))

    def is_configured(self) -> bool:
        return bool(self.api_token)

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> Dict[str, Any]:
        if not self.api_token:
            raise RuntimeError("HF_API_TOKEN is not configured for Hugging Face Inference.")
        resolved_model = resolve_model_name(self.name, model)
        prompt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"
        headers = {"Authorization": f"Bearer {self.api_token}", "Content-Type": "application/json"}
        payload = {
            "inputs": prompt,
            "parameters": {"max_new_tokens": max_tokens, "temperature": max(temperature, 0.01), "return_full_text": False},
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/{resolved_model}", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        if isinstance(data, list) and data:
            text = data[0].get("generated_text", "")
        elif isinstance(data, dict):
            text = data.get("generated_text", "")
        else:
            text = ""
        return {
            "text": text,
            "model": resolved_model,
            "prompt_tokens": estimate_tokens(prompt),
            "completion_tokens": estimate_tokens(text),
        }


class LocalGGUFProvider(BaseLLMProvider):
    name = "gguf"

    def __init__(self) -> None:
        self.model_path = os.getenv("GGUF_MODEL_PATH", "").strip()
        self.llama_server_url = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
        self.timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "15"))

    def is_configured(self) -> bool:
        return bool(self.model_path and os.path.exists(self.model_path)) or bool(os.getenv("LLAMA_SERVER_URL"))

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> Dict[str, Any]:
        resolved_model = resolve_model_name(self.name, model)
        if self.model_path and os.path.exists(self.model_path):
            try:
                from llama_cpp import Llama  # type: ignore
                llm = Llama(model_path=self.model_path, n_ctx=2048, verbose=False)
                out = llm.create_chat_completion(messages=messages, temperature=temperature, max_tokens=max_tokens)
                text = out["choices"][0]["message"]["content"]
                usage = out.get("usage", {})
                return {
                    "text": text,
                    "model": Path(self.model_path).name,
                    "prompt_tokens": int(usage.get("prompt_tokens") or estimate_tokens(json.dumps(messages))),
                    "completion_tokens": int(usage.get("completion_tokens") or estimate_tokens(text)),
                }
            except ImportError:
                pass

        # Fallback to local llama.cpp HTTP server (/v1/chat/completions)
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.llama_server_url}/v1/chat/completions",
                json={
                    "model": resolved_model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            data = resp.json()
        text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        usage = data.get("usage") or {}
        return {
            "text": text,
            "model": resolved_model,
            "prompt_tokens": int(usage.get("prompt_tokens") or estimate_tokens(json.dumps(messages))),
            "completion_tokens": int(usage.get("completion_tokens") or estimate_tokens(text)),
        }


class GeminiProvider(BaseLLMProvider):
    name = "gemini"

    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        from google import genai

        resolved_model = resolve_model_name(self.name, model)
        sys_parts = [m["content"] for m in messages if m["role"] == "system"]
        user_prompt = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages if m["role"] != "system")
        client = genai.Client(api_key=self.api_key)
        resp = client.models.generate_content(
            model=resolved_model,
            contents=user_prompt,
            config={
                "system_instruction": "\n".join(sys_parts) if sys_parts else None,
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            },
        )
        text = (resp.text or "").strip()
        return {
            "text": text,
            "model": resolved_model,
            "prompt_tokens": estimate_tokens(user_prompt),
            "completion_tokens": estimate_tokens(text),
        }


PROVIDER_REGISTRY: Dict[str, type[BaseLLMProvider]] = {
    "ollama": OllamaProvider,
    "openai_compatible": OpenAICompatibleProvider,
    "huggingface": HuggingFaceInferenceProvider,
    "gguf": LocalGGUFProvider,
    "gemini": GeminiProvider,
}


def get_provider_catalog() -> Dict[str, Any]:
    active = get_active_llm_config()
    providers = [
        {
            "id": "ollama",
            "name": "Ollama (Local)",
            "configured": OllamaProvider().is_configured(),
            "endpoint": os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        },
        {
            "id": "openai_compatible",
            "name": "OpenAI-Compatible API",
            "configured": OpenAICompatibleProvider().is_configured(),
            "has_api_key": bool(os.getenv("OPENAI_API_KEY", "").strip()),
        },
        {
            "id": "huggingface",
            "name": "Hugging Face Inference",
            "configured": HuggingFaceInferenceProvider().is_configured(),
            "has_api_key": bool(os.getenv("HF_API_TOKEN", "").strip()),
        },
        {
            "id": "gguf",
            "name": "Local GGUF (llama.cpp)",
            "configured": LocalGGUFProvider().is_configured(),
            "has_model_file": bool(os.getenv("GGUF_MODEL_PATH", "").strip()),
        },
        {
            "id": "gemini",
            "name": "Google Gemini",
            "configured": GeminiProvider().is_configured(),
            "has_api_key": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        },
        {
            "id": "grounded_analyst",
            "name": "Grounded Statistical Analyst (Built-in)",
            "configured": True,
        },
    ]
    return {
        "success": True,
        "active": active,
        "providers": providers,
        "models": list(SUPPORTED_MODELS.values()),
    }


def invoke_llm_with_observability(
    messages: List[Dict[str, str]],
    *,
    action: str,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    fallback_fn: Any = None,
) -> Dict[str, Any]:
    """
    Executes an LLM request against the selected provider, sanitizes outputs,
    records token/latency/cost observability, and falls back deterministically
    to grounded statistical synthesis if the external provider is offline.
    """
    cfg = get_active_llm_config()
    active_provider = (provider or cfg["provider"]).strip().lower()
    active_model = model or cfg["model"]
    temp = float(temperature if temperature is not None else cfg["temperature"])
    max_tok = int(max_tokens if max_tokens is not None else cfg["max_tokens"])

    t0 = time.perf_counter()
    if active_provider != "grounded_analyst" and active_provider in PROVIDER_REGISTRY:
        prov_instance = PROVIDER_REGISTRY[active_provider]()
        try:
            res = prov_instance.generate(
                messages,
                model=active_model,
                temperature=temp,
                max_tokens=max_tok,
            )
            text = sanitize_output_markdown(res.get("text", ""))
            if text:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                event = record_llm_event(
                    provider=active_provider,
                    model=res.get("model", active_model),
                    action=action,
                    prompt_tokens=res.get("prompt_tokens", 0),
                    completion_tokens=res.get("completion_tokens", 0),
                    latency_ms=latency_ms,
                    status="success",
                )
                return {
                    "text": text,
                    "provider": active_provider,
                    "model": res.get("model", active_model),
                    "used_fallback": False,
                    "telemetry": event,
                }
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            record_llm_event(
                provider=active_provider,
                model=resolve_model_name(active_provider, active_model),
                action=action,
                prompt_tokens=estimate_tokens(json.dumps(messages)),
                completion_tokens=0,
                latency_ms=latency_ms,
                status="error",
                error_message=redact_secrets(str(exc)),
            )
            if fallback_fn is None:
                raise

    # Deterministic grounded analytical fallback
    t1 = time.perf_counter()
    fallback_text = sanitize_output_markdown(fallback_fn() if callable(fallback_fn) else "")
    latency_ms = (time.perf_counter() - t1) * 1000.0
    p_toks = estimate_tokens(json.dumps(messages))
    c_toks = estimate_tokens(fallback_text)
    event = record_llm_event(
        provider="grounded_analyst" if active_provider == "grounded_analyst" else f"{active_provider}->grounded_fallback",
        model=resolve_model_name(active_provider, active_model),
        action=action,
        prompt_tokens=p_toks,
        completion_tokens=c_toks,
        latency_ms=latency_ms,
        status="fallback" if active_provider != "grounded_analyst" else "success",
    )
    return {
        "text": fallback_text,
        "provider": "grounded_analyst" if active_provider == "grounded_analyst" else active_provider,
        "model": resolve_model_name(active_provider, active_model),
        "used_fallback": active_provider != "grounded_analyst",
        "telemetry": event,
    }
