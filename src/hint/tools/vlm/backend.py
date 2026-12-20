"""Model-independent image/text generation for both agents.

Backends return text; task and monitoring schemas belong to the agents. Model
names and credentials are configuration, not hard-coded provider assumptions.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from io import BytesIO
import json
import os
import time
from typing import Any, Protocol, Sequence

import requests
from PIL import Image

from hint.tools.profiling import PROFILER


class VisionLanguageModel(Protocol):
    def generate(self, images: Sequence[Image.Image], prompt: str, *, max_new_tokens: int) -> str: ...


class ChoiceScorer(Protocol):
    """One distribution per question, in the order of its single-token choices."""

    def score_choices(self, images: Sequence[Image.Image],
                      questions: list[tuple[str, str]]) -> list[list[float]]: ...


class OnlineVLMError(RuntimeError):
    """The API did not return a usable model answer."""


def _image_url(image: Image.Image, fmt: str) -> str:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format=fmt, quality=95)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/{fmt.lower()};base64,{encoded}"


@dataclass
class OnlineVLM:
    base_url: str
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    timeout: float | None = None
    _session: requests.Session = field(default_factory=requests.Session, init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.api_key_env and not os.getenv(self.api_key_env, "").strip():
            raise ValueError(f"Set {self.api_key_env} for online VLM {self.model}")

    def _post(self, path: str, payload: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            headers["Authorization"] = f"Bearer {os.environ[self.api_key_env].strip()}"
        url = self.base_url.rstrip("/") + path
        try:
            with PROFILER.section("grounding/online_vlm"):
                started = time.perf_counter()
                try:
                    response = self._session.post(
                        url, json=payload, headers=headers, timeout=self.timeout,
                        allow_redirects=False,
                    )
                finally:
                    # Wire time only: image encoding and JSON parsing stay outside.
                    PROFILER.observe("slow/api", (time.perf_counter() - started) * 1000.0)
                if not 200 <= response.status_code < 300:
                    request_id = response.headers.get("x-request-id")
                    raise OnlineVLMError(f"{self.model} HTTP {response.status_code}, request {request_id}")
                result = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise OnlineVLMError(f"{self.model} request failed: {type(exc).__name__}") from exc
        if not isinstance(result, dict):
            raise OnlineVLMError("Expected a JSON object from the VLM")
        return result


@dataclass
class ChatCompletionsModel(OnlineVLM):
    token_limit_field: str = "max_completion_tokens"
    minimum_completion_tokens: int = 0
    extra_body: dict[str, Any] = field(default_factory=dict)
    image_format = "JPEG"

    def generate(self, images: Sequence[Image.Image], prompt: str, *, max_new_tokens: int) -> str:
        content = [{"type": "image_url", "image_url": {"url": _image_url(image, self.image_format)}}
                   for image in images]
        content.append({"type": "text", "text": prompt})
        payload = {
            **self.extra_body,
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            self.token_limit_field: max(max_new_tokens, self.minimum_completion_tokens),
        }
        result = self._post("/chat/completions", payload)
        try:
            return result["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise OnlineVLMError("Missing chat completion text") from exc


@dataclass
class ResponsesModel(OnlineVLM):
    timeout: float | None = 120.0
    reasoning_effort: str | None = None
    minimum_completion_tokens: int = 0
    extra_body: dict[str, Any] = field(default_factory=dict)

    def generate(self, images: Sequence[Image.Image], prompt: str, *, max_new_tokens: int) -> str:
        content = [{"type": "input_image", "image_url": _image_url(image, "JPEG"), "detail": "high"}
                   for image in images]
        content.append({"type": "input_text", "text": prompt})
        payload = {
            **self.extra_body,
            "model": self.model,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": max(max_new_tokens, self.minimum_completion_tokens),
            "store": False,
        }
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        result = self._post("/responses", payload)
        if result.get("status") != "completed":
            reason = (result.get("incomplete_details") or {}).get("reason")
            raise OnlineVLMError(f"{self.model} response incomplete: {reason or result.get('status')}")
        text = "\n".join(
            part.get("text", "") for item in result.get("output", []) if item.get("type") == "message"
            for part in item.get("content", []) if part.get("type") == "output_text"
        ).strip()
        if not text:
            raise OnlineVLMError(f"{self.model} returned no output text")
        return text


def build_vlm(settings: dict[str, Any]) -> VisionLanguageModel:
    backend = settings.get("backend", "local")
    if backend == "local":
        from hint.tools.vlm.qwen_runtime import load_qwen_runtime
        return load_qwen_runtime(
            settings["model_path"], settings.get("model_class", "auto"), device=settings.get("device"),
        )
    if backend in {"online_vlm", "chat_completions"}:
        api = settings.get("api", "responses" if backend == "online_vlm" else backend)
        base_url = settings.get("base_url")
        if not base_url:
            env = settings.get("base_url_env")
            base_url = os.environ[env] if env else os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        options = dict(
            base_url=base_url, model=settings.get("model") or os.environ[settings["model_env"]],
            api_key_env=settings.get("api_key_env", "OPENAI_API_KEY"),
            minimum_completion_tokens=int(settings.get("minimum_completion_tokens", 0)),
            extra_body=dict(settings.get("extra_body", {})),
        )
        if "timeout" in settings:
            options["timeout"] = float(settings["timeout"])
        if api == "responses":
            return ResponsesModel(**options, reasoning_effort=settings.get("reasoning_effort"))
        if api == "chat_completions":
            return ChatCompletionsModel(
                **options, token_limit_field=settings.get("token_limit_field", "max_completion_tokens"),
            )
        raise ValueError(f"Unknown online VLM API: {api}")
    raise ValueError(f"Unknown VLM backend: {backend}")


_models: dict[str, VisionLanguageModel] = {}
_active: ContextVar[VisionLanguageModel | None] = ContextVar("hint_slow_model", default=None)
_default_slow: VisionLanguageModel | None = None


def resolve_vlm_settings(config: dict[str, Any], *, role: str = "slow") -> dict[str, Any]:
    """Resolve the same model settings for serving and replay."""
    settings = dict(config.get("agents", {}).get(role, {}).get("model", {}))
    if not settings:
        if role != "slow":
            raise ValueError("agents.fast.model is required for the VLM monitor")
        # Preserve the established default checkpoint and environment overrides.
        from hint.tools.vlm.qwen_runtime import resolve_qwen_model_settings
        path, model_class = resolve_qwen_model_settings(config)
        settings = {"backend": "local", "model_path": path, "model_class": model_class}
    return settings


def get_vlm_backend(config: dict[str, Any] | None = None, *, role: str = "slow") -> VisionLanguageModel:
    if role == "slow" and config is None:
        bound = _active.get() or _default_slow
        if bound is not None:
            return bound
    if config is None:
        from hint.core.project_config import load_project_config
        config = load_project_config()
    settings = resolve_vlm_settings(config, role=role)
    key = json.dumps(settings, sort_keys=True)
    if key not in _models:
        _models[key] = build_vlm(settings)
    return _models[key]


def initialize_vlm_backend(config: dict[str, Any]) -> VisionLanguageModel:
    global _default_slow
    _default_slow = get_vlm_backend(config)
    return _default_slow


@contextmanager
def use_vlm_backend(model: VisionLanguageModel):
    """Bind a slow agent's model for nested grounding/recognition calls."""
    token = _active.set(model)
    try:
        yield
    finally:
        _active.reset(token)


def is_model_ready() -> bool:
    return _default_slow is not None


def release_vlm_backends() -> None:
    import gc
    global _default_slow
    _default_slow = None
    for model in _models.values():
        if isinstance(model, OnlineVLM):
            model._session.close()
    _models.clear()
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
