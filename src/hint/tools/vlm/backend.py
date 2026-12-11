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
from typing import Any, Protocol, Sequence
from urllib.request import Request, urlopen

from PIL import Image


class VisionLanguageModel(Protocol):
    def generate(self, images: Sequence[Image.Image], prompt: str, *, max_new_tokens: int) -> str: ...


@dataclass
class ChatCompletionsModel:
    """Multimodal Chat Completions transport (hosted models or local servers)."""

    base_url: str
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    timeout: float = 120.0
    token_limit_field: str = "max_completion_tokens"
    minimum_completion_tokens: int = 0
    extra_body: dict[str, Any] = field(default_factory=dict)

    def generate(self, images: Sequence[Image.Image], prompt: str, *, max_new_tokens: int) -> str:
        content = []
        for image in images:
            buffer = BytesIO()
            image.convert("RGB").save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
        content.append({"type": "text", "text": prompt})
        payload = {
            **self.extra_body,
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            self.token_limit_field: max(max_new_tokens, self.minimum_completion_tokens),
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            headers["Authorization"] = f"Bearer {os.environ[self.api_key_env]}"
        request = Request(self.base_url.rstrip("/") + "/chat/completions",
                          data=json.dumps(payload).encode(), headers=headers)
        with urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)
        return result["choices"][0]["message"]["content"].strip()


def build_vlm(settings: dict[str, Any]) -> VisionLanguageModel:
    backend = settings.get("backend", "local")
    if backend == "local":
        from hint.tools.vlm.qwen_runtime import load_qwen_runtime
        return load_qwen_runtime(settings["model_path"], settings.get("model_class", "auto"))
    if backend == "chat_completions":
        model = settings.get("model") or os.environ[settings["model_env"]]
        base_url = settings.get("base_url") or os.environ[settings["base_url_env"]]
        return ChatCompletionsModel(
            base_url=base_url, model=model,
            api_key_env=settings.get("api_key_env", "OPENAI_API_KEY"),
            timeout=float(settings.get("timeout", 120)),
            token_limit_field=settings.get("token_limit_field", "max_completion_tokens"),
            minimum_completion_tokens=int(settings.get("minimum_completion_tokens", 0)),
            extra_body=dict(settings.get("extra_body", {})),
        )
    raise ValueError(f"Unknown VLM backend: {backend}")


_models: dict[str, VisionLanguageModel] = {}
_active: ContextVar[VisionLanguageModel | None] = ContextVar("hint_slow_model", default=None)
_default_slow: VisionLanguageModel | None = None


def get_vlm_backend(config: dict[str, Any] | None = None, *, role: str = "slow") -> VisionLanguageModel:
    if role == "slow" and config is None:
        bound = _active.get() or _default_slow
        if bound is not None:
            return bound
    if config is None:
        from hint.core.project_config import load_project_config
        config = load_project_config()
    settings = dict(config.get("agents", {}).get(role, {}).get("model", {}))
    if not settings:
        if role != "slow":
            raise ValueError("agents.fast.model is required for the VLM monitor")
        # Preserve the established default checkpoint and environment overrides.
        from hint.tools.vlm.qwen_runtime import resolve_qwen_model_settings
        path, model_class = resolve_qwen_model_settings(config)
        settings = {"backend": "local", "model_path": path, "model_class": model_class}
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
    _models.clear()
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
