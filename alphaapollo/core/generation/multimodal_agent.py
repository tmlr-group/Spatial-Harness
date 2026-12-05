"""OpenAI-compatible multimodal policy client with audit-safe telemetry."""

from __future__ import annotations

import base64
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlparse

from openai import OpenAI


def ensure_image_placeholders(text: str, image_count: int) -> str:
    """Keep supplied marker order and append only missing image slots."""
    count = text.count("<image>")
    if count > image_count:
        raise ValueError("More image placeholders than supplied images")
    if count == image_count:
        return text
    missing = "\n".join("<image>" for _ in range(image_count - count))
    return missing + "\n" + text if count == 0 else text + "\n" + missing


def completion_request_options(
    model_name: str,
    max_tokens: int,
    *,
    enable_thinking: Optional[bool],
    base_url: str,
    provider_extra_body: Mapping[str, Any] | None = None,
) -> dict:
    """Translate the logical token/thinking settings to provider request fields."""
    model_leaf = str(model_name).rsplit("/", 1)[-1].lower()
    token_field = "max_completion_tokens" if model_leaf.startswith("gpt-5") else "max_tokens"
    options = {token_field: max_tokens}
    extra_body = dict(provider_extra_body or {})
    hostname = urlparse(str(base_url)).hostname
    if enable_thinking is not None and hostname != "api.openai.com":
        if hostname == "openrouter.ai" or (hostname or "").endswith(".openrouter.ai"):
            # OpenRouter does not support vLLM's chat_template_kwargs.  Its
            # provider-normalized reasoning switch is also valid alongside
            # provider routing constraints such as provider.only.
            reasoning = dict(extra_body.get("reasoning") or {})
            reasoning["enabled"] = enable_thinking
            extra_body["reasoning"] = reasoning
        else:
            # Merge: other chat-template fields the caller supplied must reach the server.
            template_kwargs = extra_body.get("chat_template_kwargs") or {}
            if not isinstance(template_kwargs, Mapping):
                raise ValueError("chat_template_kwargs must be a mapping")
            extra_body["chat_template_kwargs"] = {**template_kwargs, "enable_thinking": enable_thinking}
    if extra_body:
        options["extra_body"] = extra_body
    return options


# Real-world benchmark photos (e.g. MMSI) can encode to >8k vision tokens and blow the serving
# context; spatial layout does not need that resolution. Images above this pixel budget are
# downscaled (aspect kept) before base64 encoding; smaller images pass through untouched.
_IMAGE_MAX_PIXELS = int(os.environ.get("SPATIAL_HARNESS_IMAGE_MAX_PIXELS", 640 * 640))


def _encode_image_to_base64(image_path: str) -> str:
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    try:
        from io import BytesIO

        from PIL import Image

        with Image.open(image_path) as img:
            w, h = img.size
            if w * h > _IMAGE_MAX_PIXELS > 0:
                scale = (_IMAGE_MAX_PIXELS / (w * h)) ** 0.5
                img = img.convert("RGB").resize((max(1, int(w * scale)), max(1, int(h * scale))))
                buf = BytesIO()
                img.save(buf, format="JPEG", quality=88)
                return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
    except (ImportError, OSError):
        pass
    with open(image_path, "rb") as f:
        return f"data:{_media_type(image_path)};base64," + base64.b64encode(f.read()).decode("utf-8")


def _media_type(image_path: str) -> str:
    ext = os.path.splitext(image_path)[1].lower()
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }.get(ext, "image/jpeg")


def build_multimodal_content(text: str, images: Optional[list]) -> list:
    n_placeholders = text.count("<image>")
    images_count = len(images) if images else 0
    if n_placeholders != images_count:
        raise ValueError(
            f"<image> placeholder count ({n_placeholders}) != images count ({images_count}). First chars: {text[:200]!r}"
        )
    parts = re.split(r"(<image>)", text)
    content_list = []
    img_idx = 0
    for part in parts:
        if part == "<image>":
            image_path = images[img_idx]
            content_list.append({"type": "image_url", "image_url": {"url": _encode_image_to_base64(image_path)}})
            img_idx += 1
        elif part and part.strip():
            content_list.append({"type": "text", "text": part})
    if not content_list:
        raise ValueError("Multimodal prompt produced no non-empty content blocks")
    return content_list


def build_multimodal_content_trace(
    text: str, images: Optional[list], engine_image_indices: Optional[set[int]] = None
) -> list:
    n_placeholders = text.count("<image>")
    images_count = len(images) if images else 0
    if n_placeholders != images_count:
        raise ValueError(
            f"<image> placeholder count ({n_placeholders}) != images count ({images_count}). First chars: {text[:200]!r}"
        )
    engine_image_indices = set(engine_image_indices or set())
    parts = re.split(r"(<image>)", text)
    content_list = []
    img_idx = 0
    for part in parts:
        if part == "<image>":
            image_path = images[img_idx]
            content_list.append(
                {
                    "type": "image_path",
                    "image_index": img_idx,
                    "image_path": image_path,
                    "media_type": _media_type(image_path),
                    "source": "engine" if img_idx in engine_image_indices else "dataset",
                }
            )
            img_idx += 1
        elif part and part.strip():
            content_list.append({"type": "text", "text": part})
    if not content_list:
        raise ValueError("Multimodal prompt produced no non-empty content blocks")
    return content_list


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    response_id: str | None = None
    request_id: str | None = None
    latency_seconds: float = 0.0
    attempts: int = 1
    request_trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RequestController:
    """Single-flight request gate: one request at a time, no retries (a failure raises)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def call(self, fn: Callable[[], Any]) -> tuple[Any, int, float]:
        """Return (response, attempts, latency); latency includes the wait for the gate."""
        started = time.monotonic()
        with self._lock:
            response = fn()
        return response, 1, time.monotonic() - started


class MultimodalAgent:
    def __init__(
        self,
        base_url: str,
        model_name: str,
        request_controller: RequestController,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        enable_thinking: Optional[bool] = None,
        timeout: float = 600.0,
        provider_extra_body: Mapping[str, Any] | None = None,
    ):
        self.base_url = base_url
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.provider_extra_body = dict(provider_extra_body or {})
        # No SDK retries: a failed request raises and the case fails as a technical failure.
        self.client = OpenAI(
            api_key=api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "EMPTY"),
            base_url=base_url,
            max_retries=0,
            timeout=timeout,
        )
        self.request_controller = request_controller
        self.last_request_trace = None
        self.last_generation_result: GenerationResult | None = None

    def _create(self, kwargs: dict[str, Any]) -> tuple[Any, int, float]:
        return self.request_controller.call(lambda: self.client.chat.completions.create(**kwargs))

    def generate_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        trace_messages: list[dict[str, Any]] | None = None,
    ) -> GenerationResult:
        request_max_tokens = int(self.max_tokens)
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "n": 1,
        }
        kwargs.update(
            completion_request_options(
                self.model_name,
                request_max_tokens,
                enable_thinking=self.enable_thinking,
                base_url=self.base_url,
                provider_extra_body=self.provider_extra_body,
            )
        )
        request_trace = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": request_max_tokens,
            "enable_thinking": self.enable_thinking,
            "provider_profile": "openai_compatible",
            "messages": trace_messages if trace_messages is not None else messages,
            "contains_base64": False,
        }
        self.last_request_trace = request_trace
        response, attempts, latency = self._create(kwargs)
        choice = response.choices[0]
        msg = choice.message
        reasoning_text = ""
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        if isinstance(reasoning, str) and reasoning.strip():
            reasoning_text = "<think>\n" + reasoning.strip() + "\n</think>\n"
        raw = msg.content
        if not isinstance(raw, str) or not raw.strip():
            raise RuntimeError(f"Empty assistant content returned by model {self.model_name}")
        usage = getattr(response, "usage", None)
        result = GenerationResult(
            text=reasoning_text + raw.strip(),
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
            finish_reason=getattr(choice, "finish_reason", None),
            response_id=getattr(response, "id", None),
            request_id=getattr(response, "_request_id", None),
            latency_seconds=round(latency, 6),
            attempts=attempts,
            request_trace=request_trace,
        )
        self.last_generation_result = result
        return result

    def generate(
        self, obs: str, images: Optional[list[str]] = None, engine_image_indices: Optional[set[int]] = None
    ) -> GenerationResult:
        if not isinstance(obs, str) or not obs.strip():
            raise ValueError("Prompt text must be a non-empty string")
        if images:
            obs = ensure_image_placeholders(obs, len(images))
        messages = []
        trace_messages = []
        if images and "<image>" in obs:
            messages.append({"role": "user", "content": build_multimodal_content(obs, images)})
            trace_messages.append(
                {"role": "user", "content": build_multimodal_content_trace(obs, images, engine_image_indices)}
            )
        else:
            messages.append({"role": "user", "content": obs})
            trace_messages.append({"role": "user", "content": obs})
        result = self.generate_messages(messages, trace_messages=trace_messages)
        delivered_images = [
            part
            for message in trace_messages
            if isinstance(message.get("content"), list)
            for part in message["content"]
            if part.get("type") == "image_path"
        ]
        result.request_trace["image_count"] = len(delivered_images)
        result.request_trace["engine_image_indices"] = [
            index for index, part in enumerate(delivered_images) if part.get("source") == "engine"
        ]
        return result

    def get_action_from_gpt(
        self, obs: str, images: Optional[list[str]] = None, engine_image_indices: Optional[set[int]] = None
    ) -> str:
        return self.generate(obs, images=images, engine_image_indices=engine_image_indices).text
