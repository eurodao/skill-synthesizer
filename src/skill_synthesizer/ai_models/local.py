"""OpenAI-compatible chat completions with inline media."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import TypedDict
from urllib.parse import unquote, urlparse

from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice

from .client import ModelConnection, safe_request_error
from .errors import (
    BackendNotAvailable,
    InferenceError,
    OutputTruncatedError,
    StructuredOutputError,
)
from .model_call_types import Frame, InferResult, VideoClip
from .model_provider import ModelProvider
from .schema_dialect import restore_optional_fields, strict_schema

# Per-image byte limit after decoding.
MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MiB
# Limit the raw model output shown in structured-output errors.
RAW_REPLY_PREVIEW_CHARS = 500


class ChatMessage(TypedDict):
    role: str
    content: list[dict[str, object]]


class LocalProvider(ModelProvider):
    """Provider for an OpenAI-compatible endpoint."""

    supports_video: bool = False
    supports_image_frames: bool = True

    def __init__(
        self,
        *,
        model: str,
        connection: ModelConnection,
        backend: str = "openai",
        structured_outputs: bool | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        max_tokens_param: str | None = None,
        schema_dialect: str | None = None,
        supports_video: bool | None = None,
    ) -> None:
        self.model = model
        self.output_mode = "schema"
        self.backend = backend
        self.structured_outputs = structured_outputs
        self.schema_dialect = schema_dialect
        self.reasoning_effort = reasoning_effort
        self.connection = connection
        self.max_tokens = max_tokens
        self.max_tokens_param = max_tokens_param or "max_tokens"
        if supports_video is not None:
            self.supports_video = supports_video

    def _complete(self, kwargs: dict[str, object]) -> ChatCompletion:
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.max_tokens is not None:
            kwargs[self.max_tokens_param] = self.max_tokens
        try:
            with self.connection.openai_client() as client:
                return self.connection.complete(client, kwargs)
        except BackendNotAvailable:
            raise
        except Exception as exc:
            raise safe_request_error(exc) from None

    def _reject_truncation(self, finish_reason: str | None) -> None:
        if finish_reason == "length":
            raise OutputTruncatedError(self.max_tokens, self.max_tokens_param)

    def infer(
        self,
        prompt: str,
        *,
        frames: list[Frame] | None = None,
        video: VideoClip | None = None,
    ) -> InferResult:
        messages = _build_chat_messages(prompt, frames, video=video)
        kwargs: dict[str, object] = {"model": self.model, "messages": messages}
        resp = self._complete(kwargs)
        _, finish_reason, _ = _structured_choice_fields(resp)
        self._reject_truncation(finish_reason)
        if not resp.choices:
            raise InferenceError("The model returned no usable choice")
        choice = resp.choices[0]
        text = (choice.message.content or "") if choice.message else ""
        confidence = _maybe_confidence(choice)
        return InferResult(
            text=text,
            model=self.model,
            backend=self.backend,
            confidence=confidence,
            raw={"finish_reason": getattr(choice, "finish_reason", None)},
        )

    def generate_structured(
        self, schema: dict[str, object], inputs: dict[str, object]
    ) -> dict[str, object]:
        # Send frames as image_url parts so base64 data stays out of the text prompt.
        frames: list[Frame] | None = None
        text_inputs: dict[str, object] = inputs if isinstance(inputs, dict) else {}
        if isinstance(inputs, dict) and "frames" in inputs:
            raw = inputs.get("frames")
            frames = list(raw) if isinstance(raw, (list, tuple)) else None
            text_inputs = {k: v for k, v in inputs.items() if k != "frames"}
        prompt = _structured_prompt(schema, text_inputs)
        if frames:
            user_content = _build_chat_messages(prompt, frames)[0]["content"]
            user_message: dict[str, object] = {"role": "user", "content": user_content}
        else:
            user_message = {"role": "user", "content": prompt}
        kwargs: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _STRUCTURED_SYSTEM},
                user_message,
            ],
        }
        use_schema = self.structured_outputs and self.output_mode == "schema"
        use_strict_dialect = bool(use_schema and self.schema_dialect == "strict")
        if use_schema:
            wire_schema = strict_schema(schema) if use_strict_dialect else schema
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "skill_output", "schema": wire_schema, "strict": True},
            }
        else:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self._complete(kwargs)
        content, finish_reason, extras = _structured_choice_fields(resp)
        self._reject_truncation(finish_reason)
        return _parse_and_validate(
            content,
            schema,
            model=self.model,
            finish_reason=finish_reason,
            extras=extras,
            restore_optionals=use_strict_dialect,
        )


_STRUCTURED_SYSTEM = (
    "You output only a single JSON object that conforms to the provided JSON Schema. "
    "No prose, no markdown fences."
)


def _build_chat_messages(
    prompt: str,
    frames: list[Frame] | None,
    *,
    video: VideoClip | None = None,
) -> list[ChatMessage]:
    content: list[dict[str, object]] = [{"type": "text", "text": prompt}]
    for f in frames or []:
        url = normalize_image_uri(f.uri)
        content.append({"type": "image_url", "image_url": {"url": url}})
    # A simulated clip has an identifier but no media to send.
    if video is not None and not video.uri.startswith("clip://"):
        content.append({"type": "video_url", "video_url": {"url": _normalize_video_uri(video.uri)}})
    return [{"role": "user", "content": content}]


def _normalize_video_uri(uri: str) -> str:
    if uri.startswith(("data:", "http://", "https://")):
        return uri
    path = _local_path_from_uri(uri)
    if path is None:
        raise InferenceError(f"Cannot read video URI: {uri}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise InferenceError(f"Cannot read video URI: {uri} ({exc})") from exc
    return f"data:video/mp4;base64,{base64.b64encode(raw).decode('ascii')}"


def normalize_image_uri(uri: str) -> str:
    """Encode a local image as a data URI. Forward HTTP(S) URLs and enforce the image size limit for
    local and inline images.
    """
    if uri is None or not str(uri).strip():
        raise InferenceError(f"Empty frame URI: {uri!r}")
    uri_s = str(uri).strip()

    if uri_s.startswith("data:"):
        nbytes = data_uri_raw_nbytes(uri_s)
        if nbytes > MAX_IMAGE_BYTES:
            src = uri_s if len(uri_s) <= 80 else f"{uri_s[:77]}..."
            raise InferenceError(f"Image exceeds the {MAX_IMAGE_BYTES}-byte limit: file={src} size={nbytes}")
        return uri_s

    if uri_s.startswith("http://") or uri_s.startswith("https://"):
        return uri_s

    path = _local_path_from_uri(uri_s)
    if path is None or not path.is_file():
        raise InferenceError(f"Cannot read frame URI: {uri_s}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise InferenceError(f"Cannot read frame URI: {uri_s} ({exc})") from exc
    nbytes = len(raw)
    if nbytes > MAX_IMAGE_BYTES:
        raise InferenceError(f"Image exceeds the {MAX_IMAGE_BYTES}-byte limit: file={uri_s} size={nbytes}")
    mime = guess_image_mime(path)
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def data_uri_raw_nbytes(uri_s: str) -> int:
    """Measure the decoded data URI size, falling back to the length of the URI."""
    try:
        _, _, payload = uri_s.partition(",")
        if not payload:
            return len(uri_s)
        return len(base64.b64decode(payload, validate=False))
    except Exception:
        return len(uri_s)


def image_uri_raw_nbytes(uri: str) -> int:
    """Measure the raw image bytes to budget a request. Return zero for HTTP(S) URLs, whose sizes are
    unknown.
    """
    if uri is None or not str(uri).strip():
        raise InferenceError(f"Empty frame URI: {uri!r}")
    uri_s = str(uri).strip()
    if uri_s.startswith("data:"):
        return data_uri_raw_nbytes(uri_s)
    if uri_s.startswith("http://") or uri_s.startswith("https://"):
        return 0
    path = _local_path_from_uri(uri_s)
    if path is None or not path.is_file():
        raise InferenceError(f"Cannot read frame URI: {uri_s}")
    try:
        return path.stat().st_size
    except OSError as exc:
        raise InferenceError(f"Cannot read frame URI: {uri_s} ({exc})") from exc


def guess_image_mime(path: Path) -> str:
    """Infer the image MIME type from its extension, defaulting to JPEG."""
    ext = path.suffix.lower()
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    if ext == ".gif":
        return "image/gif"
    return "image/jpeg"


def _local_path_from_uri(uri_s: str) -> Path | None:
    """Convert a path or local file URI to a Path."""
    if uri_s.startswith("file:"):
        parsed = urlparse(uri_s)
        # A file URI may use localhost as its authority.
        path_str = unquote(parsed.path or "")
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            return None
        if not path_str:
            return None
        return Path(path_str)
    return Path(uri_s)


def _structured_prompt(schema: dict[str, object], inputs: dict[str, object]) -> str:
    return (
        "Produce one JSON object valid against this JSON Schema.\n"
        f"SCHEMA:\n{json.dumps(schema, ensure_ascii=False)}\n"
        f"INPUTS:\n{json.dumps(inputs, ensure_ascii=False, default=str)}"
    )


def _maybe_confidence(choice: Choice) -> float | None:
    logprobs = getattr(choice, "logprobs", None)
    if logprobs is None:
        return None
    try:
        import math

        toks = logprobs.content or []
        if not toks:
            return None
        avg = sum(t.logprob for t in toks) / len(toks)
        return float(math.exp(avg))
    except Exception:
        return None


def _truncate_error_detail(text: str) -> str:
    """Keep the first 500 characters of an error and report how many were omitted."""
    if len(text) <= RAW_REPLY_PREVIEW_CHARS:
        return text
    omitted = len(text) - RAW_REPLY_PREVIEW_CHARS
    return f"{text[:RAW_REPLY_PREVIEW_CHARS]}…(truncated {omitted} chars)"


def _message_side_channel(message: ChatCompletionMessage | None) -> str | None:
    """Read extra response fields used for reasoning and refusals."""
    if message is None:
        return None
    chunks: list[str] = []
    for attr in ("refusal", "thinking", "reasoning", "reasoning_content"):
        val = getattr(message, attr, None)
        if val:
            chunks.append(f"{attr}={str(val)!r}")
    extra = getattr(message, "model_extra", None) or {}
    if isinstance(extra, dict):
        for key in ("refusal", "thinking", "reasoning", "reasoning_content"):
            if extra.get(key) and f"{key}=" not in "".join(chunks):
                chunks.append(f"{key}={str(extra[key])!r}")
    return _truncate_error_detail(" ".join(chunks)) if chunks else None


def _structured_choice_fields(resp: ChatCompletion) -> tuple[str | None, str | None, str | None]:
    """Extract the text, stop reason, and extra fields from a chat completion."""
    choices = getattr(resp, "choices", None) or []
    choice = choices[0] if choices else None
    if choice is None:
        return None, None, None
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None) if message is not None else None
    if content is not None and not isinstance(content, str):
        content = str(content)
    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason is not None:
        finish_reason = str(finish_reason)
    return content, finish_reason, _message_side_channel(message)


def _structured_output_error(
    msg: str,
    content: str | None,
    *,
    model: str | None,
    finish_reason: str | None,
    extras: str | None = None,
) -> StructuredOutputError:
    raw = "" if content is None else str(content)
    preview = _truncate_error_detail(raw)
    extra_bit = f" extras={extras}" if extras else ""
    return StructuredOutputError(
        f"{msg} model={model!r} finish_reason={finish_reason!r} "
        f"reply_len={len(raw)} raw_preview={preview!r}{extra_bit}"
    )


def _parse_and_validate(
    content: str | None,
    schema: dict[str, object],
    *,
    model: str | None = None,
    finish_reason: str | None = None,
    extras: str | None = None,
    restore_optionals: bool = False,
) -> dict[str, object]:
    if not content:
        raise _structured_output_error(
            "Empty structured output",
            content,
            model=model,
            finish_reason=finish_reason,
            extras=extras,
        )
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        obj: object = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _structured_output_error(
            f"Structured output is not valid JSON: {exc}",
            content,
            model=model,
            finish_reason=finish_reason,
            extras=extras,
        ) from exc
    if not isinstance(obj, dict):
        raise _structured_output_error(
            "Structured output must be a JSON object",
            content,
            model=model,
            finish_reason=finish_reason,
            extras=extras,
        )
    if restore_optionals:
        obj = restore_optional_fields(obj, schema)
    try:
        _validate(obj, schema)
    except StructuredOutputError as exc:
        raise _structured_output_error(
            str(exc),
            content,
            model=model,
            finish_reason=finish_reason,
            extras=extras,
        ) from exc
    return obj


def _validate(obj: dict[str, object], schema: dict[str, object]) -> None:
    try:
        from jsonschema import Draft202012Validator  # lazy
    except ImportError:  # pragma: no cover - jsonschema is a required dependency
        return
    errors = sorted(
        Draft202012Validator(schema).iter_errors(obj), key=lambda e: list(e.absolute_path)
    )
    if errors:
        first = errors[0]
        raise StructuredOutputError(
            _truncate_error_detail(
                f"Structured output does not match the schema at /{'/'.join(map(str, first.absolute_path))}: "
                f"{first.message}"
            )
        )
