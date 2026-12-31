from __future__ import annotations

import copy
import logging
from collections.abc import Sequence

from skill_synthesizer.ai_models.errors import InferenceError
from skill_synthesizer.ai_models.model_call_types import Frame
from skill_synthesizer.ai_models.model_provider import ModelProvider
from skill_synthesizer.synthesis_format.perception import ObjectTrack

from .keyframer import sample_frames
from .object_tracker import normalize_concept

logger = logging.getLogger(__name__)

DETECTION_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "detections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "concept": {"type": "string"},
                    "detected": {"type": "boolean"},
                    "confidence": {"type": "number"},
                },
                "required": ["concept", "detected", "confidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["detections"],
    "additionalProperties": False,
}

_DEFAULT_MAX_FRAMES = 6
# Per-request total. The provider also enforces a per-image limit.
_MAX_TOTAL_IMAGE_BYTES = 24 * 1024 * 1024  # 24 MiB


class VlmObjectDetector:
    """Detect supplied object concepts with structured output from a vision model."""

    def __init__(
        self,
        provider: ModelProvider,
        *,
        model: str | None = None,
        max_frames: int = _DEFAULT_MAX_FRAMES,
    ) -> None:
        # Use a dedicated provider for a model override so requests can run concurrently.
        self._provider = _dedicated_provider(provider, model)
        self._max_frames = max(1, int(max_frames)) if max_frames else _DEFAULT_MAX_FRAMES

    def detect(self, frames: Sequence[Frame], concepts: Sequence[str]) -> list[ObjectTrack]:
        """Return tracks for concepts marked detected by the model."""
        ordered: list[str] = []
        seen_norm: set[str] = set()
        for raw in concepts:
            label = str(raw).strip()
            if not label:
                continue
            norm = normalize_concept(label)
            if not norm or norm in seen_norm:
                continue
            seen_norm.add(norm)
            ordered.append(label)

        if not ordered:
            return []

        vocab_sorted = sorted(ordered)
        vocab_set = set(vocab_sorted)
        # Map normalized labels back to the first matching supplied spelling.
        norm_to_label = {normalize_concept(c): c for c in ordered}

        sampled = sample_frames(frames, self._max_frames)
        _guard_total_image_payload(sampled)

        prompt = _detection_prompt(vocab_sorted)
        inputs: dict[str, object] = {
            "prompt": prompt,
            "concepts": vocab_sorted,
            # The provider inlines local images. Here we only measure the total size.
            "frames": sampled,
        }

        try:
            out = self._provider.generate_structured(DETECTION_SCHEMA, inputs)
        except Exception as exc:
            raise InferenceError(f"Vision model object detection failed: {exc}") from exc

        if not isinstance(out, dict):
            raise InferenceError(
                f"Vision model object detection expected a JSON object, got {type(out).__name__}"
            )

        by_label = _index_detections(out.get("detections"), vocab_set, norm_to_label)

        tracks: list[ObjectTrack] = []
        n = 0
        for label in ordered:
            hit = by_label.get(label)
            if hit is None:
                continue
            detected, conf = hit
            if not detected:
                continue
            n += 1
            tracks.append(
                ObjectTrack(
                    track_id=f"obj-{n}",
                    label=label,
                    category=None,
                    normalized_name=normalize_concept(label),
                    detected=True,
                    confidence=_clamp_confidence(conf),
                )
            )
        return tracks


def _dedicated_provider(provider: ModelProvider, model: str | None) -> ModelProvider:
    """Build a provider for the requested model without changing the shared provider."""
    if model is None:
        return provider
    bound = getattr(provider, "model", None)
    if bound == model:
        return provider
    dedicated = copy.copy(provider)
    dedicated.model = model
    return dedicated


def _guard_total_image_payload(frames: Sequence[Frame]) -> None:
    """Enforce the total image size limit before submitting the request."""
    from skill_synthesizer.ai_models.local import image_uri_raw_nbytes

    total = 0
    for count, f in enumerate(frames, 1):
        uri = getattr(f, "uri", None)
        if uri is None or not str(uri).strip():
            raise InferenceError(
                f"Frame URI missing from object detection request: frame_idx={getattr(f, 'frame_idx', '?')}"
            )
        try:
            nbytes = image_uri_raw_nbytes(str(uri))
        except InferenceError as exc:
            raise InferenceError(f"VLM object detect {exc}") from exc
        total += nbytes
        if total > _MAX_TOTAL_IMAGE_BYTES:
            raise InferenceError(
                f"Object detection images exceed the {_MAX_TOTAL_IMAGE_BYTES}-byte limit: "
                f"n_frames={count} total_size={total}"
            )


def _detection_prompt(vocab_sorted: list[str]) -> str:
    concepts_line = ", ".join(vocab_sorted)
    return (
        "You are an object presence detector for human demonstration frames.\n"
        "For EACH concept in the controlled vocabulary below, decide whether it is "
        "visually present in the provided image(s).\n"
        f"Controlled vocabulary (use these exact concept strings): {concepts_line}\n"
        "Return detections only for these concepts. Do not invent new concept names.\n"
        "confidence is a number in [0, 1]."
    )


def _index_detections(
    detections: object,
    vocab_set: set[str],
    norm_to_label: dict[str, str],
) -> dict[str, tuple[bool, float | None]]:
    """Index detections by supplied concept and ignore unknown labels."""
    out: dict[str, tuple[bool, float | None]] = {}
    if not isinstance(detections, list):
        return out
    for item in detections:
        if not isinstance(item, dict):
            continue
        raw_concept = item.get("concept")
        if raw_concept is None:
            continue
        concept = str(raw_concept).strip()
        if not concept:
            continue
        label = _resolve_to_vocab(concept, vocab_set, norm_to_label)
        if label is None:
            logger.warning(
                "Ignored object detection label outside the supplied concepts: %r", concept
            )
            continue
        if label in out:
            # Keep the first detection for a concept.
            continue
        detected = bool(item.get("detected", False))
        conf_raw = item.get("confidence")
        conf: float | None
        if conf_raw is None:
            conf = None
        else:
            try:
                conf = float(conf_raw)
            except (TypeError, ValueError):
                conf = None
        out[label] = (detected, conf)
    return out


def _resolve_to_vocab(
    concept: str, vocab_set: set[str], norm_to_label: dict[str, str]
) -> str | None:
    if concept in vocab_set:
        return concept
    # Resolve normalized response labels to the supplied spelling.
    norm = normalize_concept(concept)
    if norm and norm in norm_to_label:
        mapped = norm_to_label[norm]
        if mapped in vocab_set:
            return mapped
    return None


def _clamp_confidence(conf: float | None) -> float | None:
    if conf is None:
        return None
    return max(0.0, min(1.0, float(conf)))
