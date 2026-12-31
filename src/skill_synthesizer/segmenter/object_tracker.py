from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from skill_synthesizer.ai_models.model_call_types import Frame
from skill_synthesizer.synthesis_format.perception import ObjectTrack

from .service_http import DemoUnderstandingHttpClient


def normalize_concept(s: str) -> str:
    """Normalize object concepts to lowercase letters, digits, underscores, and hyphens."""
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_-]", "", s)
    return s.strip("_-")


@runtime_checkable
class ObjectDetector(Protocol):
    """Interface for open-vocabulary object detection."""

    def detect(self, frames: Sequence[Frame], concepts: Sequence[str]) -> list[ObjectTrack]:
        """Detect objects from the supplied concepts and frames."""
        ...


class FakeObjectDetector:
    """Create a repeatable simulated track for each supplied concept."""

    def detect(self, frames: Sequence[Frame], concepts: Sequence[str]) -> list[ObjectTrack]:
        tracks: list[ObjectTrack] = []
        seen: set[str] = set()
        n = 0
        for raw in concepts:
            norm = normalize_concept(raw)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            n += 1
            tracks.append(
                ObjectTrack(
                    track_id=f"obj-{n}",
                    label=str(raw),
                    category=None,
                    normalized_name=norm,
                    detected=True,
                )
            )
        return tracks


class Sam3Detector(DemoUnderstandingHttpClient):
    """Send the model, frames, and concepts to the SAM 3 /detect endpoint and read the returned tracks."""

    default_model = "sam3"
    _service_name = "sam3"
    _path = "/detect"

    def detect(self, frames: Sequence[Frame], concepts: Sequence[str]) -> list[ObjectTrack]:
        payload: dict[str, object] = {
            "model": self._model,
            "frames": [
                {"uri": f.uri, "frame_idx": int(f.frame_idx), "t_rel": float(f.t_rel)}
                for f in frames
            ],
            "concepts": [str(c) for c in concepts],
        }
        data = self._post_json(json_body=payload)
        tracks = data.get("tracks")
        if not isinstance(tracks, list):
            return []
        out: list[ObjectTrack] = []
        for t in tracks:
            if not isinstance(t, dict):
                continue
            label = str(t.get("label", ""))
            normalized = t.get("normalized_name") or normalize_concept(label)
            out.append(
                ObjectTrack(
                    track_id=str(t.get("track_id", "")),
                    label=label,
                    category=t.get("category"),
                    normalized_name=normalized or None,
                    detected=bool(t.get("detected", True)),
                    confidence=(
                        float(t["confidence"]) if t.get("confidence") is not None else None
                    ),
                )
            )
        return out
