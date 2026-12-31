from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from skill_synthesizer.ai_models.model_call_types import Frame

from .keypoint import Keypoint
from .service_http import DemoUnderstandingHttpClient, parse_keypoints

# Stable subset of MediaPipe pose keypoints.
POSE_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)


@dataclass(frozen=True)
class PoseFrame:
    """Body pose keypoints and timing for one input frame."""

    frame_idx: int
    t_rel: float
    keypoints: tuple[Keypoint, ...] = ()


@runtime_checkable
class PoseTracker(Protocol):
    """Interface for body pose tracking."""

    def track(self, frames: Sequence[Frame]) -> list[PoseFrame]:
        """Estimate the body pose keypoints for the supplied frames."""
        ...


class FakePoseTracker:
    """Generate repeatable joint positions for each frame."""

    def track(self, frames: Sequence[Frame]) -> list[PoseFrame]:
        out: list[PoseFrame] = []
        for f in frames:
            t_rel = float(f.t_rel)
            kps = tuple(
                _fake_keypoint(name, i, t_rel) for i, name in enumerate(POSE_KEYPOINT_NAMES)
            )
            out.append(PoseFrame(frame_idx=int(f.frame_idx), t_rel=t_rel, keypoints=kps))
        return out


class PoseServiceTracker(DemoUnderstandingHttpClient):
    """Send frames and an optional model name to /track and read the returned pose keypoints for each
    frame.
    """

    _service_name = "pose"
    _path = "/track"

    def track(self, frames: Sequence[Frame]) -> list[PoseFrame]:
        payload: dict[str, object] = {
            "frames": [
                {"uri": f.uri, "frame_idx": int(f.frame_idx), "t_rel": float(f.t_rel)}
                for f in frames
            ],
        }
        if self._model is not None:
            payload["model"] = self._model
        data = self._post_json(json_body=payload)
        out_frames = data.get("frames")
        if not isinstance(out_frames, list):
            return []
        out: list[PoseFrame] = []
        for pf in out_frames:
            if not isinstance(pf, dict):
                continue
            out.append(
                PoseFrame(
                    frame_idx=int(pf.get("frame_idx", 0)),
                    t_rel=float(pf.get("t_rel", 0.0)),
                    keypoints=tuple(parse_keypoints(pf.get("keypoints"))),
                )
            )
        return out


def _fake_keypoint(name: str, index: int, t_rel: float) -> Keypoint:
    """Compute a repeatable joint position from its index and timestamp."""
    phase = index * 0.7
    x = 0.5 + 0.3 * math.sin(t_rel + phase)
    y = 0.5 + 0.3 * math.cos(t_rel + phase)
    return Keypoint(name=name, x=round(x, 6), y=round(y, 6))
