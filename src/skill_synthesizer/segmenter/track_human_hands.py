from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from skill_synthesizer.ai_models.model_call_types import Frame

from .keypoint import Keypoint
from .service_http import DemoUnderstandingHttpClient, parse_keypoints

# Stable subset of MediaPipe hand keypoints.
HAND_KEYPOINT_NAMES: tuple[str, ...] = (
    "wrist",
    "thumb_tip",
    "index_tip",
    "middle_tip",
    "ring_tip",
    "pinky_tip",
)
HAND_SIDES: tuple[Literal["left", "right"], ...] = ("left", "right")


@dataclass(frozen=True)
class HandKeypoints:
    """One hand's side and keypoints."""

    side: Literal["left", "right"]
    keypoints: list[Keypoint]


@dataclass(frozen=True)
class HandFrame:
    """Timestamped tracking for up to two hands in one frame."""

    frame_idx: int
    t_rel: float
    hands: list[HandKeypoints]


@runtime_checkable
class HandTracker(Protocol):
    """Interface for hand keypoint tracking."""

    def track(self, frames: Sequence[Frame]) -> list[HandFrame]:
        """Estimate hand keypoints for the supplied frames."""
        ...


class FakeHandTracker:
    """Generate repeatable left and right hand keypoints for each frame."""

    def track(self, frames: Sequence[Frame]) -> list[HandFrame]:
        out: list[HandFrame] = []
        for f in frames:
            t_rel = float(f.t_rel)
            hands = [
                HandKeypoints(
                    side=side,
                    keypoints=[
                        _fake_hand_keypoint(side, name, i, t_rel)
                        for i, name in enumerate(HAND_KEYPOINT_NAMES)
                    ],
                )
                for side in HAND_SIDES
            ]
            out.append(HandFrame(frame_idx=int(f.frame_idx), t_rel=t_rel, hands=hands))
        return out


class HandServiceTracker(DemoUnderstandingHttpClient):
    """Send frames and an optional model name to /track and read keypoints for each detected hand."""

    _service_name = "hand"
    _path = "/track"

    def track(self, frames: Sequence[Frame]) -> list[HandFrame]:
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
        out: list[HandFrame] = []
        for hf in out_frames:
            if not isinstance(hf, dict):
                continue
            hands: list[HandKeypoints] = []
            for h in hf.get("hands") or []:
                if not isinstance(h, dict):
                    continue
                side = h.get("side")
                if side not in HAND_SIDES:
                    continue
                hands.append(
                    HandKeypoints(side=side, keypoints=parse_keypoints(h.get("keypoints")))
                )
            out.append(
                HandFrame(
                    frame_idx=int(hf.get("frame_idx", 0)),
                    t_rel=float(hf.get("t_rel", 0.0)),
                    hands=hands,
                )
            )
        return out


def _fake_hand_keypoint(
    side: Literal["left", "right"], name: str, index: int, t_rel: float
) -> Keypoint:
    """Generate repeatable hand positions on the left and right sides of the image."""
    base_x = 0.25 if side == "left" else 0.75
    phase = index * 0.5
    x = base_x + 0.1 * math.sin(t_rel + phase)
    y = 0.5 + 0.1 * math.cos(t_rel + phase)
    return Keypoint(name=name, x=round(x, 6), y=round(y, 6))
