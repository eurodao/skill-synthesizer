from __future__ import annotations

from collections.abc import Sequence

from skill_synthesizer.ai_models.model_call_types import Frame
from skill_synthesizer.synthesis_format.perception import Keyframe


def sample_frames(frames: Sequence[Frame], max_frames: int | None) -> list[Frame]:
    """Sample up to max_frames evenly across the sequence."""
    items = list(frames)
    if max_frames and len(items) > max_frames > 0:
        step = len(items) / max_frames
        idxs = sorted({min(len(items) - 1, int(i * step)) for i in range(max_frames)})
        return [items[i] for i in idxs]
    return items


def nearest_frame(video: Sequence[Frame], t: float) -> Frame | None:
    """Return the nearest frame by time, resolving ties by the smaller frame index."""
    if not video:
        return None
    return min(video, key=lambda f: (abs(f.t_rel - t), f.frame_idx))


def pick_keyframe(
    video: Sequence[Frame], t_start: float, t_end: float, *, step_id: str
) -> Keyframe:
    """Pick a representative keyframe for the step's time interval."""
    mid = (t_start + t_end) / 2.0
    in_range = [f for f in video if t_start <= f.t_rel <= t_end]
    pool = in_range if in_range else list(video)
    frame = nearest_frame(pool, mid)
    kf_id = f"kf-{step_id}"
    if frame is None:
        # When there is no frame, keep a keyframe reference with an empty URI.
        return Keyframe(id=kf_id, frame_idx=0, t_rel=mid, uri=None, step_id=step_id)
    return Keyframe(
        id=kf_id,
        frame_idx=frame.frame_idx,
        t_rel=frame.t_rel,
        uri=frame.uri,
        step_id=step_id,
    )
