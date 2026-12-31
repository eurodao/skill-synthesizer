"""Use hand motion to resolve disagreements about whether a segment is an action."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from skill_format import ActionWord

from skill_synthesizer.synthesis_format.perception import NarrationSegment
from skill_synthesizer.synthesis_format.perception_evidence import PerceptionEvidence
from skill_synthesizer.synthesis_format.step_parts import TimeRange

_MOTION_SOURCES = frozenset({"hand_activity"})

# Allow rounding error at the end of the timeline.
_TIMELINE_EDGE_TOL = 1e-9


def has_motion_boundary(evidence: PerceptionEvidence, start: float, end: float) -> bool:
    """Check for a hand boundary in the half-open interval [start, end)."""
    return any(
        be.source in _MOTION_SOURCES and start <= be.t_rel < end
        for be in evidence.boundary_evidence
    )


def listed_action(
    value: str, cid: str, actions: Mapping[str, ActionWord], warnings: list[str]
) -> str:
    """Accept an action ID from the catalog, or leave it empty and report a warning."""
    if not value or value in actions:
        return value
    warnings.append(f"{cid}: leaving action empty because {value!r} is absent from the catalog")
    return ""


def narration_record(
    cid: str | None,
    kind: Literal["action", "narration", "unproposed"],
    start: float,
    end: float,
    what: str,
    *,
    action: str,
    obj: str,
) -> NarrationSegment:
    """Build a record of a narration segment for review."""
    return NarrationSegment(
        candidate_id=cid,
        kind=kind,
        time_range=TimeRange(start=start, end=end),
        what=what,
        action=action,
        object=obj,
    )


def split_candidate(
    evidence: PerceptionEvidence,
    *,
    cid: str,
    kind: Literal["action", "narration", "unproposed"],
    start: float,
    end: float,
    action: str,
    obj: str,
) -> tuple[bool, str | None]:
    """Decide whether the candidate is an action and return any warning."""
    controlled = bool(action) and bool(obj)
    span = f"[{start:.2f},{end:.2f}]"
    if kind == "action":
        if controlled:
            return True, None
        return True, (
            f"{cid}: preserving the action segment for review because its action or object is missing "
            f"(action={action!r} object={obj!r}){span}"
        )
    if not controlled:
        return False, None
    if has_motion_boundary(evidence, start, end):
        return True, (
            f"{cid}: the reasoner identified {action}/{obj} in narration. "
            f"Treating {span} as a step because it contains a motion boundary"
        )
    return False, (
        f"{cid}: the reasoner identified {action}/{obj} in narration. "
        f"Keeping {span} as narration because it contains no motion boundary"
    )


def _nearest_frame(evidence: PerceptionEvidence, t: float) -> tuple[int, float, str | None] | None:
    """Return the source frame closest to the requested time."""
    cands: list[tuple[float, int, str | None]] = [
        (kf.t_rel, kf.frame_idx, kf.uri) for kf in evidence.keyframes
    ]
    if not cands:
        cands = [(pf.t_rel, pf.frame_idx, None) for pf in evidence.pose_keypoints]
    if not cands:
        return None
    best = min(cands, key=lambda c: (abs(c[0] - t), c[0], c[1]))
    return best[1], best[0], best[2]
