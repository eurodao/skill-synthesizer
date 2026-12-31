from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from skill_synthesizer.ai_models.model_call_types import Frame
from skill_synthesizer.ai_models.model_provider import ModelProvider
from skill_synthesizer.segmenter.vlm_segmenter import _fallback_segment_count
from skill_synthesizer.synthesis_format.perception import PerceptionSegmentation
from skill_synthesizer.synthesis_format.perception_evidence import BoundaryEvidence, PerceptionEvidence
from skill_synthesizer.synthesis_format.synced_demo import SyncedDemo
from skill_synthesizer.task_domains.task_domain import TaskDomain

from .boundaries import boundaries_to_ranges, even_boundaries
from .clip_cutter import ClipCutter
from .evidence_builder import build_perception_evidence
from .object_tracker import ObjectDetector
from .pose_tracker import PoseFrame, PoseTracker
from .segmenter import assemble_segmentation
from .track_human_hands import HandFrame, HandTracker
from .transcribe_speech import AudioTranscriber, TranscriptSegment
from .vlm_segmenter import SegmentDraft, describe_ranges, extract_concepts
from .voice_segmenter import propose_voice_segments

# Move speech boundaries only to hand motion changes within this many seconds.
# Keep adjustments to about one video frame.
_HAND_SNAP_TOLERANCE_S = 0.15
_TRAJECTORY_ON_SEEDO_WARNING = (
    "seedo: ignored robot trajectory samples while segmenting the video"
)
_ZERO_TRANSCRIPT_FALLBACK_WARNING = "seedo: no speech segments. Using evenly spaced intervals"


@dataclass(frozen=True)
class MotionLeg:
    pose_frames: list[PoseFrame]
    hand_frames: list[HandFrame]


class SeeDoPerceiver:
    """Extract perception evidence and segment a video demonstration in SeeDo mode."""

    def __init__(
        self,
        *,
        vlm: ModelProvider,
        detector: ObjectDetector,
        transcriber: AudioTranscriber,
        pose_tracker: PoseTracker,
        hand_tracker: HandTracker,
        clip_cutter: ClipCutter,
        domain: TaskDomain,
    ) -> None:
        self._domain = domain
        self._vlm = vlm
        self._detector = detector
        self._transcriber = transcriber
        self._pose_tracker = pose_tracker
        self._hand_tracker = hand_tracker
        self._clip_cutter = clip_cutter

    def perceive(
        self,
        *,
        demo: SyncedDemo,
        task_hint: str | None,
    ) -> PerceptionSegmentation:
        warnings: list[str] = []
        if demo.trajectory is not None:
            warnings.append(_TRAJECTORY_ON_SEEDO_WARNING)

        concepts = extract_concepts(self._vlm, demo, task_hint, domain=self._domain)
        frames = demo.video
        det_tracks = self._detector.detect(frames, concepts)
        transcript = self._transcriber.transcribe(demo.audio)
        motion = self._understand_motion(frames)

        drafts, fuse_warnings = self._fuse(
            demo, concepts, transcript, motion.hand_frames, task_hint
        )
        warnings.extend(fuse_warnings)

        return assemble_segmentation(
            demo=demo,
            concepts=concepts,
            drafts=drafts,
            det_tracks=det_tracks,
            warnings=warnings,
        )

    def perceive_evidence(
        self,
        *,
        demo: SyncedDemo,
        task_hint: str | None,
    ) -> PerceptionEvidence:
        concepts = extract_concepts(self._vlm, demo, task_hint, domain=self._domain)
        frames = demo.video
        det_tracks = self._detector.detect(frames, concepts)
        transcript = self._transcriber.transcribe(demo.audio)
        motion = self._understand_motion(frames)
        hand_cps = hand_activity_changepoints(
            motion.hand_frames,
            t_start=float(demo.timeline.t_start),
            t_end=float(demo.timeline.t_end),
        )
        boundary_evidence = [
            BoundaryEvidence(t_rel=t, source="hand_activity") for t in hand_cps
        ]
        return build_perception_evidence(
            demo=demo,
            concepts=concepts,
            det_tracks=det_tracks,
            transcript=transcript,
            boundary_evidence=boundary_evidence,
            task_hint=task_hint,
            language=self._domain.parts.language,
            vlm=self._vlm,
            clip_cutter=self._clip_cutter,
            pose_frames=motion.pose_frames,
        )

    def _understand_motion(self, frames: Sequence[Frame]) -> MotionLeg:
        """Track body pose and hands independently."""
        return MotionLeg(
            pose_frames=self._pose_tracker.track(frames),
            hand_frames=self._hand_tracker.track(frames),
        )

    def _fuse(
        self,
        demo: SyncedDemo,
        concepts: Sequence[str],
        transcript: Sequence[TranscriptSegment],
        hand_frames: Sequence[HandFrame],
        task_hint: str | None,
    ) -> tuple[list[SegmentDraft], list[str]]:
        """Split at speech boundaries, adjust them using hand motion, and use even intervals if speech
        is absent.
        """
        warnings: list[str] = []
        t_start = float(demo.timeline.t_start)
        t_end = float(demo.timeline.t_end)

        if transcript:
            voice_drafts, voice_warnings = propose_voice_segments(
                transcript, t_start=t_start, t_end=t_end
            )
            warnings.extend(voice_warnings)
            voice_bounds = [d.start for d in voice_drafts[1:]]  # Use interior boundaries only.
            hand_cps = hand_activity_changepoints(hand_frames, t_start=t_start, t_end=t_end)
            corrected, snapped = snap_boundaries_to_hand(
                voice_bounds, hand_cps, tolerance=_HAND_SNAP_TOLERANCE_S
            )
            if snapped:
                warnings.append(f"seedo: moved {snapped} speech boundaries to the nearest changes in hand activity")
            ranges = boundaries_to_ranges(t_start, t_end, corrected)
        else:
            warnings.append(_ZERO_TRANSCRIPT_FALLBACK_WARNING)
            n = _fallback_segment_count(concepts, demo)
            ranges = boundaries_to_ranges(t_start, t_end, even_boundaries(t_start, t_end, n))

        drafts = describe_ranges(
            self._vlm, demo, ranges, task_hint, language=self._domain.parts.language, clip_cutter=self._clip_cutter
        )
        return drafts, warnings


def hand_activity_changepoints(
    hand_frames: Sequence[HandFrame], *, t_start: float, t_end: float
) -> list[float]:
    """Find strict local minima in the sum of hand keypoint displacements between consecutive frames."""
    series = _hand_motion_series(hand_frames)
    out: list[float] = []
    seen: set[float] = set()
    for j in range(1, len(series) - 1):
        t, m = series[j]
        if m < series[j - 1][1] and m < series[j + 1][1] and t_start < t < t_end and t not in seen:
            seen.add(t)
            out.append(t)
    out.sort()
    return out


def snap_boundaries_to_hand(
    voice_boundaries: Sequence[float],
    hand_changepoints: Sequence[float],
    *,
    tolerance: float,
) -> tuple[list[float], int]:
    """Move speech boundaries to the closest unused hand motion boundary within tolerance. Preserve the
    number of boundaries and prefer the earlier time on a tie.
    """
    cps = sorted(float(h) for h in hand_changepoints)
    cp_set = set(cps)
    claimed: set[float] = set()
    # Reserve exact matches first so adjacent boundaries cannot claim the same point.
    for v in voice_boundaries:
        vf = float(v)
        if vf in cp_set:
            claimed.add(vf)
    corrected: list[float] = []
    snapped = 0
    for v in voice_boundaries:
        vf = float(v)
        if vf in cp_set:
            corrected.append(vf)
            continue
        best: float | None = None
        best_d: float | None = None
        for h in cps:
            if h in claimed:  # Use each hand motion boundary at most once.
                continue
            d = abs(vf - h)
            if d <= tolerance and (best_d is None or d < best_d):
                best, best_d = h, d
        if best is not None:
            corrected.append(best)
            claimed.add(best)
            snapped += 1
        else:
            corrected.append(vf)
    return corrected, snapped


def _hand_motion_series(hand_frames: Sequence[HandFrame]) -> list[tuple[float, float]]:
    """Sum the corresponding hand keypoint displacements between consecutive frames."""
    series: list[tuple[float, float]] = []
    for i in range(1, len(hand_frames)):
        prev = {h.side: h.keypoints for h in hand_frames[i - 1].hands}
        total = 0.0
        for hand in hand_frames[i].hands:
            prev_kps = prev.get(hand.side)
            if prev_kps is None:
                continue
            for a, b in zip(prev_kps, hand.keypoints, strict=False):
                total += math.hypot(a.x - b.x, a.y - b.y)
        series.append((float(hand_frames[i].t_rel), total))
    return series
