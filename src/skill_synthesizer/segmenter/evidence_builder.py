from __future__ import annotations

from collections.abc import Sequence

from skill_format.text_translations import Language

from skill_synthesizer.ai_models.model_call_types import VideoClip
from skill_synthesizer.ai_models.model_provider import ModelProvider
from skill_synthesizer.synthesis_format.perception import Keyframe, ObjectTrack
from skill_synthesizer.synthesis_format.perception_evidence import (
    BoundaryEvidence,
    PerceptionEvidence,
    TranscriptLine,
    VideoDynamicsClip,
)
from skill_synthesizer.synthesis_format.step_parts import TimeRange
from skill_synthesizer.synthesis_format.synced_demo import SyncedDemo

from .boundaries import boundaries_to_ranges
from .clip_cutter import ClipCutter
from .keyframer import nearest_frame
from .pose_tracker import PoseFrame
from .segmenter import assemble_segmentation
from .transcribe_speech import TranscriptSegment
from .vlm_segmenter import describe_segment


def build_perception_evidence(
    *,
    demo: SyncedDemo,
    concepts: Sequence[str],
    det_tracks: Sequence[ObjectTrack],
    transcript: Sequence[TranscriptSegment],
    boundary_evidence: Sequence[BoundaryEvidence],
    task_hint: str | None,
    language: Language,
    vlm: ModelProvider,
    clip_cutter: ClipCutter,
    pose_frames: Sequence[PoseFrame] = (),
) -> PerceptionEvidence:
    t_start = float(demo.timeline.t_start)
    t_end = float(demo.timeline.t_end)

    transcript_lines = tuple(
        TranscriptLine(
            id=f"tr-{i + 1}",
            t_start=float(s.t_start),
            t_end=float(s.t_end),
            text=str(s.text),
        )
        for i, s in enumerate(transcript)
    )

    # Reuse perception's track numbering while leaving candidate steps to the reasoner.
    objects = tuple(
        assemble_segmentation(
            demo=demo, concepts=concepts, drafts=[], det_tracks=det_tracks
        ).objects
    )

    keyframes = tuple(
        Keyframe(
            id=f"kf-c{i + 1}",
            frame_idx=int(vf.frame_idx),
            t_rel=float(vf.t_rel),
            uri=vf.uri,
            step_id=None,
        )
        for i, vf in enumerate(demo.video)
    )

    video_dynamics = _video_dynamics(
        demo=demo,
        vlm=vlm,
        clip_cutter=clip_cutter,
        boundary_evidence=boundary_evidence,
        task_hint=task_hint,
        language=language,
        t_start=t_start,
        t_end=t_end,
    )

    return PerceptionEvidence(
        demo_id=demo.provenance.demo_id,
        learning_mode=demo.provenance.learning_mode,
        timeline=demo.timeline,
        transcript=transcript_lines,
        objects=objects,
        keyframes=keyframes,
        video_dynamics=video_dynamics,
        boundary_evidence=tuple(boundary_evidence),
        pose_keypoints=tuple(pose_frames),
    )


def _video_dynamics(
    *,
    demo: SyncedDemo,
    vlm: ModelProvider,
    clip_cutter: ClipCutter,
    boundary_evidence: Sequence[BoundaryEvidence],
    task_hint: str | None,
    language: Language,
    t_start: float,
    t_end: float,
) -> tuple[VideoDynamicsClip, ...] | None:
    """For a model that supports video, cut and describe candidate clips at hand motion boundaries. The
    reasoner uses these clips as evidence when choosing the final boundaries.
    """
    if not bool(getattr(vlm, "supports_video", False)):
        return None  # None indicates unavailable video input. An empty tuple means there are no clips.
    bounds = sorted({float(be.t_rel) for be in boundary_evidence})
    clips: list[VideoDynamicsClip] = []
    for start, end in boundaries_to_ranges(t_start, t_end, bounds):
        clip_uri = clip_cutter.cut(demo, start, end)
        keyframe = nearest_frame(demo.video, (start + end) / 2.0)
        description = describe_segment(
            vlm,
            demo,
            time_range=(start, end),
            task_hint=task_hint,
            language=language,
            keyframe=keyframe,
            video=VideoClip(uri=clip_uri, t_start=start, t_end=end),
        )
        clips.append(
            VideoDynamicsClip(
                time_range=TimeRange(start=start, end=end),
                clip_uri=clip_uri,
                description=description,
            )
        )
    return tuple(clips)
