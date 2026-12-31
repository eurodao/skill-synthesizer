from __future__ import annotations

from skill_format.skill_data import StepDescription
from skill_recorder.demo_format.demo_manifest import ManifestData

from skill_synthesizer.synthesis_format.annotation import (
    AnnotationBundle,
    AnnotationReport,
    StepAnnotation,
)
from skill_synthesizer.synthesis_format.perception import Segment, Segmentation
from skill_synthesizer.synthesis_format.synced_demo import SyncedDemo
from skill_synthesizer.synthesis_format.synthesis_ir import (
    PerceptionIR,
    SegmentIR,
    SynthesisIR,
)


def assemble_ir(
    *,
    perception: Segmentation,
    annotation: AnnotationBundle,
    report: AnnotationReport,
    demo: SyncedDemo,
    manifest: ManifestData,
) -> SynthesisIR:
    ann_by_step: dict[str, StepAnnotation] = {
        step.step_id: step for step in annotation.per_step
    }

    ordered_segments = sorted(perception.segments, key=lambda s: (s.order, s.id))

    segments_ir: list[SegmentIR] = [
        _segment_to_ir(seg, ann_by_step.get(seg.id))
        for seg in ordered_segments
    ]

    return SynthesisIR(
        ir_version="0.1",
        task_hint=manifest.get("task_hint") or demo.provenance.task_hint,
        task_class=manifest.get("task_class") or demo.provenance.task_class,
        segments=segments_ir,
        perception=PerceptionIR(
            objects=list(perception.objects),
            keyframes=list(perception.keyframes),
        ),
        source=demo.provenance,
        report=report,
    )


def _segment_to_ir(
    seg: Segment,
    ann: StepAnnotation | None,
) -> SegmentIR:
    """Combine a segment and its annotation into a draft step. Object operands still refer to tracks at
    this stage.
    """
    description = seg.description if seg.description is not None else StepDescription(what=seg.id)

    if ann is None:
        return SegmentIR(
            id=seg.id,
            order=seg.order,
            time_range=seg.time_range,
            keyframe_ids=list(seg.keyframe_ids),
            object_track_ids=list(seg.object_track_ids),
            description=description,
        )

    return SegmentIR(
        id=seg.id,
        order=seg.order,
        time_range=seg.time_range,
        keyframe_ids=list(seg.keyframe_ids),
        object_track_ids=list(seg.object_track_ids),
        description=description,
        preconditions_ir=list(ann.preconditions),
        postconditions_ir=list(ann.postconditions),
        parameter_candidates=list(ann.parameter_candidates),
    )
