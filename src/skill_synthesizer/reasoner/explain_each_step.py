"""Use scripted action segments for simulated reasoning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from skill_format.skill_data import StepDescription
from skill_format.text_translations import draft_text

from skill_synthesizer.ai_models.model_settings import ScriptedSegment, ordered_script
from skill_synthesizer.component_root import component_concept_tokens, matches_component_concept
from skill_synthesizer.loader.synthetic_human import SYNTHETIC_STEP_S
from skill_synthesizer.reasoner.reasoner_protocol import Reasoner
from skill_synthesizer.reasoner.segments import _TIMELINE_EDGE_TOL, _nearest_frame
from skill_synthesizer.segmenter.object_tracker import normalize_concept
from skill_synthesizer.synthesis_format.perception import (
    Keyframe,
    NarrationSegment,
    ObjectTrack,
    ReasonSegmentation,
    Segment,
)
from skill_synthesizer.synthesis_format.perception_evidence import (
    PerceptionEvidence,
    TranscriptLine,
)
from skill_synthesizer.synthesis_format.step_parts import TimeRange
from skill_synthesizer.synthesis_format.synced_demo import SyncedDemo
from skill_synthesizer.synthesis_format.understanding import (
    CausalDependency,
    SemanticFingerprint,
    SkillUnderstanding,
    StepUnderstanding,
    TargetObject,
)
from skill_synthesizer.task_domains.task_domain import TaskDomain

from .segments import listed_action, narration_record, split_candidate

_TEMPLATE_WARNING = (
    "The simulated reasoner gets segment times, kinds, actions, and objects from its script "
    "and matches product categories using object tracks and the task catalog"
)
NO_SCRIPT_WARNING = "The simulated reasoner has no script and returned only narration"

SYNTHETIC_OPERATIONS: tuple[tuple[str, str], ...] = (
    ("press_latch", "ram_slot_latch"),
    ("grasp_and_place", "ram"),
    ("pull_lever", "cpu_socket_lever"),
    ("open_cover", "cpu_socket_load_plate"),
    ("grasp_and_place", "cpu"),
)


def synthetic_script(n_steps: int) -> tuple[ScriptedSegment, ...]:
    """Generate equal-length scripted action segments for a synthetic demonstration."""
    return tuple(
        ScriptedSegment(
            start=k * SYNTHETIC_STEP_S,
            end=(k + 1) * SYNTHETIC_STEP_S,
            kind="action",
            action=action,
            object=obj,
        )
        for k in range(n_steps)
        for action, obj in (SYNTHETIC_OPERATIONS[k % len(SYNTHETIC_OPERATIONS)],)
    )


def script_for_demo(demo: SyncedDemo) -> tuple[ScriptedSegment, ...] | None:
    """Generate a script only for synthetic demonstrations."""
    if demo.provenance.demo_origin != "procedural":
        return None
    duration = float(demo.timeline.t_end) - float(demo.timeline.t_start)
    return synthetic_script(round(duration / SYNTHETIC_STEP_S))


@dataclass(frozen=True)
class _Candidate:
    """A numbered candidate trimmed to the demonstration timeline."""

    cid: str
    start: float
    end: float
    kind: Literal["action", "narration"]
    what: str
    action: str
    object: str
    release_count: int | None
    continues_previous: bool


class FakeReasoner(Reasoner):
    """Deterministic reasoner driven by a script."""

    def __init__(
        self,
        *,
        domain: TaskDomain | None,
        script: Sequence[ScriptedSegment] | None = None,
    ) -> None:
        if domain is None:
            raise ValueError("The simulated reasoner needs a task domain to identify products and parts")
        self._domain = domain
        self._script = None if script is None else ordered_script(script)

    def reason(
        self, evidence: PerceptionEvidence
    ) -> tuple[ReasonSegmentation, SkillUnderstanding]:
        """Classify scripted candidates and return the resulting steps and interpretation."""
        candidates, unproposed, warnings = self._segment(evidence)
        return self._understand(evidence, candidates, unproposed, warnings)

    def _segment(
        self, evidence: PerceptionEvidence
    ) -> tuple[list[_Candidate], list[NarrationSegment], list[str]]:
        t0 = float(evidence.timeline.t_start)
        t1 = float(evidence.timeline.t_end)
        warnings: list[str] = [] if self._script is not None else [NO_SCRIPT_WARNING]
        script = self._script or ()
        candidates: list[_Candidate] = []
        gaps: list[tuple[float, float]] = []
        cursor = t0
        for seg in script:
            start, end = max(t0, seg.start), min(t1, seg.end)
            if seg.start < t0 - _TIMELINE_EDGE_TOL or seg.end > t1 + _TIMELINE_EDGE_TOL:
                warnings.append(
                    f"Scripted segment [{seg.start}, {seg.end}] exceeds the timeline [{t0}, {t1}]. "
                    + ("Trimmed to the timeline" if end > start else "Skipped")
                )
            if end <= start:
                continue
            if start > cursor + _TIMELINE_EDGE_TOL:
                gaps.append((cursor, start))
            candidates.append(
                _Candidate(
                    cid=f"seg-{len(candidates) + 1}",
                    start=start,
                    end=end,
                    kind="action" if seg.kind == "action" else "narration",
                    what=seg.what or _dominant_text(evidence.transcript, start, end),
                    action=seg.action,
                    object=seg.object,
                    release_count=seg.release_count,
                    continues_previous=seg.continues_previous,
                )
            )
            cursor = end
        if cursor < t1 - _TIMELINE_EDGE_TOL:
            gaps.append((cursor, t1))
        unproposed = [
            narration_record(
                None, "unproposed", start, end, "Interval with no scripted action", action="", obj=""
            )
            for start, end in gaps
        ]
        return candidates, unproposed, warnings

    def _understand(
        self,
        evidence: PerceptionEvidence,
        candidates: Sequence[_Candidate],
        unproposed: Sequence[NarrationSegment],
        warnings: list[str],
    ) -> tuple[ReasonSegmentation, SkillUnderstanding]:
        target = _target_object(evidence, self._domain)
        parts = self._domain.parts
        language = parts.language

        segments: list[Segment] = []
        keyframes: list[Keyframe] = []
        narration: list[NarrationSegment] = list(unproposed)
        candidate_steps: dict[str, str | None] = {}
        steps: list[StepUnderstanding] = []
        for cand in candidates:
            action = listed_action(cand.action, cand.cid, parts.actions, warnings)
            obj = parts.part_ref(cand.object)
            is_step, note = split_candidate(
                evidence,
                cid=cand.cid,
                kind=cand.kind,
                start=cand.start,
                end=cand.end,
                action=action,
                obj=obj,
            )
            if note is not None:
                warnings.append(note)
            if not is_step:
                candidate_steps[cand.cid] = None
                narration.append(
                    narration_record(
                        cand.cid, cand.kind, cand.start, cand.end, cand.what,
                        action=action, obj=obj,
                    )
                )
                continue
            order = len(segments) + 1
            sid = f"s{order}"
            candidate_steps[cand.cid] = sid
            picked = _nearest_frame(evidence, (cand.start + cand.end) / 2.0)
            keyframe_ids: list[str] = []
            if picked is not None:
                # Keep the source frame index, time, and URI. Assign only the new keyframe ID.
                frame_idx, kf_t_rel, uri = picked
                kf = Keyframe(
                    id=f"kf-{sid}",
                    frame_idx=frame_idx,
                    t_rel=kf_t_rel,
                    uri=uri,
                    step_id=sid,
                )
                keyframes.append(kf)
                keyframe_ids = [kf.id]
            time_range = TimeRange(start=cand.start, end=cand.end)
            # Bind every matching track for the scripted part.
            track_ids = [
                o.track_id for o in evidence.objects
                if obj and parts.part_ref(o.normalized_name or o.label) == obj
            ]
            segments.append(
                Segment(
                    id=sid,
                    order=order,
                    time_range=time_range,
                    keyframe_ids=keyframe_ids,
                    object_track_ids=track_ids,
                    description=StepDescription(
                        what=cand.what or draft_text(
                            "timed_step_name", language, step=order, start=cand.start, end=cand.end,
                        )
                    ),
                )
            )
            steps.append(
                StepUnderstanding(
                    step_id=sid,
                    release_count=cand.release_count,
                    continues_previous=cand.continues_previous,
                    fingerprint=SemanticFingerprint(
                        object=obj,
                        action=action,
                        purpose=cand.what or draft_text("step_name", language, step=order),
                        evidence_refs=(*track_ids, *_transcript_refs(evidence.transcript, time_range)),
                    ),
                )
            )

        causal = [
            CausalDependency(
                cause=segments[i].id,
                effect=segments[i + 1].id,
                rationale=draft_text("sequential_dependency", language),
            )
            for i in range(len(segments) - 1)
        ]
        essential = sorted({c for o in evidence.objects if (c := _concept(o))})
        narration.sort(key=lambda rec: (rec.time_range.start, rec.time_range.end))
        segmentation = ReasonSegmentation(
            segments=segments,
            objects=list(evidence.objects),
            keyframes=keyframes,
            warnings=[_TEMPLATE_WARNING, *warnings],
            narration_segments=narration,
            candidate_steps=candidate_steps,
        )
        understanding = SkillUnderstanding(
            goal=StepDescription(what=draft_text(
                "skill_goal", language, mode=evidence.learning_mode, steps=len(steps),
            )),
            causal_dependencies=tuple(causal),
            essential_attributes=tuple(essential),
            incidental_attributes=(),
            contradictions=(),
            target_object=target,
            steps=tuple(steps),
        )
        return segmentation, understanding


def _concept(track: ObjectTrack) -> str:
    """Return the normalized object-track concept."""
    return track.normalized_name or normalize_concept(track.label)


def _dominant_text(transcript: Sequence[TranscriptLine], start: float, end: float) -> str:
    """Return the transcript text with the greatest overlap, or an empty string."""
    best_text, best_overlap = "", 0.0
    for line in transcript:
        overlap = min(line.t_end, end) - max(line.t_start, start)
        if overlap > best_overlap:
            best_overlap, best_text = overlap, line.text
    return best_text


def _transcript_refs(
    transcript: Sequence[TranscriptLine], time_range: TimeRange
) -> list[str]:
    """Return IDs of transcript utterances overlapping the interval."""
    return [
        line.id
        for line in transcript
        if min(line.t_end, time_range.end) - max(line.t_start, time_range.start) > 0.0
    ]


def _target_object(evidence: PerceptionEvidence, domain: TaskDomain) -> TargetObject | None:
    """Match the demonstrated product against the ordered task categories."""
    concepts = domain.component_concepts()
    for category in domain.applicability_categories():
        tokens = component_concept_tokens(concepts.get(category), category)
        if any(matches_component_concept(_concept(o), tokens, name=o.label) for o in evidence.objects):
            return TargetObject(category=category)
    return None
