from __future__ import annotations

from dataclasses import dataclass, field

from skill_format.skill_data import Check, CheckMethod, Predicate
from skill_format.text_translations import Language, draft_text

from skill_synthesizer.ai_models.errors import InferenceError
from skill_synthesizer.ai_models.model_provider import ModelProvider
from skill_synthesizer.synthesis_format.perception import (
    ObjectTrack,
    Segment,
    Segmentation,
)

from .predicates import PredicateRegistry

# Flag detections below this confidence threshold.
LOW_CONFIDENCE_THRESHOLD = 0.5
_MAX_DESC_LEN = 200

# Use vision checks for object presence and removal, and compute checks for pose and reachability.
_CHECK_BY_PREDICATE: dict[str, tuple[CheckMethod, str | None]] = {
    "object_present": ("vision", "color"),
    "removed": ("vision", "color"),
    "reachable": ("compute", None),
    "at_pose": ("compute", None),
}


@dataclass
class ConditionOutcome:
    """Conditions and diagnostics for one segment."""

    preconditions: list[Predicate] = field(default_factory=list)
    postconditions: list[Predicate] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    low_confidence: list[str] = field(default_factory=list)


def _object_index(perception: Segmentation) -> dict[str, ObjectTrack]:
    return {o.track_id: o for o in getattr(perception, "objects", []) or []}


def _primary_object(
    segment: Segment, obj_index: dict[str, ObjectTrack], language: Language
) -> tuple[str | None, str, float | None]:
    """Return the primary object's track ID, label, and confidence."""
    ids = getattr(segment, "object_track_ids", None) or []
    if not ids:
        return None, draft_text("workpiece", language), None
    tid = ids[0]
    obj = obj_index.get(tid)
    if obj is None:
        return tid, tid, None
    label = obj.normalized_name or obj.label or tid
    return tid, label, obj.confidence


def _segment_what(segment: Segment, language: Language) -> str:
    if segment.description and segment.description["what"]:
        return segment.description["what"]
    return draft_text("step_name", language, step=segment.id)


def _segment_summary(llm: ModelProvider | None, segment: Segment, obj_label: str, language: Language) -> str:
    """Summarize the observed state change. The text comes from the model while condition confidence
    comes from perception.
    """
    what = _segment_what(segment, language)
    if llm is None:
        return what
    prompt = draft_text("condition_prompt", language, what=what, obj=obj_label)
    try:
        result = llm.infer(prompt)
    except Exception as exc:
        raise InferenceError(f"Annotation model call failed on backend {llm.backend!r}: {exc}") from exc
    text = (getattr(result, "text", "") or "").strip()
    return (text or what)[:_MAX_DESC_LEN]


def _make_predicate(
    *,
    pid: str,
    predicate: str,
    args: list[str],
    description: str,
) -> Predicate:
    """Build a Boolean predicate and select the check for its type."""
    method, topic = _CHECK_BY_PREDICATE.get(predicate, ("compute", None))
    check = Check(method=method, executable=True)
    if topic is not None:
        check["topic"] = topic
    return Predicate(
        id=pid,
        predicate=predicate,
        args=args,
        operator="==",
        value=True,
        description=description,
        check=check,
        origin="inferred",
    )


def derive_conditions(
    *,
    segment: Segment,
    perception: Segmentation,
    llm: ModelProvider | None,
    language: Language,
    registry: PredicateRegistry | None = None,
) -> ConditionOutcome:
    """Derive reachable and object_present prerequisites, and a removed or at_pose postcondition."""
    obj_index = _object_index(perception)
    tid, label, obj_conf = _primary_object(segment, obj_index, language)
    summary = _segment_summary(llm, segment, label, language)

    sid = segment.id
    pre_specs: list[tuple[str, str, list[str], float | None]] = [
        # (suffix, predicate, args, confidence)
        ("reach", "reachable", [], None),
    ]
    if tid is not None:
        pre_specs.append(("present", "object_present", [tid], obj_conf))

    if tid is not None:
        post_specs: list[tuple[str, str, list[str], float | None]] = [
            ("removed", "removed", [tid], obj_conf),
        ]
    else:
        post_specs = [("settled", "at_pose", [], None)]

    outcome = ConditionOutcome()
    _build(sid, "pre", pre_specs, summary, label, outcome.preconditions, outcome, registry, language)
    _build(sid, "post", post_specs, summary, label, outcome.postconditions, outcome, registry, language)
    return outcome


def _build(
    sid: str,
    role: str,
    specs: list[tuple[str, str, list[str], float | None]],
    summary: str,
    label: str,
    sink: list[Predicate],
    outcome: ConditionOutcome,
    registry: PredicateRegistry | None,
    language: Language,
) -> None:
    template = f"ui.cond.{role}_summary"
    for suffix, predicate, args, conf in specs:
        pid = f"{sid}-{role}-{suffix}"
        description = draft_text(template, language, predicate=predicate, label=label, summary=summary)
        item = _make_predicate(
            pid=pid,
            predicate=predicate,
            args=args,
            description=description,
        )
        if registry is not None:
            err = registry.validate(item)
            if err is not None:
                outcome.dropped.append(f"{pid}: {err}")
                continue
        sink.append(item)
        if conf is not None and conf < LOW_CONFIDENCE_THRESHOLD:
            outcome.low_confidence.append(pid)
