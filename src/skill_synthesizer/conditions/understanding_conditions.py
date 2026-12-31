from __future__ import annotations

from collections.abc import Mapping

from skill_format import ActionWord
from skill_format.skill_data import Predicate
from skill_format.terms import ActionResult
from skill_format.text_translations import Language, draft_text

from skill_synthesizer.conditions.infer_preconditions_and_postconditions import (
    _MAX_DESC_LEN,
    _make_predicate,
)
from skill_synthesizer.segmenter.object_tracker import normalize_concept
from skill_synthesizer.synthesis_format.perception import (
    ObjectTrack,
    Segment,
    Segmentation,
)
from skill_synthesizer.synthesis_format.understanding import (
    SemanticFingerprint,
    SkillUnderstanding,
    StepUnderstanding,
)

from .infer_preconditions_and_postconditions import ConditionOutcome
from .predicates import PredicateRegistry


def step_understanding_map(
    understanding: SkillUnderstanding,
) -> dict[str, StepUnderstanding]:
    """Index step interpretations by ID, keeping the last entry for each step."""
    return {st.step_id: st for st in understanding.steps}


def derive_conditions_from_understanding(
    *,
    segment: Segment,
    perception: Segmentation,
    fingerprint: SemanticFingerprint,
    actions: Mapping[str, ActionWord],
    language: Language,
    registry: PredicateRegistry | None = None,
    object_aliases: Mapping[str, str] | None = None,
) -> ConditionOutcome:
    """Derive conditions from the step fingerprint. A postcondition requires a known action result and
    a matching object track.
    """
    sid = segment.id
    action = fingerprint.action
    purpose = (fingerprint.purpose or "").strip() or draft_text("step_name", language, step=sid)
    obj_label = (fingerprint.object or "").strip() or draft_text("workpiece", language)
    reachable = draft_text("ui.cond.reachable", language, obj=obj_label, purpose=purpose)
    # (suffix, predicate, args, description)
    pre_specs: list[tuple[str, str, list[str], str]] = [
        ("reach", "reachable", [], reachable[:_MAX_DESC_LEN]),
    ]
    post_specs: list[tuple[str, str, list[str], str]] = []
    outcome = ConditionOutcome()
    word = actions.get(action)
    if word is None:
        outcome.low_confidence.append(f"{sid}: no action, so no postcondition was generated")
    elif (result := word["result"]) != ActionResult.UNCHANGED:
        tid, resolve_warn = _resolve_track_id_in_segment(
            fingerprint.object, segment, perception, object_aliases=object_aliases,
        )
        if tid is not None:
            present = draft_text("ui.cond.object_present", language, obj=obj_label)
            pre_specs.append(("present", "object_present", [tid], present[:_MAX_DESC_LEN]))
            description = draft_text(f"ui.cond.{result}", language, obj=obj_label, action=action)
            post_specs.append((result, result, [tid], description[:_MAX_DESC_LEN]))
        else:
            outcome.low_confidence.append(resolve_warn or (
                f"{sid}: action {action} could not be matched to an object track"
                f" (object={fingerprint.object!r}, "
                f"segment_tracks={list(segment.object_track_ids)})"
            ))

    _emit(sid, "pre", pre_specs, outcome.preconditions, outcome, registry)
    _emit(sid, "post", post_specs, outcome.postconditions, outcome, registry)
    return outcome


def _resolve_track_id_in_segment(
    concept: str | None,
    segment: Segment,
    perception: Segmentation,
    *,
    object_aliases: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """Match the fingerprint's object among the tracks attached to this segment."""
    raw = (concept or "").strip()
    if not raw:
        return None, None
    norm = _canonical_concept(raw, object_aliases)
    seg_ids = list(segment.object_track_ids or [])
    if not seg_ids:
        return (
            None,
            f"{segment.id}: object {raw!r} from the fingerprint is absent from this segment"
            " (segment_tracks=[])",
        )

    objects: list[ObjectTrack] = list(getattr(perception, "objects", []) or [])
    by_id = {o.track_id: o for o in objects}
    # First try an existing track ID in this segment.
    if raw in seg_ids or norm in seg_ids:
        tid = raw if raw in seg_ids else norm
        return tid, None
    # Then match a normalized name within the segment.
    for tid in seg_ids:
        o = by_id.get(tid)
        if o is None:
            continue
        o_norm = _canonical_concept(o.normalized_name or o.label, object_aliases)
        if o_norm and o_norm == norm:
            return o.track_id, None
    return (
        None,
        f"{segment.id}: object {raw!r} from the fingerprint is absent from this segment"
        f" (segment_tracks={seg_ids})",
    )


def _canonical_concept(
    value: object, object_aliases: Mapping[str, str] | None
) -> str:
    """Normalize an object name using the task domain's aliases."""
    current = normalize_concept(str(value or ""))
    if not object_aliases:
        return current
    aliases: dict[str, str] = {}
    for alias, canonical in object_aliases.items():
        left = normalize_concept(str(alias))
        right = normalize_concept(str(canonical))
        if left and right and left not in aliases:
            aliases[left] = right
    seen: set[str] = set()
    while current and current in aliases and current not in seen:
        seen.add(current)
        current = aliases[current]
    return current


def _emit(
    sid: str,
    role: str,
    specs: list[tuple[str, str, list[str], str]],
    sink: list[Predicate],
    outcome: ConditionOutcome,
    registry: PredicateRegistry | None,
) -> None:
    for suffix, predicate, args, description in specs:
        pid = f"{sid}-{role}-{suffix}"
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
