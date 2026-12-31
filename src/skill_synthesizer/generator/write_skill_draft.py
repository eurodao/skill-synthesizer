from __future__ import annotations

import logging
from collections.abc import Sequence

from skill_format.findings import ValidationReport
from skill_format.skill_data import MAX_NAME_LENGTH, Applicability, InstanceHint, StepDescription
from skill_format.skill_spec_format import validate_skill_format
from skill_format.terms import ActionResult, OnFailure
from skill_format.text_translations import Language, draft_text

from skill_synthesizer.conditions.dependency_preconditions import materialize_dependency_preconditions
from skill_synthesizer.synthesis_format.perception_evidence import TranscriptLine
from skill_synthesizer.synthesis_format.step_parts import ParameterCandidate, clean_text
from skill_synthesizer.synthesis_format.synthesis_ir import SegmentIR, SynthesisIR
from skill_synthesizer.synthesis_format.understanding import SkillUnderstanding
from skill_synthesizer.task_domains.task_domain import TaskDomain

from .draft import Proposal, ProposedStep
from .fill_in_skill_header import fill_in_skill_header
from .needs_attention import AttentionItem, find_unclear_places
from .objects import _resolve_predicate_object_ids, parts_from_steps
from .references import (
    _draft_evidence_ids,
    _materialize_hint_keyframe_references,
    _materialize_transcript_references,
    _references,
    _skill_references,
)
from .skill_spec_from_draft import skill_spec_from_draft

_LOGGER = logging.getLogger(__name__)


def write_skill_draft(
    *,
    ir: SynthesisIR,
    domain: TaskDomain,
    synthesizer_info: dict[str, object],
    understanding: SkillUnderstanding | None = None,
    transcript: Sequence[TranscriptLine] | None = None,
) -> tuple[dict[str, object], ValidationReport, list[AttentionItem]]:
    """Build a SkillSpec from perception and interpretation, then return it with validation and review
    notes.
    """
    language = domain.parts.language
    steps = [_build_step(seg, language) for seg in ir.segments]
    draft: Proposal = {"steps": steps, "objects": []}
    if ir.task_class:
        draft["task_class"] = str(ir.task_class)
    if understanding is not None:
        draft["description"] = {"what": clean_text(understanding.goal["what"])}
        understanding = _merge_continued_steps(steps, understanding, domain)
    references = _skill_references(steps, ir)
    if references:
        draft["references"] = references

    unclear: list[AttentionItem] = []
    dropped: list[str] = []
    if understanding is not None:
        target = understanding.target_object
        hints = target.instance_hints if target else ()
        transcript_refs = [rid for hint in hints for rid in hint["evidence_refs"]]
        transcript_refs.extend(
            rid for step in understanding.steps for rid in step.fingerprint.evidence_refs
        )
        demo_id = getattr(ir.source, "demo_id", None) or "demo"
        _materialize_transcript_references(
            draft,
            evidence_refs=transcript_refs,
            transcript=transcript,
            demo_id=str(demo_id),
        )
        _materialize_hint_keyframe_references(
            draft,
            evidence_refs=transcript_refs,
            keyframes=ir.perception.keyframes,
            demo_id=str(demo_id),
        )
        unclear.extend(parts_from_steps(draft, understanding, domain, ir.perception.objects))
        dropped.extend(_resolve_predicate_object_ids(draft))
        ir.report.low_confidence.extend(materialize_dependency_preconditions(
            draft, understanding, domain.parts
        ))
        evidence_ids = _draft_evidence_ids(draft)
        evidence_ids.update(t for obj in draft["objects"] for t in obj.get("track_ids", []))
        applicability, lost_hints = _applicability_from_understanding(
            understanding, evidence_ids=evidence_ids
        )
        if applicability is not None:
            draft["applicability"] = applicability
        dropped.extend(lost_hints)
    else:
        dropped.extend(_resolve_predicate_object_ids(draft))

    draft = fill_in_skill_header(draft=draft, ir=ir, synthesizer_info=synthesizer_info, language=language)

    skill = skill_spec_from_draft(draft, domain)
    validation = validate_skill_format(skill)
    dropped.extend(f"Format error at {error.pointer}: {error.message}" for error in validation.errors)
    for note in dropped:
        _LOGGER.warning("%s: %s", skill["skill_id"], note)
    return skill, validation, [*find_unclear_places(skill, ir.source, language), *unclear]


def _merge_continued_steps(
    steps: list[ProposedStep], understanding: SkillUnderstanding, domain: TaskDomain,
) -> SkillUnderstanding:
    """Merge steps that continue work on the same part, retaining the earlier action and count where
    available.
    """
    actions = domain.parts.actions
    readings = {s.step_id: s for s in understanding.steps}
    kept: list[ProposedStep] = []
    redirects: dict[str, str] = {}
    descriptions: dict[str, None] = {}
    for step in steps:
        sid = step["id"]
        reading = readings.get(sid)
        first = kept[-1] if kept else None
        original = readings.get(first["id"]) if first else None
        step["action"] = (reading.fingerprint.action or None) if reading else None
        what = str(step["description"]["what"])
        if not (
            first and original and reading and reading.continues_previous and reading.fingerprint.object
            and reading.fingerprint.object == original.fingerprint.object
        ):
            kept.append(step)
            descriptions = {what: None}
            continue

        first_word = actions.get(first["action"] or "")
        if step["action"] and (first_word is None or first_word["result"] == ActionResult.UNCHANGED):
            first["action"] = step["action"]
        descriptions[what] = None
        first["description"]["what"] = " ".join(descriptions)
        redirects[sid] = first["id"]
        first["video_range"]["end_ms"] = step["video_range"]["end_ms"]
        if "references" in step:
            first["references"] = list(dict.fromkeys(first.get("references", []) + step["references"]))
        if "parameters" in step:
            params = first.setdefault("parameters", {})
            for key, values in step["parameters"].items():
                existing = params.setdefault(key, {})
                assert isinstance(existing, dict) and isinstance(values, dict)
                params[key] = values | existing
        # Keep the result that matches the merged action.
        word = actions.get(first["action"] or "")
        posts = first.setdefault("postconditions", [])
        for post in step.get("postconditions", []):
            name = post["predicate"]
            if name in ActionResult and (word is None or name != word["result"]):
                continue
            if all(name != p["predicate"] for p in posts):
                posts.append(post)

        evidence = original.fingerprint.evidence_refs + reading.fingerprint.evidence_refs
        count = original.release_count
        readings[first["id"]] = original.model_copy(update={
            "release_count": reading.release_count if count is None else count,
            "fingerprint": original.fingerprint.model_copy(
                update={"evidence_refs": tuple(dict.fromkeys(evidence))}
            ),
        })
        del readings[sid]

    if not redirects:
        return understanding
    steps[:] = kept
    dependencies = []
    for edge in understanding.causal_dependencies:
        cause = redirects.get(edge.cause, edge.cause)
        effect = redirects.get(edge.effect, edge.effect)
        if cause != effect:
            dependencies.append(edge.model_copy(update={"cause": cause, "effect": effect}))
    return understanding.model_copy(update={
        "steps": tuple(readings.values()), "causal_dependencies": tuple(dependencies),
    })


def _applicability_from_understanding(
    understanding: SkillUnderstanding | None,
    *,
    evidence_ids: set[str] | None = None,
) -> tuple[Applicability | None, list[str]]:
    """Build product applicability and keep only clues whose supporting evidence can be resolved."""
    warnings: list[str] = []
    if understanding is None:
        return None, warnings
    target = understanding.target_object
    if target is None:
        return None, warnings

    allowed = evidence_ids if evidence_ids is not None else set()

    category = (target.category or "").strip() or None
    layout = (target.layout_style or "").strip() or None
    hints: list[InstanceHint] = []
    for h in target.instance_hints:
        text = h["text"].strip()
        raw_refs = [r.strip() for r in h["evidence_refs"] if r.strip()]
        if not text or not raw_refs:
            continue
        kept: list[str] = []
        dropped: list[str] = []
        seen_ref: set[str] = set()
        for rid in raw_refs:
            if rid in allowed:
                if rid not in seen_ref:
                    seen_ref.add(rid)
                    kept.append(rid)
            else:
                dropped.append(rid)
        missing = ", ".join(dropped)
        if not kept:
            warnings.append(f"Skipped product clue {text!r} because its evidence is missing: {missing}")
            continue
        if dropped:
            warnings.append(f"Removed missing evidence references from product clue {text!r}: {missing}")
        hints.append({"text": text, "evidence_refs": kept})

    features = [f.strip() for f in target.distinguishing_features if f.strip()]

    if category is None and not hints and layout is None and not features:
        return None, warnings

    app: Applicability = {"origin": "inferred"}
    if category is not None:
        app["category"] = category
    if hints:
        app["instance_hints"] = hints
    if layout is not None:
        app["layout_style"] = layout
    if features:
        app["distinguishing_features"] = features
    return app, warnings


def _build_step(seg: SegmentIR, language: Language) -> ProposedStep:
    sid = seg.id
    what = clean_text(seg.description["what"])
    why = clean_text(seg.description.get("why", ""))
    how = clean_text(seg.description.get("how", ""))

    description = StepDescription(what=what)
    if why:
        description["why"] = why
    if how:
        description["how"] = how

    step: ProposedStep = {
        "id": sid,
        "action": None,
        "target_object_id": None,
        "name": what[:MAX_NAME_LENGTH] or draft_text("step_name", language, step=sid),
        "description": description,
    }

    # Preserve track IDs in the source conditions when rewriting draft operands.
    if seg.preconditions_ir:
        step["preconditions"] = [p.copy() for p in seg.preconditions_ir]
    if seg.postconditions_ir:
        step["postconditions"] = [p.copy() for p in seg.postconditions_ir]

    parameters = _parameters(seg, language)
    if parameters:
        step["parameters"] = parameters

    start_ms = max(round(float(seg.time_range.start) * 1000), 0)
    end_ms = max(round(float(seg.time_range.end) * 1000), start_ms + 1)
    step["video_range"] = {"start_ms": start_ms, "end_ms": end_ms}

    references = _references(seg)
    if references:
        step["references"] = references

    step["on_failure"] = OnFailure.REQUEST_PERSON
    return step


def _parameters(seg: SegmentIR, language: Language) -> dict[str, object] | None:
    """Convert parameter candidates to adjustable step parameters."""
    candidates = seg.parameter_candidates or []
    if not candidates:
        return None

    adjustable: dict[str, object] = {}
    for pc in candidates:
        adjustable[pc.name] = _parameter_def(pc, language)
    return {"adjustable": adjustable}


def _parameter_def(pc: ParameterCandidate, language: Language) -> dict[str, object]:
    """Turn a measured parameter into an adjustable parameter with a default."""
    default = pc.value
    lo = pc.min
    hi = pc.max

    # Drop the lower bound if it exceeds the upper bound.
    if lo is not None and hi is not None and lo > hi:
        lo = None

    if isinstance(default, (int, float)) and not isinstance(default, bool):
        if hi is not None and default > hi:
            default = hi
        if lo is not None and default < lo:
            default = lo

    pv: dict[str, object] = {
        "type": _infer_param_type(default),
        "description": draft_text("parameter", language, name=pc.name),
        "default": default,
    }
    if lo is not None:
        pv["min"] = float(lo)
    if hi is not None:
        pv["max"] = float(hi)
    if pc.unit is not None:
        pv["unit"] = str(pc.unit)
    if pc.safety_ref is not None:
        pv["safety_ref"] = str(pc.safety_ref)
    pv["adjustable_by"] = "synthesizer"
    return pv


def _infer_param_type(value: object) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    return "string"
