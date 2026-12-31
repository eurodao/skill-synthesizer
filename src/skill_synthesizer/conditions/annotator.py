from __future__ import annotations

from skill_synthesizer.ai_models.model_provider import ModelProvider
from skill_synthesizer.safety.add_safety_rules_to_steps import missing_safety_rules
from skill_synthesizer.synthesis_format.annotation import (
    AnnotationBundle,
    AnnotationReport,
    StepAnnotation,
)
from skill_synthesizer.synthesis_format.perception import Segmentation
from skill_synthesizer.synthesis_format.understanding import SkillUnderstanding
from skill_synthesizer.task_domains.task_domain import TaskDomain

from .infer_preconditions_and_postconditions import derive_conditions
from .predicates import PredicateRegistry, default_registry
from .understanding_conditions import derive_conditions_from_understanding, step_understanding_map


def annotate(
    *,
    perception: Segmentation,
    llm: ModelProvider | None = None,
    registry: PredicateRegistry | None = None,
    domain: TaskDomain,
    understanding: SkillUnderstanding | None = None,
) -> tuple[AnnotationBundle, AnnotationReport]:
    reg = registry if registry is not None else default_registry()
    object_aliases = domain.object_aliases()
    report = AnnotationReport()

    segments = sorted(perception.segments, key=lambda s: (s.order, s.id))

    per_step: list[StepAnnotation] = []
    und_by_step = step_understanding_map(understanding) if understanding is not None else {}
    contradictions = list(getattr(understanding, "contradictions", None) or [])

    for seg in segments:
        sid = seg.id
        step_und = und_by_step.get(sid) if und_by_step else None
        if step_und is not None:
            outcome = derive_conditions_from_understanding(
                segment=seg,
                perception=perception,
                fingerprint=step_und.fingerprint,
                actions=domain.parts.actions,
                language=domain.parts.language,
                registry=reg,
                object_aliases=object_aliases,
            )
        else:
            if understanding is not None:
                report.low_confidence.append(
                    f"{sid}: using default conditions because the step fingerprint is missing"
                )
            outcome = derive_conditions(
                segment=seg, perception=perception, llm=llm, registry=reg, language=domain.parts.language,
            )
        for c in contradictions:
            if getattr(c, "step_id", None) == sid:
                desc = getattr(c, "description", None) or ""
                warning = f"{sid}: conflicting evidence across modalities"
                report.low_confidence.append(f"{warning}: {desc}" if desc else warning)
        per_step.append(StepAnnotation(
            step_id=sid, preconditions=outcome.preconditions, postconditions=outcome.postconditions,
        ))
        report.dropped.extend(outcome.dropped)
        report.low_confidence.extend(outcome.low_confidence)

    report.low_confidence.extend(missing_safety_rules(domain))

    bundle = AnnotationBundle(
        annotation_version="0.1",
        per_step=per_step,
    )
    return bundle, report
