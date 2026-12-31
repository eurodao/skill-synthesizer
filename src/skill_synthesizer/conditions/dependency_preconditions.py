"""Derive prerequisites from earlier step results and resolved part relationships."""

from __future__ import annotations

from skill_format.skill_data import Predicate
from skill_format.terms import ActionResult
from skill_format.text_translations import draft_text

from skill_synthesizer.generator.draft import Proposal, ProposedStep
from skill_synthesizer.synthesis_format.understanding import SkillUnderstanding
from skill_synthesizer.task_domains.known_parts import KnownParts


def materialize_dependency_preconditions(
    draft: Proposal, understanding: SkillUnderstanding, parts: KnownParts,
) -> list[str]:
    language = parts.language
    steps = draft["steps"]
    order = {step["id"]: i for i, step in enumerate(steps)}
    holds = {
        obj["id"]: role["of"] for obj in draft["objects"]
        if (role := obj["grounding"].get("role"))
    }
    warnings: list[str] = []

    def inherit(step: ProposedStep, cause: str, post: Predicate, reason: str) -> None:
        pre = step.setdefault("preconditions", [])
        fields = ("predicate", "args", "operator", "value")
        if any(all(item.get(f) == post.get(f) for f in fields) for item in pre):
            return
        inherited = post.copy()
        inherited.pop("confirmed_by", None)
        inherited.pop("confirmed_at", None)
        pre.append({
            **inherited,
            "id": f"{step['id']}-pre-after-{cause}-{post['predicate']}",
            "origin": "inferred",
            "description": draft_text(
                "ui.cond.carry", language, prev=cause, predicate=post["predicate"], rationale=reason,
            ),
        })

    for dependency in understanding.causal_dependencies:
        cause, effect = dependency.cause, dependency.effect
        if cause not in order or effect not in order or order[cause] >= order[effect]:
            warnings.append(f"Skipped dependency {cause} -> {effect}: the cause must be an earlier step")
            continue
        results = [p for p in steps[order[cause]].get("postconditions", [])
                   if p["predicate"] in ActionResult]
        if len(results) != 1:
            warnings.append(f"Skipped dependency {cause} -> {effect}: expected one action result, got {len(results)}")
            continue
        rationale = dependency.rationale or draft_text("causal_proposal", language)
        inherit(steps[order[effect]], cause, results[0], rationale)

    for index, step in enumerate(steps):
        target = step["target_object_id"]
        word = parts.actions.get(step["action"] or "")
        if not target or word is None or word["result"] != ActionResult.REMOVED:
            continue
        for earlier in steps[:index]:
            source = earlier["target_object_id"]
            if not source or holds.get(source) != target:
                continue
            for post in earlier.get("postconditions", []):
                if post.get("args") == [source] and post["predicate"] in ActionResult:
                    rationale = draft_text("securing_part", language, source=source, target=target)
                    inherit(step, earlier["id"], post, rationale)
    return warnings
