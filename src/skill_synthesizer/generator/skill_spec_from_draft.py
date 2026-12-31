from __future__ import annotations

from skill_format.terms import ActionResult

from skill_synthesizer.safety.add_safety_rules_to_steps import safety_rules_version
from skill_synthesizer.task_domains.task_domain import TaskDomain

from .draft import Proposal


def skill_spec_from_draft(draft: Proposal, domain: TaskDomain) -> dict[str, object]:
    for step in draft["steps"]:
        conditions = [
            condition for condition in step.pop("postconditions", [])
            if condition["predicate"] not in ActionResult
        ]
        if conditions:
            step["postconditions"] = conditions
    return {
        **draft,
        "safety_rules_version": safety_rules_version(domain),
        "applicability": draft.get("applicability", {"origin": "inferred"}),
    }
