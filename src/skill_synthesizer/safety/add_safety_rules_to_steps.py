from __future__ import annotations

from skill_format import compute_content_hash

from skill_synthesizer.task_domains.registry import safety_rules_of
from skill_synthesizer.task_domains.task_domain import TaskDomain


def safety_rules_version(domain: TaskDomain) -> str:
    return compute_content_hash(safety_rules_of(domain))


def missing_safety_rules(domain: TaskDomain) -> list[str]:
    if safety_rules_of(domain):
        return []
    return [f"No safety rules are configured for {domain.name!r}. A reviewer must supply the safety checks"]
