from __future__ import annotations

from collections.abc import Mapping

from .computer_teardown.domain import ComputerTeardownDomain
from .known_parts import NO_PARTS, KnownParts
from .task_domain import NullDomain, TaskDomain

_DOMAINS: dict[str, TaskDomain] = {
    ComputerTeardownDomain.name: ComputerTeardownDomain(),
}
DEFAULT_TASK_CLASS = ComputerTeardownDomain.name


def domain_for(task_class: str | None, parts: KnownParts = NO_PARTS) -> TaskDomain:
    """Return the task domain, using a generic domain when the task is unknown."""
    domain = _DOMAINS.get(task_class or "")
    return (domain if domain is not None else NullDomain(task_class or "")).with_parts(parts)


def all_domains() -> list[TaskDomain]:
    """Return all registered task domains in name order."""
    return [_DOMAINS[k] for k in sorted(_DOMAINS)]


def safety_rules_of(domain: TaskDomain) -> list[dict[str, object]]:
    return [
        rule.model_dump(mode="json", exclude_none=True) for rule in domain.safety_templates()
    ]


def demo_short_names() -> Mapping[str, str | None]:
    return {domain.name: domain.demo_short_name for domain in all_domains()}
