from __future__ import annotations

from skill_format.skill_data import Predicate

from skill_synthesizer.task_domains.registry import all_domains
from skill_synthesizer.task_domains.task_domain import PredicateSpec


def _type_name(t: type) -> str:
    return getattr(t, "__name__", str(t))


def _value_matches(value: object, expected: type) -> bool:
    """Check the expected type. Floats accept integers, and Booleans require a Boolean value."""
    if expected is bool:
        return isinstance(value, bool)
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected is str:
        return isinstance(value, str)
    try:
        return isinstance(value, expected)
    except TypeError:
        return False


class PredicateRegistry:
    """Map predicate names to their specifications."""

    def __init__(self) -> None:
        self._specs: dict[str, PredicateSpec] = {}

    def register(
        self,
        name: str,
        value_type: type | None = None,
        *,
        requires_value: bool | None = None,
        description: str | None = None,
    ) -> None:
        """Register or replace a predicate specification. A predicate can omit both its value type and
        expected value.
        """
        if not name:
            raise ValueError("Predicate name must be nonempty")
        rv = bool(requires_value) if requires_value is not None else False
        self._specs[name] = PredicateSpec(
            name=name,
            value_type=value_type,
            requires_value=rv,
            description=description,
        )

    def validate(self, item: Predicate) -> str | None:
        name = item["predicate"]
        if not name:
            return "Predicate must have a name"

        spec = self._specs.get(name)
        if spec is None:
            # Leave unregistered predicates for human review.
            return None

        value = item.get("value")
        op = item.get("operator")

        if value is None:
            if spec.requires_value and op is not None:
                return f"Predicate {name!r} requires a comparison value for operator {op!r}"
            return None

        if spec.value_type is None:
            return None

        if not _value_matches(value, spec.value_type):
            return (
                f"Predicate {name!r} requires value type {_type_name(spec.value_type)}, "
                f"got {type(value).__name__} ({value!r})"
            )
        return None



_BOOL_PREDICATES: tuple[str, ...] = (
    # Visibility and presence
    "object_present",
    "object_absent",
    "object_detected",
    "in_view",
    # Grasping, placement, and fastener release
    "grasped",
    "released",
    "gripper_open",
    "gripper_closed",
    # Attachment and removal
    "attached",
    "detached",
    "connected",
    "disconnected",
    "removed",
    "installed",
    "inserted",
    "seated",
    "aligned",
    "screw_removed",
    "fastener_removed",
    "cable_disconnected",
    "panel_open",
    "panel_closed",
    "cover_removed",
    "board_free",
    # Contact and pose
    "in_contact",
    "contact_made",
    "at_pose",
    "at_home",
    "reachable",
)

# Numeric limits and measurements
_NUMERIC_PREDICATES: tuple[str, ...] = (
    "gripper_force",
    "gripper_force_exceeds",
    "force",
    "peak_force",
    "torque",
    "ee_speed",
    "speed",
    "distance",
    "clearance",
    "insertion_depth",
    "approach_distance",
)


def default_registry() -> PredicateRegistry:
    """Combine general predicates with those declared by the registered task domains."""
    reg = PredicateRegistry()
    for name in _BOOL_PREDICATES:
        reg.register(name, bool)
    for name in _NUMERIC_PREDICATES:
        reg.register(name, float)
    reg.register("at_location", value_type=None)
    reg.register("contact_force_exceeds", value_type=None)
    for domain in all_domains():
        for spec in domain.predicates():
            reg.register(
                spec.name,
                spec.value_type,
                requires_value=spec.requires_value,
                description=spec.description,
            )
    return reg
