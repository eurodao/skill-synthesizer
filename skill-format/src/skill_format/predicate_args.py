"""Predicate operand types. Unlisted operands are object identifiers."""

from collections.abc import Iterator, Mapping

# Declare exceptions per zero-based argument position.
NON_OBJECT_ARGS: dict[str, dict[int, str]] = {
    "at_location": {1: "location_string"},
    "contact_force_exceeds": {0: "step_id"},
    "powered_on": {0: "device_role"},
    "contact_live_terminal": {0: "tool_role", 1: "terminal_role"},
    "esd_grounded": {0: "operator_role"},
    "gripper_force_exceeds": {0: "gripper_role"},
    "person_in_workspace": {0: "person_role"},
}


def arg_kind(predicate: str, index: int) -> str:
    """Return the operand type at the given position."""
    return NON_OBJECT_ARGS.get(predicate, {}).get(index, "object_id")


def iter_predicates(obj: Mapping[str, object]) -> Iterator[tuple[str, dict[str, object]]]:
    """Iterate over predicates in preconditions, postconditions, and variations."""

    def _from_params(params: object, base: str) -> Iterator[tuple[str, dict[str, object]]]:
        if not isinstance(params, dict):
            return
        for k, var in enumerate(params.get("variations") or []):
            if isinstance(var, dict) and isinstance(var.get("condition"), dict):
                yield f"{base}/variations/{k}/condition", var["condition"]

    yield from _from_params(obj.get("parameters"), "/parameters")
    steps = obj.get("steps") or []
    if not isinstance(steps, list):
        return
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        for key in ("preconditions", "postconditions"):
            for k, p in enumerate(step.get(key) or []):
                if isinstance(p, dict):
                    yield f"/steps/{i}/{key}/{k}", p
        yield from _from_params(step.get("parameters"), f"/steps/{i}/parameters")
