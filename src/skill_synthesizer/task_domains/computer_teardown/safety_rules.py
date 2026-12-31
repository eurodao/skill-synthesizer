from __future__ import annotations

from skill_format.skill_data import Check, CheckMethod, Predicate
from skill_format.skill_spec_parts import SafetyItem, SafetyReaction
from skill_format.text_translations import Language, draft_text


def _trigger(
    rule_id: str,
    predicate: str,
    args: list[str],
    language: Language,
    *,
    method: CheckMethod,
    topic: str | None = None,
    executable: bool = False,
    value: bool = True,
) -> Predicate:
    """Build the trigger predicate for a template rule."""
    check = Check(method=method, executable=executable)
    if topic is not None:
        check["topic"] = topic
    return Predicate(
        id=f"{rule_id}-t",
        predicate=predicate,
        args=args,
        operator="==",
        value=value,
        description=draft_text(f"{rule_id}-t", language),
        check=check,
        origin="template",
    )


def safety_templates(language: Language) -> list[SafetyItem]:
    """Return fresh safety rule templates for computer teardown."""
    return [
        SafetyItem(
            id="ct-sf-power-off",
            rule=draft_text("ct-sf-power-off", language),
            type="prohibition",
            severity="critical",
            trigger=_trigger(
                "ct-sf-power-off",
                "powered_on",
                ["device"],
                language,
                method="vision",
                topic="color",
                executable=False,
            ),
            reaction=SafetyReaction.STOP,
            origin="template",
        ),
        SafetyItem(
            id="ct-sf-no-live-work",
            rule=draft_text("ct-sf-no-live-work", language),
            type="prohibition",
            severity="critical",
            trigger=_trigger(
                "ct-sf-no-live-work",
                "contact_live_terminal",
                ["tool", "terminal"],
                language,
                method="vision",
                topic="color",
                executable=False,
            ),
            reaction=SafetyReaction.STOP,
            origin="template",
        ),
        SafetyItem(
            id="ct-sf-esd",
            rule=draft_text("ct-sf-esd", language),
            type="ppe",
            severity="warning",
            trigger=_trigger(
                "ct-sf-esd",
                "esd_grounded",
                ["operator"],
                language,
                method="manual",
                executable=False,
                value=False,
            ),
            reaction=SafetyReaction.REQUEST_PERSON,
            origin="template",
        ),
        SafetyItem(
            id="ct-sf-grip-force",
            rule=draft_text("ct-sf-grip-force", language),
            type="limit",
            severity="warning",
            trigger=_trigger(
                "ct-sf-grip-force",
                "gripper_force_exceeds",
                ["gripper"],
                language,
                method="force_torque",
                topic="wrench",
                executable=True,
            ),
            reaction=SafetyReaction.PAUSE,
            origin="template",
        ),
        SafetyItem(
            id="ct-sf-coop-speed",
            rule=draft_text("ct-sf-coop-speed", language),
            type="limit",
            severity="warning",
            trigger=_trigger(
                "ct-sf-coop-speed",
                "person_in_workspace",
                ["person"],
                language,
                method="vision",
                topic="color",
                executable=False,
            ),
            reaction=SafetyReaction.PAUSE,
            origin="template",
        ),
    ]
