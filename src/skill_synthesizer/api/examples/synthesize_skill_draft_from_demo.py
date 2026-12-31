from pathlib import Path
from threading import Event

from skill_synthesizer.api import (
    DeploymentSettings,
    SkillDraft,
    known_parts,
    synthesize_skill_draft_from_demo,
)


def run(
    demo_folder: Path,
    model_settings: Path,
    model_policy: Path | None,
    drafts_folder: Path,
    stop_event: Event,
    catalog_file: Path,
    *,
    allow_fake: bool = False,
) -> SkillDraft:
    return synthesize_skill_draft_from_demo(
        demo_folder,
        task_class="computer_teardown",
        catalog=known_parts(catalog_file),
        ai_models=DeploymentSettings.from_yaml(model_settings, model_policy),
        drafts_folder=drafts_folder,
        stop_event=stop_event,
        on_progress=print,
        allow_fake=allow_fake,
    )
