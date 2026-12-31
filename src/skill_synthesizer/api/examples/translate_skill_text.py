from pathlib import Path

from skill_synthesizer.api import DeploymentSettings, SkillTranslation, translate_skill_text


def run(draft_file: Path, model_settings: Path, model_policy: Path) -> SkillTranslation:
    return translate_skill_text(
        draft_file, "fr", ai_models=DeploymentSettings.from_yaml(model_settings, model_policy)
    )
