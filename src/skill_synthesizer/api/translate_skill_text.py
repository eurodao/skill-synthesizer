from __future__ import annotations

import json
from pathlib import Path
from threading import Event
from typing import Literal, TypedDict

from skill_synthesizer.ai_models.errors import ModelProviderError
from skill_synthesizer.ai_models.model_settings import DeploymentSettings
from skill_synthesizer.ai_models.selection import select_for_run
from skill_synthesizer.stopping import SynthesisStopped, stop_on
from skill_synthesizer.synthesis_error import SynthesisError
from skill_synthesizer.translator.translate_skill_text import translate_spec_file


class TranslatedText(TypedDict):
    field_path: str
    source: str
    translation: str | None


class SkillTranslation(TypedDict):
    skill_id: str
    version: str
    language: str
    translation_file: str
    texts: list[TranslatedText]


def translate_skill_text(
    draft_file: str | Path,
    language: Literal["en", "fr", "zh-Hant"],
    *,
    ai_models: DeploymentSettings,
    stop_event: Event | None = None,
) -> SkillTranslation:
    try:
        with stop_on(stop_event):
            settings = select_for_run(ai_models)
            target = translate_spec_file(Path(draft_file), settings, languages=(language,))
    except SynthesisStopped as exc:
        raise SynthesisError("stopped", "Translation stopped before saving") from exc
    except ModelProviderError as exc:
        raise SynthesisError("ai_model_unavailable", str(exc)) from exc
    document = json.loads(target.read_text(encoding="utf-8"))
    return {
        "skill_id": document["skill_id"],
        "version": document["version"],
        "language": language,
        "translation_file": str(target),
        "texts": [
            {
                "field_path": row["pointer"],
                "source": row["source"],
                "translation": row["translations"].get(language),
            }
            for row in document["entries"]
        ],
    }
