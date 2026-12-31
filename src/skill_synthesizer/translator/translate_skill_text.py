"""Translate skill text with the model selected by settings and policy."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

from skill_format.text_translations import (
    LANGS,
    Language,
    TranslationEntry,
    TranslationIndex,
    document_from_entries,
    draft_language,
    draft_text,
    has_cjk,
    iter_human_texts,
    match_composed_source,
    needs_model,
    source_sha256,
    translation_units,
    write_document,
)

from skill_synthesizer.ai_models.model_provider import ModelProvider
from skill_synthesizer.ai_models.model_settings import ModelSettings

_CHUNK = 6


class TranslationError(RuntimeError):
    """Translation failed."""


def _transcript_captions(spec: dict[str, object]) -> dict[str, str]:
    references = spec.get("references")
    if not isinstance(references, list):
        return {}
    return {
        f"/references/{index}/caption": caption
        for index, ref in enumerate(references)
        if isinstance(ref, dict) and ref.get("kind") == "transcript"
        and isinstance(caption := ref.get("caption"), str) and caption.strip()
    }


def translate_spec(
    spec: dict[str, object],
    settings: ModelSettings,
    *,
    previous: list[TranslationEntry] | None = None,
    languages: Sequence[Language] = LANGS,
) -> list[TranslationEntry]:
    """Fill missing translations, reusing entries whose source hashes still match."""
    if text_leg_is_fake(settings):
        raise TranslationError("Translation requires a real text model")
    french_draft = draft_language(spec) == "fr"
    transcripts = _transcript_captions(spec)
    # Spoken words are whole utterances even if they match a condition template.
    wanted = [
        unit for unit in translation_units(spec)
        if unit[0].partition("/slots/")[0] not in transcripts
    ]
    wanted.extend((pointer, text, False) for pointer, text in transcripts.items())
    localized_conditions = {}
    for pointer, source in iter_human_texts(spec):
        if pointer in transcripts:
            continue
        matched = match_composed_source(source)
        if matched is not None:
            key, slots, source_lang = matched
            if source_lang != "zh-Hant":
                localized_conditions[pointer] = (source, key, slots, source_lang)
    kept: dict[str, TranslationEntry] = {}
    if previous:
        for entry in previous:
            kept[entry.pointer] = entry
    pending: dict[tuple[str, str], str] = {}
    entries: list[TranslationEntry] = []
    for pointer, text, is_slot in wanted:
        condition = localized_conditions.get(pointer.rpartition("/slots/")[0]) if is_slot else None
        field_language: Language | None = condition[3] if condition else None
        transcript = pointer in transcripts
        if not transcript and field_language is None and french_draft and not has_cjk(text):
            field_language = "fr"
        digest = source_sha256(text)
        old = kept.get(pointer)
        translations: dict[str, str] = {}
        if old is not None and old.source_sha256 == digest:
            translations.update(old.translations)
        for lang in languages:
            # Older files may have copied the source without asking the model.
            if transcript and translations.get(lang) == text:
                del translations[lang]
            if translations.get(lang):
                continue
            if not transcript and not _needs_translation(text, lang, slot=is_slot, source_lang=field_language):
                translations[lang] = text
                continue
            pending[(pointer, lang)] = text
        entries.append(
            TranslationEntry(
                pointer=pointer,
                source_sha256=digest,
                source=text,
                translations=translations,
            )
        )
    by_pointer = {entry.pointer: entry for entry in entries}
    if pending:
        for (pointer, target_lang), value in _translate_pending(settings, pending, set(transcripts)).items():
            by_pointer[pointer].translations[target_lang] = value
    # Keep the existing slot-only sidecars for legacy Traditional Chinese conditions.
    for pointer, (source, key, slots, source_lang) in localized_conditions.items():
        digest = source_sha256(source)
        old = kept.get(pointer)
        translations = dict(old.translations) if old is not None and old.source_sha256 == digest else {}
        for lang in languages:
            if lang == source_lang:
                translations[lang] = source
                continue
            rendered_slots = {}
            for name, value in slots.items():
                slot_entry = by_pointer.get(f"{pointer}/slots/{name}")
                rendered_slots[name] = slot_entry.translations.get(lang) if slot_entry is not None else value
            if all(value is not None for value in rendered_slots.values()):
                translations[lang] = draft_text(key, lang, **rendered_slots)
        entries.append(TranslationEntry(pointer, digest, source, translations))
    return entries


def missing_translations(
    entries: list[TranslationEntry], languages: Sequence[str] = LANGS
) -> list[str]:
    """Find untranslated entries that must display their original text."""
    return [
        f"{entry.pointer} {lang}"
        for entry in entries
        for lang in languages
        if lang not in entry.translations
    ]


def translate_spec_file(
    spec_path: Path, settings: ModelSettings, *, languages: Sequence[Language] = LANGS
) -> Path:
    spec = _read_spec(spec_path)
    skill_id, version = _identity(spec, origin=str(spec_path))
    dest = sidecar_path_for_spec(spec_path)
    previous = _previous_entries(dest, skill_id=skill_id, version=version)
    entries = translate_spec(spec, settings, previous=previous, languages=languages)
    _warn_missing(entries, languages)
    write_document(dest, document_from_entries(skill_id, version, entries))
    return dest


def sidecar_path_for_spec(spec_path: Path) -> Path:
    return spec_path.with_suffix(".translations.json")


def text_leg_is_fake(settings: ModelSettings) -> bool:
    _target, backend = settings.resolve()
    return backend.type == "fake"


def _needs_translation(text: str, lang: str, *, slot: bool, source_lang: Language | None) -> bool:
    """Include short free-text instructions when translating."""
    if source_lang is not None:
        if source_lang == lang or re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)+", text):
            return False
        return any(char.isalpha() for char in text)
    if needs_model(text, lang):
        return True
    if not slot or lang not in {"fr", "zh-Hant"} or has_cjk(text):
        return False
    return any(char.isalpha() for char in text)


def _warn_missing(
    entries: list[TranslationEntry], languages: Sequence[str] = LANGS
) -> None:
    missing = missing_translations(entries, languages)
    if missing:
        print(
            "Missing translations. Displaying the original text: " + ", ".join(missing[:8]),
            file=sys.stderr,
        )


def _translate_pending(
    settings: ModelSettings, pending: dict[tuple[str, str], str], transcripts: set[str],
) -> dict[tuple[str, str], str]:
    from skill_synthesizer.ai_models.call_ai_model import provider_for

    # Identical text can need different prompts and validation in the same draft.
    groups: dict[tuple[str, bool], dict[str, list[str]]] = {
        (lang, transcript): {} for lang in LANGS for transcript in (False, True)
    }
    for (pointer, lang), text in pending.items():
        groups[lang, pointer in transcripts].setdefault(text, []).append(pointer)
    provider = provider_for(settings)
    filled: dict[tuple[str, str], str] = {}
    for (lang, transcript), unique in groups.items():
        texts = list(unique)
        for start in range(0, len(texts), _CHUNK):
            chunk = texts[start : start + _CHUNK]
            translated = _infer_chunk(provider, lang, chunk, transcript=transcript)
            for source, value in translated.items():
                for pointer in unique[source]:
                    filled[(pointer, lang)] = value
    return filled


def _infer_chunk(
    provider: ModelProvider, lang: str, sources: list[str], *, transcript: bool,
) -> dict[str, str]:
    """Match responses by exact ID and retry missing translations up to three times."""
    pending_sources = list(sources)
    prompt = _prompt(lang, pending_sources, transcript=transcript)
    out: dict[str, str] = {}
    for _attempt in range(3):
        try:
            result = provider.infer(prompt)
        except Exception as exc:  # Propagate model errors instead of treating them as missing translations.
            raise TranslationError(f"Model translation failed: {exc}") from exc
        text = getattr(result, "text", None)
        if not isinstance(text, str):
            continue
        try:
            mapping = _parse_ids(text, len(pending_sources))
        except TranslationError:
            continue
        missing: list[str] = []
        for index, source in enumerate(pending_sources, start=1):
            value = mapping.get(str(index))
            if value is None or not _acceptable(source, value, lang, transcript=transcript):
                missing.append(source)
                continue
            out[source] = value
        if not missing:
            return out
        pending_sources = missing
        prompt = _prompt(lang, pending_sources, transcript=transcript, strict=True)
    return out


def _prompt(lang: str, sources: list[str], *, transcript: bool, strict: bool = False) -> str:
    language = {"en": "English", "fr": "French", "zh-Hant": "Traditional Chinese"}[lang]
    numbered = {str(index): source for index, source in enumerate(sources, start=1)}
    payload = json.dumps(numbered, ensure_ascii=False)
    extra = ""
    if transcript:
        extra = f"If a transcript is already in {language}, return it exactly as written. Otherwise translate it.\n"
    if strict and lang in {"en", "fr"} and transcript:
        extra += "Every translation must contain no Han characters.\n"
    elif strict and lang in {"en", "fr"}:
        extra = (
            " Every translation must be different from its source and must "
            "contain no Han characters.\n"
        )
    elif strict and lang == "zh-Hant":
        # Repeating "return it exactly as written" here makes models copy single French words.
        extra = " Every translation must contain Traditional Chinese characters.\n"
    return (
        "Translate each skill-manual sentence into "
        f"{language}. Return only a JSON object. Copy each id exactly as the "
        "key and put the translation in the value. Do not return a list. "
        "Do not change the ids. Keep snake_case identifiers, step ids, and "
        "product names unchanged. If a source is a single word, translate that "
        f"word only. Escape quotes inside values. Do not add notes.\n{extra}"
        f"ITEMS:\n{payload}"
    )


def _parse_ids(text: str, count: int) -> dict[str, str]:
    """Accept a JSON object keyed by the requested text IDs."""
    raw = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if fenced:
        raw = fenced.group(1).strip()
    data = _load_json_object(raw)
    if isinstance(data, list):
        raise TranslationError("Expected an object keyed by text ID, got an array")
    if not isinstance(data, dict):
        raise TranslationError("Expected a JSON object mapping text IDs to translations")
    allowed = {str(index) for index in range(1, count + 1)}
    out: dict[str, str] = {}
    for key, value in data.items():
        if key not in allowed or not isinstance(value, str) or not value.strip():
            continue
        out[key] = value.strip()
    return out


def _load_json_object(raw: str) -> object:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as err:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError as exc:
                raise TranslationError(f"Model response is not valid JSON: {exc}") from exc
        raise TranslationError("Model returned no JSON") from err


def _acceptable(source: str, value: str, lang: str, *, transcript: bool) -> bool:
    if value == source and not transcript:
        return False
    if lang in {"en", "fr"} and has_cjk(value):
        return False
    if lang == "zh-Hant" and not has_cjk(value):
        # Codes, numbers and "OK" have no Chinese form. Models may still change the punctuation.
        return transcript and not _has_word(source) and _letters_and_digits(value) == _letters_and_digits(source)
    return True


def _has_word(text: str) -> bool:
    return any(a.islower() and b.islower() for a, b in pairwise(text))


def _letters_and_digits(text: str) -> str:
    return "".join(filter(str.isalnum, text))


def _read_spec(path: Path) -> dict[str, object]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TranslationError(f"Cannot read skill specification {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise TranslationError(f"Expected a JSON object in {path}")
    spec = data.get("skillspec") if isinstance(data.get("skillspec"), dict) else data
    if not isinstance(spec, dict):
        raise TranslationError(f"Missing skill specification in {path}")
    return spec


def _identity(spec: dict[str, object], *, origin: str) -> tuple[str, str]:
    skill_id = spec.get("skill_id")
    version = spec.get("version")
    if not isinstance(skill_id, str) or not skill_id:
        raise TranslationError(f"Missing skill_id in {origin}")
    if not isinstance(version, str) or not version:
        raise TranslationError(f"Missing version in {origin}")
    return skill_id, version


def _previous_entries(
    path: Path, *, skill_id: str, version: str,
) -> list[TranslationEntry]:
    if not path.is_file():
        return []
    index = TranslationIndex()
    index.add_file(path)
    bucket = index.by_version.get((skill_id, version), {})
    return list(bucket.values())
