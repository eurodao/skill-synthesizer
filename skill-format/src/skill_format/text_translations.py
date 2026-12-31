"""Store translations separately and display them when the source hash matches."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from string import Formatter
from typing import Final, Literal, TypedDict, get_args

from .terms import SHA256_HEX

SCHEMA = "skill_text_translations/0.1"
Language = Literal["zh-Hant", "en", "fr"]
LANGS: Final[tuple[Language, ...]] = get_args(Language)
DEFAULT_LANGUAGE: Final[Language] = "en"


def draft_text(key: str, language: Language, **slots: object) -> str:
    """Render a fixed sentence in the catalog language."""
    return _TEMPLATES[key][language].format(**slots)


def attention_texts(
    key: str, language: Language, **slots: object,
) -> tuple[str, dict[str, str]]:
    translations: dict[str, str] = {lang: draft_text(key, lang, **slots) for lang in LANGS}
    return translations[language], translations


def strip_trailing_punctuation(text: str) -> str:
    return _TRAILING_PUNCTUATION.sub("", text)


def draft_language(spec: dict[str, object]) -> Language | None:
    """Recognize the generated usage sentence in a saved draft."""
    description = spec.get("description")
    when = description.get("when") if isinstance(description, dict) else None
    if isinstance(when, str):
        for language, pattern in _SKILL_WHEN.items():
            if pattern.fullmatch(when):
                return language
    return None


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_HUMAN_KEYS = frozenset(
    {
        "what",
        "when",
        "summary",
        "why",
        "how",
        "description",
        "note",
        "caption",
        "text",
        "name",
        "layout_style",
    }
)
# Only translate the free text in a matched sentence template.
FREE_TEXT_SLOTS = frozenset({"purpose", "action", "rationale", "summary"})


class TranslationFileError(ValueError):
    """An existing translation file is unreadable or has invalid contents."""


@dataclass(frozen=True)
class TranslationEntry:
    pointer: str
    source_sha256: str
    source: str
    translations: dict[str, str]


@dataclass
class TranslationIndex:
    """Translations indexed by skill version, field path, and source hash."""

    by_version: dict[tuple[str, str], dict[str, TranslationEntry]] = field(default_factory=dict)
    by_hash: dict[str, dict[str, str]] = field(default_factory=dict)
    _hash_groups: dict[str, list[dict[str, str]]] = field(default_factory=dict)

    def add_document(self, doc: dict[str, object], *, origin: str) -> None:
        parsed = parse_document(doc, origin=origin)
        key = (parsed["skill_id"], parsed["version"])
        bucket = self.by_version.setdefault(key, {})
        for entry in parsed["entries"]:
            bucket[entry.pointer] = entry
            self._hash_groups.setdefault(entry.source_sha256, []).append(entry.translations)
        self.by_hash = _agreed_hashes(self._hash_groups)

    def add_file(self, path: Path) -> None:
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise TranslationFileError(f"Cannot read translation file {path}: {exc}") from exc
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TranslationFileError(f"Invalid JSON in translation file {path}: {exc}") from exc
        if not isinstance(doc, dict):
            raise TranslationFileError(f"Translation file must contain a JSON object: {path}")
        self.add_document(doc, origin=str(path))

    def entry(self, skill_id: str, version: str, pointer: str) -> TranslationEntry | None:
        if not pointer:
            return None
        return self.by_version.get((skill_id, version), {}).get(pointer)

    def source_translation(
        self, skill_id: str, version: str, digest: str, lang: str,
    ) -> str | None:
        """Prefer this version. Use other versions only when their translations agree."""
        found: list[str] = []
        for entry in self.by_version.get((skill_id, version), {}).values():
            if entry.source_sha256 != digest:
                continue
            value = entry.translations.get(lang)
            if value:
                found.append(value)
        unique = set(found)
        if len(unique) == 1:
            return next(iter(unique))
        if len(unique) > 1:
            return None
        return self.by_hash.get(digest, {}).get(lang) or None


def source_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def has_cjk(text: str) -> bool:
    return _CJK_RE.search(text) is not None


class TranslationDocument(TypedDict):
    skill_id: str
    version: str
    entries: list[TranslationEntry]


def parse_document(doc: dict[str, object], *, origin: str) -> TranslationDocument:
    if doc.get("schema") != SCHEMA:
        raise TranslationFileError(f"{origin} requires schema {SCHEMA}")
    skill_id = doc.get("skill_id")
    version = doc.get("version")
    entries = doc.get("entries")
    if not isinstance(skill_id, str) or not skill_id:
        raise TranslationFileError(f"{origin} requires skill_id")
    if not isinstance(version, str) or not version:
        raise TranslationFileError(f"{origin} requires version")
    if not isinstance(entries, list):
        raise TranslationFileError(f"{origin} requires entries to be an array")
    parsed: list[TranslationEntry] = []
    seen: set[str] = set()
    for item in entries:
        if not isinstance(item, dict):
            raise TranslationFileError(f"{origin} requires each entry to be an object")
        pointer = item.get("pointer")
        digest = item.get("source_sha256")
        source = item.get("source")
        translations = item.get("translations")
        if not isinstance(pointer, str) or not pointer.startswith("/"):
            raise TranslationFileError(f"{origin} has an invalid pointer")
        if pointer in seen:
            raise TranslationFileError(f"{origin} has a duplicate pointer: {pointer}")
        seen.add(pointer)
        if not isinstance(digest, str) or not re.fullmatch(SHA256_HEX, digest):
            raise TranslationFileError(f"{origin} has an invalid source_sha256 at {pointer}")
        if not isinstance(source, str):
            raise TranslationFileError(f"{origin} is missing source at {pointer}")
        if source_sha256(source) != digest:
            raise TranslationFileError(f"{origin} has a source hash mismatch at {pointer}")
        if not isinstance(translations, dict):
            raise TranslationFileError(f"{origin} requires a translations object at {pointer}")
        clean: dict[str, str] = {}
        for lang, value in translations.items():
            if lang not in LANGS:
                raise TranslationFileError(f"{origin} has an unsupported language: {lang}")
            if not isinstance(value, str) or not value:
                raise TranslationFileError(f"{origin} has an empty translation at {pointer} for {lang}")
            clean[lang] = value
        parsed.append(
            TranslationEntry(
                pointer=pointer,
                source_sha256=digest,
                source=source,
                translations=clean,
            )
        )
    return {"skill_id": skill_id, "version": version, "entries": parsed}


def document_from_entries(
    skill_id: str,
    version: str,
    entries: list[TranslationEntry],
) -> dict[str, object]:
    body = [
        {
            "pointer": entry.pointer,
            "source": entry.source,
            "source_sha256": entry.source_sha256,
            "translations": {
                lang: entry.translations[lang] for lang in LANGS if lang in entry.translations
            },
        }
        for entry in sorted(entries, key=lambda item: item.pointer)
    ]
    return {
        "entries": body,
        "schema": SCHEMA,
        "skill_id": skill_id,
        "version": version,
    }


def write_document(path: Path, doc: dict[str, object]) -> None:
    """Write the translations to a separate file so the signed specification is preserved."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def iter_human_texts(spec: dict[str, object]) -> list[tuple[str, str]]:
    """Collect translatable text, skipping change history, provenance, and signatures."""
    found: list[tuple[str, str]] = []

    def walk(node: object, pointer: str) -> None:
        if _skipped(pointer):
            return
        if isinstance(node, dict):
            for key, value in node.items():
                child = f"{pointer}/{key}"
                if key in _HUMAN_KEYS and isinstance(value, str) and value.strip():
                    found.append((child, value))
                elif key == "distinguishing_features" and isinstance(value, list):
                    for index, item in enumerate(value):
                        if isinstance(item, str) and item.strip():
                            found.append((f"{child}/{index}", item))
                else:
                    walk(value, child)
        elif isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, f"{pointer}/{index}")

    walk(spec, "")
    return found


def needs_model(text: str, lang: str) -> bool:
    """Translate prose into other languages and preserve short identifiers and names."""
    if lang not in LANGS:
        return False
    if has_cjk(text):
        return lang != "zh-Hant"
    if lang == "en":
        return False
    return _is_prose(text)


def present(
    text: str,
    *,
    pointer: str,
    lang: str,
    index: TranslationIndex | None,
    skill_id: str = "",
    version: str = "",
    stale_label: str = "(translation stale)",
    compose: Callable[[str], str | None] | None = None,
    known: Callable[[str], str | None] | None = None,
    allow_stale: bool = True,
) -> str:
    """Return display text without changing the specification."""
    if not isinstance(text, str):
        return text
    if lang not in LANGS:
        lang = "zh-Hant"
    composed = compose(text) if compose is not None else None
    if composed:
        return composed
    digest = source_sha256(text)
    entry = None
    if index is not None and pointer:
        entry = index.entry(skill_id, version, pointer)
    if entry is not None and entry.source_sha256 == digest:
        translated = entry.translations.get(lang)
        if translated:
            return translated
    extra = known(text) if known is not None else None
    if extra:
        return extra
    if entry is not None and entry.source_sha256 != digest:
        if allow_stale:
            label = stale_label.strip() or "(translation stale)"
            return f"{text} {label}"
        entry = None
    if entry is None and index is not None:
        translated = index.source_translation(skill_id, version, digest, lang)
        if translated:
            return translated
    return text


def match_composed(text: str) -> tuple[str, dict[str, str]] | None:
    """Recognize a fixed sentence template and extract its slots."""
    result = match_composed_source(text)
    return (result[0], result[1]) if result is not None else None


def match_composed_source(text: str) -> tuple[str, dict[str, str], Language] | None:
    """Find a sentence template, its slots, and the language of the source text."""
    for pattern, key, language in _COMPOSED:
        match = pattern.fullmatch(text)
        if match is None:
            continue
        slots = {name: value for name, value in match.groupdict().items() if value is not None}
        if "obj2" in slots and slots.get("obj") != slots.get("obj2"):
            return None
        slots.pop("obj2", None)
        return key, slots, language
    return None


def translation_units(spec: dict[str, object]) -> list[tuple[str, str, bool]]:
    """Return whole sentences or individual slots. The Boolean identifies a slot."""
    units: list[tuple[str, str, bool]] = []
    for pointer, text in iter_human_texts(spec):
        hit = match_composed(text)
        if hit is None:
            units.append((pointer, text, False))
            continue
        _key, slots = hit
        for name, value in slots.items():
            if not value.strip():
                continue
            if name in FREE_TEXT_SLOTS or has_cjk(value):
                units.append((f"{pointer}/slots/{name}", value, True))
    return units


def _is_prose(text: str) -> bool:
    return (" " in text and len(text) >= 20) or text.endswith(".")


def _skipped(pointer: str) -> bool:
    if pointer.startswith("/review/change_log") or pointer.startswith("/review/signature"):
        return True
    return pointer == "/source" or pointer.startswith("/source/")


def _agreed_hashes(groups: dict[str, list[dict[str, str]]]) -> dict[str, dict[str, str]]:
    agreed: dict[str, dict[str, str]] = {}
    for digest, translations in groups.items():
        merged: dict[str, str] = {}
        conflict = False
        for lang in LANGS:
            values = {item[lang] for item in translations if item.get(lang)}
            if len(values) > 1:
                conflict = True
                break
            if values:
                merged[lang] = next(iter(values))
        if not conflict and merged:
            agreed[digest] = merged
    return agreed


def _template_pattern(template: str, slots: dict[str, str]) -> re.Pattern[str]:
    parts = []
    seen = set()
    for literal, slot, _, _ in Formatter().parse(template):
        parts.append(re.escape(literal))
        if slot is None:
            continue
        if slot in seen:
            # Keep the second occurrence separate so a mismatch rejects the whole template.
            parts.append(f"(?P<{slot}2>.+)")
        else:
            parts.append(f"(?P<{slot}>{slots[slot]})")
        seen.add(slot)
    return re.compile("".join(parts))


_DRAFT_TEXT = json.loads((files(__package__) / "draft_text.json").read_text(encoding="utf-8"))
_TEMPLATES: dict[str, dict[str, str]] = _DRAFT_TEXT["sentences"] | _DRAFT_TEXT["conditions"]
_TRAILING_PUNCTUATION = re.compile(_DRAFT_TEXT["trailing_punctuation"])
_SKILL_WHEN = {
    lang: _template_pattern(_TEMPLATES["skill_when"][lang], {"what": r"[\s\S]*"}) for lang in LANGS
}
_COMPOSED = tuple(
    (
        _template_pattern(
            templates[lang],
            _DRAFT_TEXT["condition_slots"][lang] | _DRAFT_TEXT["condition_slot_overrides"].get(key, {}),
        ),
        key,
        lang,
    )
    for key, templates in _DRAFT_TEXT["conditions"].items()
    for lang in LANGS
)
