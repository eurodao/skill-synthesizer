from __future__ import annotations

import re
from datetime import UTC, datetime

from skill_format.skill_data import MAX_NAME_LENGTH, SKILL_ID_PATTERN, ReviewStatus
from skill_format.skill_spec_format import SCHEMA_VERSION
from skill_format.skill_version import FIRST_VERSION, VERSION_PATTERN
from skill_format.text_translations import Language, draft_text, strip_trailing_punctuation

from skill_synthesizer.synthesis_format.synced_demo import DemoProvenance
from skill_synthesizer.synthesis_format.synthesis_ir import SynthesisIR

from .draft import Proposal

_SLUG_RE = re.compile(SKILL_ID_PATTERN)
_DEFAULT_TIMESTAMP = "1970-01-01T00:00:00Z"


def fill_in_skill_header(
    *,
    draft: Proposal,
    ir: SynthesisIR,
    synthesizer_info: dict[str, object],
    language: Language,
) -> Proposal:
    """Return a copy of the draft with required metadata filled in."""
    info = synthesizer_info
    out = draft.copy()
    out.pop("demonstrated_on", None)
    src = ir.source

    out["schema_version"] = SCHEMA_VERSION
    out["skill_id"] = _skill_id(info, src)
    out["name"] = _skill_name(info, ir)
    out["version"] = _semver(info.get("skill_version"))
    out["description"] = _complete_description(out.get("description"), info, ir, language)

    if ir.task_class:
        out["task_class"] = str(ir.task_class)

    out["source"] = _source_dict(src, info)
    demonstrated_on = _demonstrated_on(src)
    if demonstrated_on is not None:
        out["demonstrated_on"] = demonstrated_on
    out["review"] = {"status": ReviewStatus.DRAFT}

    return out


def _slug(value: str) -> str:
    """Normalize a string to a lowercase slug between 3 and 64 characters."""
    s = re.sub(r"[^a-z0-9._-]+", "-", value.strip().lower()).strip("._-")
    if not s or not s[0].isalnum():
        s = f"skill-{s}" if s else "skill"
    s = s[:64]
    while len(s) < 3:
        s = f"{s}-x"
    return s


def _skill_id(info: dict[str, object], src: DemoProvenance) -> str:
    override = info.get("skill_id")
    if isinstance(override, str) and _SLUG_RE.match(override.strip()):
        return override.strip()
    demo_id = getattr(src, "demo_id", None) or "demo"
    return skill_id_for_demo(demo_id)


def skill_id_for_demo(demo_id: str) -> str:
    return _slug(f"skill-{demo_id}")


def _skill_name(info: dict[str, object], ir: SynthesisIR) -> str:
    for cand in (info.get("skill_name"), ir.task_class, ir.task_hint):
        if isinstance(cand, str) and cand.strip():
            return cand.strip()[:MAX_NAME_LENGTH]
    return "synthesized-skill"


def _complete_description(
    existing: object, info: dict[str, object], ir: SynthesisIR, language: Language
) -> dict[str, object]:
    """Complete the what and when fields of the skill description."""
    what = ""
    when = ""
    summary = None
    if isinstance(existing, dict):
        if isinstance(existing.get("what"), str):
            what = existing["what"].strip()
        if isinstance(existing.get("when"), str):
            when = existing["when"].strip()
        if isinstance(existing.get("summary"), str) and existing["summary"].strip():
            summary = existing["summary"].strip()
    elif isinstance(existing, str) and existing.strip():
        what = existing.strip()

    if not what:
        for cand in (info.get("skill_description"), ir.task_hint):
            if isinstance(cand, str) and cand.strip():
                what = cand.strip()
                break
    if not what:
        what = draft_text("default_skill_goal", language, task_class=ir.task_class or "unknown")
    if not when:
        when = draft_text("skill_when", language, what=strip_trailing_punctuation(what))

    out: dict[str, object] = {"what": what, "when": when}
    if summary:
        out["summary"] = summary
    return out


def _semver(value: object) -> str:
    if isinstance(value, str) and VERSION_PATTERN.fullmatch(value):
        return value
    return FIRST_VERSION


def _require_source_field(src: object, name: str) -> str:
    """Require a nonempty provenance field."""
    value = getattr(src, name, None)
    if value is None or (isinstance(value, str) and not str(value).strip()):
        raise ValueError(f"Missing required source field {name}")
    return str(value)


def _source_dict(src: DemoProvenance, info: dict[str, object]) -> dict[str, object]:
    """Convert demonstration provenance to a SkillSpec source, including synthesizer metadata."""
    if (
        getattr(src, "board_brand", None)
        and getattr(src, "board_model", None)
        and not str(getattr(src, "recorded_at", None) or "").strip()
    ):
        raise ValueError(
            "demonstrated_on requires source.demo_id, operator_id, and recorded_at"
        )
    out: dict[str, object] = {
        "demo_origin": _require_source_field(src, "demo_origin"),
        "bag_path": _require_source_field(src, "bag_path"),
        "recorder": _require_source_field(src, "recorder"),
        "recorded_at": _require_source_field(src, "recorded_at"),
    }
    learning_mode = getattr(src, "learning_mode", None)
    if learning_mode:  # Leave missing fields to the format validator.
        out["learning_mode"] = str(learning_mode)
    for key in ("bag_uri", "demo_id", "recorder_version", "operator_id"):
        value = getattr(src, key, None)
        if value:
            out[key] = str(value)

    topics = [str(t) for t in (getattr(src, "topics", None) or []) if t]
    if topics:
        out["topics"] = topics

    frames = {key: value for key, value in src.frames.items() if value}
    if frames:
        out["frames"] = frames
    if src.clock:
        out["clock_sync"] = src.clock

    out["synthesizer"] = _synthesizer(info)
    return out


def _demonstrated_on(src: DemoProvenance) -> list[dict[str, object]] | None:
    """Record the demonstrated board using the identity supplied by a person."""
    board_brand = getattr(src, "board_brand", None)
    board_model = getattr(src, "board_model", None)
    if not board_brand or not board_model:
        return None

    values = {
        "demo_id": getattr(src, "demo_id", None),
        "operator_id": getattr(src, "operator_id", None),
        "recorded_at": getattr(src, "recorded_at", None),
    }
    if any(value is None or not str(value).strip() for value in values.values()):
        raise ValueError(
            "demonstrated_on requires source.demo_id, operator_id, and recorded_at"
        )
    status = getattr(src, "board_status", None)
    return [
        {
            "brand": str(board_brand),
            "model": str(board_model),
            "product_model_id": (
                None if status in {"ambiguous", "not_in_library"} else src.product_model_id
            ),
            **({"board_status": status} if status else {}),
            "demos": [
                {
                    "origin": "operator",
                    "declared_by": str(values["operator_id"]),
                    "declared_at": str(values["recorded_at"]),
                }
            ],
        }
    ]


def _synthesizer(info: dict[str, object]) -> dict[str, object]:
    """Build the source.synthesizer entry."""
    synth = info.get("synthesizer")
    if not isinstance(synth, dict):
        synth = {
            "name": str(info.get("name") or "skill-synthesizer"),
            "version": str(info.get("version") or FIRST_VERSION),
        }
        profile = info.get("profile")
        if profile is not None:
            synth["profile"] = str(profile)
    out: dict[str, object] = {
        "name": str(synth.get("name") or "skill-synthesizer"),
        "version": str(synth.get("version") or FIRST_VERSION),
    }
    if synth.get("profile"):
        out["profile"] = str(synth["profile"])
    model_names = info.get("models") or []
    if not isinstance(model_names, (list, tuple)):
        raise ValueError("models must be a sequence")
    models = [str(m) for m in model_names]
    out["models"] = models
    generated_at = info.get("generated_at")
    if generated_at:
        out["generated_at"] = str(generated_at)
    elif info["all_backends_fake"]:
        out["generated_at"] = _DEFAULT_TIMESTAMP
    else:
        out["generated_at"] = datetime.now(UTC).isoformat()
    return out
