from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from skill_format.skill_data import StepDescription
from skill_format.text_translations import Language, draft_text

from skill_synthesizer.ai_models.model_call_types import Frame, VideoClip
from skill_synthesizer.ai_models.model_provider import ModelProvider
from skill_synthesizer.synthesis_format.synced_demo import SyncedDemo
from skill_synthesizer.task_domains.task_domain import TaskDomain

from .clip_cutter import ClipCutter
from .keyframer import nearest_frame, sample_frames

_MAX_CONCEPT_FRAMES = 6
# Cap fallback intervals so a long concept list cannot over-segment the video.
_MAX_FALLBACK_SEGMENTS = 6

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "is",
        "are",
        "this",
        "that",
        "these",
        "those",
        "with",
        "for",
        "it",
        "as",
        "by",
        "from",
        "concept",
        "concepts",
        "object",
        "objects",
        "list",
        "task",
        "step",
        "steps",
        "image",
        "frame",
        "scene",
        "none",
        "n/a",
    }
)


@dataclass(frozen=True)
class SegmentDraft:
    """A proposed time interval and its natural-language description."""

    start: float
    end: float
    description: StepDescription


def extract_concepts(
    vlm: ModelProvider,
    demo: SyncedDemo,
    task_hint: str | None,
    *,
    domain: TaskDomain,
) -> list[str]:
    """Extract object concepts from sampled frames and supplement them with task-specific terms."""
    max_frames = getattr(vlm, "max_frames", _MAX_CONCEPT_FRAMES)
    frames = sample_frames(demo.video, max_frames)
    prompt = _concept_prompt(task_hint, domain)
    result = vlm.infer(prompt, frames=frames)
    parsed = _parse_concepts(getattr(result, "text", "") or "")
    seeds = _seed_concepts(domain, task_hint)
    return _dedupe(parsed + seeds)


def describe_segment(
    vlm: ModelProvider,
    demo: SyncedDemo,
    *,
    time_range: tuple[float, float],
    task_hint: str | None,
    language: Language,
    keyframe: Frame | None = None,
    video: VideoClip | None = None,
) -> StepDescription:
    start, end = time_range
    frame = keyframe if keyframe is not None else nearest_frame(demo.video, (start + end) / 2.0)
    frames = [frame] if frame is not None else None
    hint = task_hint or draft_text("default_task_hint", language)
    prompt = draft_text("describe_segment", language, hint=hint, start=start, end=end)
    if video is not None:
        result = vlm.infer(prompt, frames=frames, video=video)
    else:
        result = vlm.infer(prompt, frames=frames)
    what = (getattr(result, "text", "") or "").strip() or draft_text(
        "operation_step", language, start=start, end=end,
    )
    return StepDescription(what=what)


def describe_ranges(
    vlm: ModelProvider,
    demo: SyncedDemo,
    ranges: Sequence[tuple[float, float]],
    task_hint: str | None,
    *,
    language: Language,
    clip_cutter: ClipCutter | None = None,
) -> list[SegmentDraft]:
    """Describe each interval using its midpoint frame and, when supported, the corresponding video clip."""
    use_video = clip_cutter is not None and bool(getattr(vlm, "supports_video", False))
    drafts: list[SegmentDraft] = []
    for start, end in ranges:
        kf = nearest_frame(demo.video, (start + end) / 2.0)
        clip = (
            VideoClip(uri=clip_cutter.cut(demo, start, end), t_start=start, t_end=end)
            if use_video and clip_cutter is not None
            else None
        )
        desc = describe_segment(
            vlm, demo, time_range=(start, end), task_hint=task_hint, language=language, keyframe=kf, video=clip
        )
        drafts.append(SegmentDraft(start=start, end=end, description=desc))
    return drafts


def _concept_prompt(task_hint: str | None, domain: TaskDomain) -> str:
    hint = task_hint or domain.name or "human manipulation demonstration"
    aliases = domain.object_aliases()
    focus_terms = sorted({*aliases, *aliases.values()})
    focus = (
        "\nTask-domain object terms to consider when visibly present: "
        + ", ".join(focus_terms)
        if focus_terms
        else ""
    )
    return (
        "List the salient physical objects in these frames "
        f"for the task: {hint}. Reply as a single comma-separated list of short terms.\n"
        "Example: panel, screw, cable"
        f"{focus}"
    )


def _parse_concepts(text: str) -> list[str]:
    """Parse a list of object concepts from model text and discard unsuitable tokens."""
    out: list[str] = []
    for part in re.split(r"[,;\n]", text):
        token = part.strip().strip(".-*•\t ").lower()
        if not token:
            continue
        if any(ch in token for ch in "[]{}:()"):
            continue
        words = token.split()
        if not (1 <= len(words) <= 4):
            continue
        if not all(re.fullmatch(r"[a-z0-9][a-z0-9_\-]*", w) for w in words):
            continue
        if token in _STOPWORDS or all(w in _STOPWORDS for w in words):
            continue
        out.append(token)
    return out


def _fallback_segment_count(concepts: Sequence[str] | None, demo: SyncedDemo) -> int:
    """Choose the number of fallback intervals from the concept and frame counts."""
    k = len(list(concepts)) if concepts else 0
    n_video = max(1, len(demo.video))
    if k <= 0:
        return 1
    return max(1, min(k, _MAX_FALLBACK_SEGMENTS, n_video))


def _dedupe(items: Sequence[str]) -> list[str]:
    """Deduplicate concepts by normalized spelling and keep their original order."""
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        key = re.sub(r"\s+", "_", (it or "").strip().lower())
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


# Fallback object concepts for an unregistered task.
_GENERIC_SEEDS: list[str] = ["component", "part", "fastener", "tool", "fixture"]


def _seed_concepts(domain: TaskDomain, task_hint: str | None) -> list[str]:
    """Use task-specific concepts when available, otherwise combine the task hint with generic concepts."""
    seeds = domain.vlm_concept_seeds()
    if seeds:
        return list(seeds)
    return _dedupe([*_parse_concepts(task_hint or ""), *_GENERIC_SEEDS])
