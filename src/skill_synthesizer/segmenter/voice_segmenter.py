from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .boundaries import boundaries_to_ranges
from .transcribe_speech import TranscriptSegment

# Stable placeholder for an interval with no transcript.
_FALLBACK_TEXT = "voice:no-transcript"


@dataclass(frozen=True)
class VoiceSegmentDraft:
    """A speech-based segment with its main utterance or a placeholder."""

    start: float
    end: float
    text: str


def propose_voice_segments(
    transcript: Sequence[TranscriptSegment], *, t_start: float, t_end: float
) -> tuple[list[VoiceSegmentDraft], list[str]]:
    """Split the timeline at utterance boundaries and attach transcript text."""
    warnings: list[str] = []
    segs, reordered, overlapped = _sanitized(transcript, t_start, t_end)
    lo, hi = _span(t_start, t_end)
    if reordered:
        warnings.append("voice: sorted transcript segments by time")
    if overlapped:
        warnings.append("voice: split overlapping transcript segments at their boundaries")
    if not segs:
        warnings.append("voice: no transcript segments, so the timeline is a single interval")
        return [VoiceSegmentDraft(start=lo, end=hi, text=_FALLBACK_TEXT)], warnings

    boundaries = _internal_boundaries(segs, lo, hi)
    ranges = boundaries_to_ranges(lo, hi, boundaries)
    drafts = [VoiceSegmentDraft(start=s, end=e, text=_voice_text(segs, s, e)) for s, e in ranges]
    return drafts, warnings


def _span(t_start: float, t_end: float) -> tuple[float, float]:
    """Return the timeline bounds in ascending order."""
    a, b = float(t_start), float(t_end)
    return (a, b) if b >= a else (b, a)


def _sanitized(
    transcript: Sequence[TranscriptSegment], t_start: float, t_end: float
) -> tuple[list[tuple[float, float, str]], bool, bool]:
    """Trim transcript segments to the timeline, discard empty ranges, and report overlaps or reordered
    input.
    """
    lo, hi = _span(t_start, t_end)
    kept: list[tuple[float, float, str]] = []
    for seg in transcript:
        s = min(max(float(seg.t_start), lo), hi)
        e = min(max(float(seg.t_end), lo), hi)
        if e <= s:
            continue
        kept.append((s, e, str(seg.text)))
    ordered = sorted(kept, key=lambda x: (x[0], x[1]))
    reordered = ordered != kept
    overlapped = any(ordered[i][1] > ordered[i + 1][0] for i in range(len(ordered) - 1))
    return ordered, reordered, overlapped


def _internal_boundaries(
    segs: list[tuple[float, float, str]], lo: float, hi: float
) -> list[float]:
    """Use the midpoint of each pause, or the next utterance's start for overlaps, as a boundary."""
    out: list[float] = []
    seen: set[float] = set()
    for i in range(len(segs) - 1):
        prev_end, next_start = segs[i][1], segs[i + 1][0]
        mid = (prev_end + next_start) / 2.0 if next_start >= prev_end else next_start
        b = float(mid)
        if lo < b < hi and b not in seen:
            seen.add(b)
            out.append(b)
    out.sort()
    return out


def _voice_text(segs: list[tuple[float, float, str]], s: float, e: float) -> str:
    """Return the best-overlapping utterance, or a placeholder for a segment with no speech."""
    best_text, best_overlap = _FALLBACK_TEXT, 0.0
    for ss, ee, text in segs:
        overlap = min(ee, e) - max(ss, s)
        if overlap > best_overlap:
            best_overlap, best_text = overlap, text
    return best_text
