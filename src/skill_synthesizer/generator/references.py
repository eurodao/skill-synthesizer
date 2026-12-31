from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from skill_synthesizer.synthesis_format.perception import Keyframe
from skill_synthesizer.synthesis_format.perception_evidence import TranscriptLine
from skill_synthesizer.synthesis_format.synthesis_ir import SegmentIR, SynthesisIR

from .draft import Proposal, ProposedStep

_LOGGER = logging.getLogger(__name__)


def _draft_evidence_ids(draft: Proposal) -> set[str]:
    """Return the reference and step IDs that can be used as evidence."""
    ids: set[str] = set()
    for ref in draft.get("references") or []:
        if isinstance(ref, dict):
            rid = ref.get("id")
            if isinstance(rid, str) and rid:
                ids.add(rid)
    for step in draft.get("steps") or []:
        if isinstance(step, dict):
            sid = step.get("id")
            if isinstance(sid, str) and sid:
                ids.add(sid)
    return ids


_TR_ID_SORT_RE = re.compile(r"^tr-(\d+)$")


def _tr_id_sort_key(tid: str) -> tuple[int, str]:
    """Sort transcript IDs by their numeric suffix and put other IDs last."""
    m = _TR_ID_SORT_RE.match(tid)
    if m:
        return (int(m.group(1)), tid)
    return (10**9, tid)


def _materialize_transcript_references(
    draft: Proposal,
    *,
    evidence_refs: Sequence[str],
    transcript: Sequence[TranscriptLine] | None,
    demo_id: str,
) -> None:
    """Add references for cited transcript utterances in numeric order, with duplicate IDs omitted."""
    if not transcript:
        return
    kept_tr = {rid for rid in evidence_refs if rid.startswith("tr-")}
    if not kept_tr:
        return

    by_id: dict[str, object] = {}
    for line in transcript:
        tid = str(getattr(line, "id", "") or "").strip()
        if tid:
            by_id[tid] = line

    existing = {
        r.get("id")
        for r in (draft.get("references") or [])
        if isinstance(r, dict) and r.get("id")
    }
    new_refs: list[dict[str, object]] = []
    for tid in sorted(kept_tr, key=_tr_id_sort_key):
        if tid in existing:
            continue
        matched = by_id.get(tid)
        if matched is None:
            _LOGGER.warning(
                "Skipped transcript reference %r because its utterance is missing", tid
            )
            continue
        t0 = float(getattr(matched, "t_start", 0.0) or 0.0)
        t1 = float(getattr(matched, "t_end", 0.0) or 0.0)
        if t0 > t1:
            t0, t1 = t1, t0
        new_refs.append(
            {
                "id": tid,
                "kind": "transcript",
                "uri": f"transcript://{demo_id}/{tid}",
                "caption": str(getattr(matched, "text", "") or ""),
                "time_range": {"start": t0, "end": t1},
            }
        )
    if not new_refs:
        return
    refs = list(draft.get("references") or [])
    refs.extend(new_refs)
    draft["references"] = refs


def _materialize_hint_keyframe_references(
    draft: Proposal,
    *,
    evidence_refs: Sequence[str],
    keyframes: Sequence[Keyframe],
    demo_id: str,
) -> None:
    """Add cited candidate frames to the draft with their existing IDs."""
    wanted = set(evidence_refs)
    if not wanted:
        return
    existing = {ref.get("id") for ref in draft.get("references") or [] if isinstance(ref, dict)}
    new_refs: list[dict[str, object]] = []
    for frame in keyframes:
        rid = str(frame.id)
        if rid not in wanted or rid in existing:
            continue
        existing.add(rid)
        new_refs.append(
            {
                "id": rid,
                "kind": "keyframe",
                "uri": str(frame.uri) if frame.uri else f"kf://{demo_id}/{rid}",
            }
        )
    if new_refs:
        draft["references"] = [*(draft.get("references") or []), *new_refs]


def _references(seg: SegmentIR) -> list[str]:
    """Return the keyframe IDs referenced by a step."""
    return [str(k) for k in (seg.keyframe_ids or []) if isinstance(k, str)]


def _skill_references(steps: list[ProposedStep], ir: SynthesisIR) -> list[dict[str, object]]:
    """Collect a top-level reference for each keyframe used by a step."""
    kf_by_id = {k.id: k for k in (ir.perception.keyframes or [])}
    demo_id = getattr(ir.source, "demo_id", None) or "demo"
    out: list[dict[str, object]] = []
    seen: set[str] = set()
    for step in steps:
        sid = step.get("id")
        for rid in step.get("references") or []:
            if rid in seen:
                continue
            seen.add(rid)
            kf = kf_by_id.get(rid)
            uri = getattr(kf, "uri", None) if kf is not None else None
            ref: dict[str, object] = {
                "id": rid,
                "kind": "keyframe",
                "uri": str(uri) if uri else f"kf://{demo_id}/{rid}",
            }
            if isinstance(sid, str):
                ref["step_id"] = sid
            out.append(ref)
    return out
