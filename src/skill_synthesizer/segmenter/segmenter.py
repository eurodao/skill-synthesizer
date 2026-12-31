from __future__ import annotations

from collections.abc import Sequence

from skill_synthesizer.synthesis_format.perception import (
    Keyframe,
    ObjectTrack,
    PerceptionSegmentation,
    Segment,
)
from skill_synthesizer.synthesis_format.step_parts import TimeRange
from skill_synthesizer.synthesis_format.synced_demo import SyncedDemo

from .keyframer import pick_keyframe
from .object_tracker import normalize_concept
from .vlm_segmenter import SegmentDraft


def assemble_segmentation(
    *,
    demo: SyncedDemo,
    concepts: Sequence[str],
    drafts: Sequence[SegmentDraft],
    det_tracks: Sequence[ObjectTrack],
    warnings: Sequence[str] | None = None,
) -> PerceptionSegmentation:
    """Combine step intervals, detections, and diagnostics into a numbered segmentation."""
    warnings = list(warnings or [])

    objects, ordered_objids, undetected, assemble_warnings = _assemble_objects(
        concepts, det_tracks
    )
    warnings.extend(assemble_warnings)
    for concept in undetected:
        warnings.append(f"No detection track matches concept {concept!r}, so detected is false")

    segments: list[Segment] = []
    keyframes: list[Keyframe] = []
    n_seg = len(drafts)
    for i, draft in enumerate(drafts):
        sid = f"s{i + 1}"
        kf = pick_keyframe(demo.video, draft.start, draft.end, step_id=sid)
        keyframes.append(kf)
        seg_objids = _segment_object_ids(i, n_seg, ordered_objids)
        segments.append(
            Segment(
                id=sid,
                order=i + 1,
                time_range=TimeRange(start=draft.start, end=draft.end),
                keyframe_ids=[kf.id],
                object_track_ids=seg_objids,
                description=draft.description,
            )
        )

    return PerceptionSegmentation(
        segments=segments,
        objects=objects,
        keyframes=keyframes,
        warnings=warnings,
    )


def _assemble_objects(
    concepts: Sequence[str], det_tracks: Sequence[ObjectTrack]
) -> tuple[list[ObjectTrack], list[str], list[str], list[str]]:
    """Assign IDs to tracks in concept order, preserving separate detections for the same concept."""
    keys: list[str | None] = []
    nameless_clues: list[str] = []
    for i, t in enumerate(det_tracks):
        key = t.normalized_name or normalize_concept(t.label)
        if key:
            keys.append(key)
        else:
            keys.append(None)
            clue = t.track_id or t.category or f"index={i}"
            nameless_clues.append(str(clue))

    assemble_warnings: list[str] = []
    if nameless_clues:
        assemble_warnings.append(
            f"Discarded {len(nameless_clues)} tracks "
            f"with neither a label nor a normalized name: {', '.join(nameless_clues)}"
        )

    objects: list[ObjectTrack] = []
    ordered_objids: list[str] = []
    undetected: list[str] = []
    seen_concepts: set[str] = set()
    used: set[int] = set()
    n = 0

    # Keep every matching track and create a placeholder when none match.
    for concept in concepts:
        norm = normalize_concept(concept)
        if not norm or norm in seen_concepts:
            continue
        seen_concepts.add(norm)
        matching = [i for i, k in enumerate(keys) if k == norm]
        if not matching:
            n += 1
            objid = f"obj-{n}"
            objects.append(
                ObjectTrack(
                    track_id=objid,
                    label=str(concept),
                    category=None,
                    normalized_name=norm,
                    detected=False,
                    confidence=None,
                )
            )
            undetected.append(str(concept))
            ordered_objids.append(objid)
            continue
        for i in matching:
            used.add(i)
            track = det_tracks[i]
            n += 1
            objid = f"obj-{n}"
            objects.append(
                ObjectTrack(
                    track_id=objid,
                    label=track.label or str(concept),
                    category=track.category,
                    normalized_name=norm,
                    detected=True,
                    confidence=track.confidence,
                )
            )
            ordered_objids.append(objid)

    for i, t in enumerate(det_tracks):
        if i in used:
            continue
        track_key = keys[i]
        if not track_key:
            continue
        n += 1
        objid = f"obj-{n}"
        objects.append(
            ObjectTrack(
                track_id=objid,
                label=t.label,
                category=t.category,
                normalized_name=track_key,
                detected=t.detected,
                confidence=t.confidence,
            )
        )
        ordered_objids.append(objid)

    return objects, ordered_objids, undetected, assemble_warnings


def _segment_object_ids(i: int, n_segments: int, ordered_objids: list[str]) -> list[str]:
    """Distribute objects to steps in consecutive groups, preserving concept order."""
    k = len(ordered_objids)
    if k == 0 or n_segments <= 0:
        return []
    lo = i * k // n_segments
    hi = (i + 1) * k // n_segments
    return ordered_objids[lo:hi]
