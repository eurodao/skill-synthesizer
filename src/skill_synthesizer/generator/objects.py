from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from skill_format.object_ids import allocate_object_id
from skill_format.predicate_args import arg_kind, iter_predicates
from skill_format.skill_data import DraftCount
from skill_format.terms import ActionResult, ObjectId, ObjectRelation

from skill_synthesizer.synthesis_format.perception import ObjectTrack
from skill_synthesizer.synthesis_format.understanding import SkillUnderstanding
from skill_synthesizer.task_domains.task_domain import TaskDomain

from .draft import Proposal, ProposedObject
from .needs_attention import AttentionItem, attention
from .references import _draft_evidence_ids


def parts_from_steps(
    draft: Proposal, understanding: SkillUnderstanding, domain: TaskDomain, tracks: Sequence[ObjectTrack],
) -> list[AttentionItem]:
    """Build parts in action order and assign their IDs to steps. Tracks supply evidence for the parts."""
    parts = domain.parts
    categories = domain.product_categories()
    warnings: list[AttentionItem] = []
    names = {p.type_id: p.name_in(parts.language) for p in parts.types}
    readings = {reading.step_id: reading for reading in understanding.steps}
    operations = [
        (index, step, reading) for index, step in enumerate(draft["steps"])
        if (reading := readings.get(step["id"])) and reading.fingerprint.object
    ]
    refs = [reading.fingerprint.object for _, _, reading in operations]
    removed, released = set(), set()
    for i, (index, step, _) in enumerate(operations):
        if refs[i] in categories:
            warnings.append(attention(
                step["id"], f"/steps/{index}/target_object_id", "select_part", parts.language,
            ))
            continue
        action = parts.actions.get(step["action"] or "")
        if action:
            if action["result"] == ActionResult.REMOVED:
                removed.add(i)
            elif action["result"] == ActionResult.RELEASED:
                released.add(i)

    def held_step(i: int) -> int | None:
        allowed = parts.holds_type_ids.get(refs[i])
        later = range(i + 1, len(refs))
        if allowed is None:
            if i not in released:
                return None
            return next((j for j in later if j in removed and refs[j] != refs[i]), None)
        # Prefer the first intermediate fastener, then the first part removed.
        for j in later:
            if refs[j] in allowed and (parts.holds_type_ids.get(refs[j]) or j in removed):
                return j
        # Use a later matching part when the action still needs review.
        return next((j for j in later if refs[j] in allowed and not operations[j][1]["action"]), None)

    def final_held_part(i: int) -> int | str:
        while (held := held_step(i)) is not None:
            i = held
        return next((j for j in range(i, len(refs)) if j in removed and refs[j] == refs[i]), refs[i])

    evidence = _draft_evidence_ids(draft)
    track_refs = {
        t.track_id: parts.part_ref(t.normalized_name or t.label) for t in tracks
    }
    objects: dict[str, ProposedObject] = {}
    base_counts: dict[str, int] = {}
    current: dict[str, str] = {}
    taken: set[str] = set()
    parents: dict[str, int] = {}
    targets: list[str] = []
    for i, (_, step, reading) in enumerate(operations):
        ref, parent = refs[i], held_step(i)
        oid = current.get(ref)
        # A second removal creates a new instance. A later inspection keeps the same instance.
        if oid is None or (oid in taken and i in removed) or (
            parent is not None and oid in parents and final_held_part(parents[oid]) != final_held_part(parent)
        ):
            oid = allocate_object_id(ref, objects, base_counts)
            current[ref] = oid
            objects[oid] = {
                "id": oid, "type": "part", "name": names.get(ref) or ref,
                "type_id": ref if ref in names else None, "origin": "inferred",
                "grounding": {"evidence_refs": []},
            }
        step["target_object_id"] = oid
        targets.append(oid)
        if i in removed:
            taken.add(oid)
        if parent is not None:
            parents.setdefault(oid, parent)
        obj = objects[oid]
        anchors = obj["grounding"]["evidence_refs"]
        for rid in (step["id"], *reading.fingerprint.evidence_refs):
            if rid in anchors:
                continue
            if track_refs.get(rid) == ref:
                obj.setdefault("track_ids", []).append(rid)
            elif rid not in evidence:
                continue
            anchors.append(rid)

    for oid, j in parents.items():
        objects[oid]["grounding"]["role"] = {"relation": ObjectRelation.FASTENER_OF, "of": targets[j]}
    draft["objects"] = list(objects.values())

    # Sum counts by fastener type and secured object. Leave the total unknown when a step is unclear.
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i in sorted(released):
        if (held := parents.get(targets[i])) is not None:
            groups[refs[i], targets[held]].append(i)
    counts: list[DraftCount] = []
    for indices in groups.values():
        values = [operations[i][2].release_count for i in indices]
        if None in values:
            continue
        total = sum(v for v in values if v is not None)
        for oid in dict.fromkeys(targets[i] for i in indices):
            counts.append({"object_id": ObjectId(oid), "count": total})
    if counts:
        draft["release_counts"] = counts
    return warnings


def _resolve_predicate_object_ids(draft: Proposal) -> list[str]:
    """Resolve predicate operands to parts and return diagnostics for dropped conditions."""
    objects = draft.get("objects") or []
    by_id = {obj["id"]: obj for obj in objects}
    owners: dict[str, set[str]] = {}
    for obj in objects:
        for track in obj.get("track_ids", []):
            owners.setdefault(track, set()).add(obj["id"])
    dropped, removals = [], []
    for pointer, predicate in iter_predicates(draft):
        parts = pointer.strip("/").split("/")
        step = draft["steps"][int(parts[1])] if parts[0] == "steps" else None
        target = step.get("target_object_id") if step else None
        name = predicate["predicate"]
        raw_args = predicate.get("args", [])
        assert isinstance(raw_args, list) and isinstance(name, str)
        args = list(raw_args)
        failures = []
        if name == "reachable" and (step is not None or not args):
            if target in by_id:
                args = [target]
            else:
                failures.append(f"No unique part matches tracks {', '.join(args)}")
        else:
            for ai, arg in enumerate(args):
                if arg_kind(name, ai) != "object_id" or arg in by_id:
                    continue
                candidates = owners.get(arg, set())
                if target in candidates:
                    args[ai] = target
                elif len(candidates) == 1:
                    args[ai] = next(iter(candidates))
                else:
                    matches = ", ".join(sorted(candidates))
                    failures.append(
                        f"Track {arg} matches multiple parts: {matches}" if matches else f"Track {arg} matches no part"
                    )
        if failures:
            if step is None or name != "reachable":
                dropped.append(
                    f"{pointer}: removed condition {name!r} because its part could not be resolved. "
                    + ". ".join(failures)
                )
            # A variation requires a condition, so remove the variation if the condition cannot be resolved.
            removals.append(parts[:-1] if parts[-1] == "condition" else parts)
        elif args != predicate.get("args", []):
            predicate["args"] = args
    # Remove entries in reverse order to preserve pending list indices.
    for parts in reversed(removals):
        _remove(draft, parts)
    return dropped


def _remove(parent: object, parts: list[str]) -> None:
    key, *tail = parts
    if isinstance(parent, list):
        index = int(key)
        if tail:
            _remove(parent[index], tail)
        if not tail or not parent[index]:
            del parent[index]
    elif isinstance(parent, dict):
        if tail:
            _remove(parent[key], tail)
        if not tail or not parent[key]:
            del parent[key]
