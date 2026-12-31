from __future__ import annotations

import re
from collections.abc import Collection

_OBJ_ID_SLUG_RE = re.compile(r"[^a-z0-9]+")


def object_id_slug(value: str) -> str:
    """Normalize an object name or role to a slug, using object for an empty result."""
    s = _OBJ_ID_SLUG_RE.sub("-", (value or "").strip().lower()).strip("-")
    return s or "object"


def allocate_object_id(
    object_ref: str, used: Collection[str], base_counts: dict[str, int]
) -> str:
    """Assign an o-<slug> ID and append a numeric suffix to resolve duplicates."""
    base = object_id_slug(object_ref)
    n = base_counts.get(base, 0) + 1
    base_counts[base] = n
    if n == 1:
        candidate = f"o-{base}"
    else:
        candidate = f"o-{base}-{n}"
    # Avoid collisions with IDs that already include a numeric suffix.
    if candidate not in used:
        return candidate
    k = n + 1
    while True:
        cand = f"o-{base}-{k}"
        if cand not in used:
            base_counts[base] = k
            return cand
        k += 1
