from __future__ import annotations


def even_boundaries(t_start: float, t_end: float, n_segments: int) -> list[float]:
    """Return the interior boundaries of equally spaced fallback segments."""
    if n_segments <= 1 or t_end <= t_start:
        return []
    span = t_end - t_start
    return [t_start + span * i / n_segments for i in range(1, n_segments)]


def boundaries_to_ranges(
    t_start: float, t_end: float, boundaries: list[float]
) -> list[tuple[float, float]]:
    """Sort and deduplicate interior boundaries, then return contiguous intervals."""
    pts = sorted({float(b) for b in boundaries if t_start < float(b) < t_end})
    edges = [t_start, *pts, t_end]
    ranges: list[tuple[float, float]] = []
    for i in range(len(edges) - 1):
        s, e = edges[i], edges[i + 1]
        if e > s:
            ranges.append((s, e))
    if not ranges:
        ranges = [(t_start, t_end)]
    return ranges
