from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from skill_recorder.demo_format.demo_manifest import ManifestData
from skill_recorder.demo_format.workspace import WorkspaceRootNotFoundError, find_workspace_root

from .loader.ffmpeg_extractor import FfmpegMp4Extractor
from .loader.ffmpeg_extractor import is_available as ffmpeg_is_available
from .loader.mp4_reader import Mp4SourceReader
from .task_domains.known_parts import Motherboard


class DemoSourceError(ValueError):
    pass


def fill_in_product_model(
    manifest: ManifestData, motherboards: Sequence[Motherboard]
) -> ManifestData:
    def normalize(text: str) -> str:
        return " ".join(text.casefold().split())

    brand, model = manifest.get("board_brand", ""), manifest.get("board_model", "")
    wanted_brand = normalize(brand)
    full_name = normalize(f"{brand} {model}")

    def matches_brand(row: Motherboard) -> bool:
        names = (row.badge_brand_id, row.maker_brand_id, row.canonical_brand, *row.brand_names)
        if not wanted_brand or any(name and normalize(name) == wanted_brand for name in names):
            return True
        return (
            not row.brand_names and bool(model.strip()) and full_name in map(normalize, row.aliases)
        )

    if product_id := manifest.get("product_model_id"):
        queries = {normalize(product_id)}
    elif model.strip():
        queries = {normalize(model), full_name}
    else:
        return manifest
    matches = {
        row.product_model_id: row for row in motherboards
        if queries.intersection(map(normalize, (row.product_model_id, row.model, *row.aliases)))
        and matches_brand(row)
    }
    filled = manifest.copy()
    if len(matches) != 1:
        filled["board_status"] = "ambiguous" if matches else "not_in_library"
        return filled
    board = next(iter(matches.values()))
    filled["product_model_id"] = board.product_model_id
    if not product_id:
        filled["board_status"] = "exact"
    if board.canonical_brand:
        filled["board_brand"] = board.canonical_brand
    filled["board_model"] = model or board.model
    return filled


def video_reference(manifest: ManifestData) -> str:
    bag = manifest["bag"]
    storage_id = bag["storage_id"].strip().lower()
    reference = (bag["path"] or bag.get("uri", "")).strip()
    suffix = PurePosixPath(reference.split("?", 1)[0].split("#", 1)[0]).suffix.lower()
    if not reference or storage_id not in {"", "mp4"} or suffix != ".mp4":
        raise DemoSourceError(
            f"Synthesis requires an MP4 demonstration (storage_id={storage_id!r}, path={reference!r}). "
            "Import the video with skill demo import"
        )
    return reference


def find_video(manifest: ManifestData, demo: Path) -> tuple[str, Path | None]:
    reference = video_reference(manifest)
    video = Path(reference)
    if video.is_absolute() or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", reference):
        return reference, None
    local = demo / video.name
    if local.is_file() and local.parts[-len(video.parts):] == video.parts:
        return str(local), local.parents[len(video.parts) - 1]
    candidates = [Path(reference).absolute()]
    try:
        candidates.insert(0, (find_workspace_root(demo) / reference).absolute())
    except WorkspaceRootNotFoundError:
        pass
    for candidate in candidates:
        if candidate.exists():
            return str(candidate), candidate.parents[len(video.parts) - 1]
    tried = ", ".join(map(str, candidates))
    raise DemoSourceError(f"Cannot find the file referenced by bag.path: {reference!r}. Checked {tried}")


def require_ffmpeg() -> None:
    if ffmpeg_is_available():
        return
    configured = " ".join(
        f"{name}={os.environ[name]!r}"
        for name in ("SKILL_FFMPEG", "SKILL_FFPROBE") if os.environ.get(name)
    )
    raise DemoSourceError(
        "Reading MP4 requires executable copies of ffmpeg and ffprobe"
        + (f". Invalid paths from the environment: {configured}" if configured else ". Executables were not found")
    )


def read_mp4(source: str, *, frames_dir: Path, max_long_edge: int | None) -> Mp4SourceReader:
    options = {} if max_long_edge is None else {"max_long_edge": max_long_edge}
    return Mp4SourceReader(FfmpegMp4Extractor(source, work_dir=frames_dir, **options))
