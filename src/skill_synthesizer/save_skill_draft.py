from __future__ import annotations

import fcntl
import json
import os
import secrets
import shutil
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from skill_format.skill_version import VERSION_PATTERN, version_above

from skill_synthesizer.generator.needs_attention import AttentionItem
from skill_synthesizer.synthesis_error import SynthesisError


def attention_file_of(draft_file: Path) -> Path:
    return draft_file.with_suffix(".needs_attention.json")


@dataclass(frozen=True)
class DraftPlace:
    draft_file: Path
    version: str
    frames_dir: Path
    new_folders: tuple[Path, ...]

    def save(
        self, skillspec: dict[str, object], needs_attention: Sequence[AttentionItem]
    ) -> None:
        _write(attention_file_of(self.draft_file), list(needs_attention))
        _write(self.draft_file, {**skillspec, "version": self.version})
        if not any(self.frames_dir.iterdir()):
            self.frames_dir.rmdir()

    def discard(self) -> None:
        # Removing the frames directory releases an unsaved version for reuse.
        saved = self.draft_file.exists()
        attention_file_of(self.draft_file).unlink(missing_ok=True)
        shutil.rmtree(self.frames_dir, ignore_errors=True)
        if saved:
            self.draft_file.unlink(missing_ok=True)
        for folder in reversed(self.new_folders):
            with suppress(OSError):
                folder.rmdir()


@contextmanager
def reserve_draft_place(
    drafts_folder: Path, skill_id: str, version: str | None = None,
) -> Iterator[DraftPlace]:
    if version is not None and (not isinstance(version, str) or not VERSION_PATTERN.fullmatch(version)):
        raise SynthesisError("invalid_version", "Draft version must use X.Y.Z")

    folder = drafts_folder / skill_id
    new_folders: list[Path] = []
    busy: set[str] = set()
    while True:
        new_folders += _make_missing_folders(folder)
        candidate = version or version_above(busy | _versions_with_files(folder))
        draft = folder / f"{candidate}.json"
        frames = folder / f"{candidate}.frames"
        if os.path.lexists(draft):
            if version is not None:
                raise SynthesisError("version_in_use", f"Draft already exists: {draft}")
            busy.add(candidate)
            continue
        try:
            frames.mkdir(exist_ok=True)
            fd = os.open(frames, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except FileNotFoundError:
            continue
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if version is not None:
                    raise SynthesisError("version_in_use", f"Draft is being written: {draft}") from None
                busy.add(candidate)
                continue

            # The previous writer may have cancelled or finished before this lock was acquired.
            try:
                if not os.path.samestat(os.fstat(fd), frames.stat()):
                    continue
            except FileNotFoundError:
                continue
            if os.path.lexists(draft):
                continue

            # Keep the locked directory and clear only leftover screenshots.
            for item in frames.iterdir():
                if item.is_dir() and not item.is_symlink():
                    shutil.rmtree(item)
                else:
                    item.unlink()
            yield DraftPlace(draft, candidate, frames, tuple(new_folders))
            return
        finally:
            os.close(fd)


def _versions_with_files(folder: Path) -> set[str]:
    try:
        return {
            path.stem for path in folder.iterdir()
            if path.suffix == ".json" and VERSION_PATTERN.fullmatch(path.stem) and path.is_file()
        }
    except FileNotFoundError:
        return set()


def _make_missing_folders(folder: Path) -> list[Path]:
    made = []
    for path in (*reversed(folder.parents), folder):
        if path.is_dir():
            continue
        try:
            path.mkdir()
        except FileNotFoundError:
            break
        except FileExistsError:
            if os.path.lexists(path) and not path.is_dir():
                raise
        else:
            made.append(path)
    return made


def _write(target: Path, content: object) -> None:
    temporary = target.with_name(f".{target.name}.{secrets.token_hex(4)}.tmp")
    try:
        temporary.write_text(
            json.dumps(content, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
