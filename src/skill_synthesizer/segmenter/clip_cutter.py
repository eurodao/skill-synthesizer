from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from skill_synthesizer.synthesis_format.synced_demo import SyncedDemo


class ClipCutError(RuntimeError):
    """Video clip extraction failed."""


@runtime_checkable
class ClipCutter(Protocol):
    """Interface for cutting a clip from a demonstration."""

    def cut(self, demo: SyncedDemo, t_start: float, t_end: float) -> str:
        """Cut the given time interval and return the clip URI."""
        ...


class FakeClipCutter:
    def cut(self, demo: SyncedDemo, t_start: float, t_end: float) -> str:
        return f"clip://{demo.provenance.demo_id}/{t_start:.3f}-{t_end:.3f}"


class FfmpegClipCutter:
    """Use FFmpeg to cut a clip from the resolved source video and save it under out_dir."""

    def __init__(self, *, out_dir: str, source: str | None) -> None:
        self._out_dir = Path(out_dir)
        self._source = source

    def cut(self, demo: SyncedDemo, t_start: float, t_end: float) -> str:
        import shutil
        import subprocess

        from skill_synthesizer.stopping import run_command

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise ClipCutError("Cannot cut a video clip because ffmpeg was not found")
        source = self._source
        if not source:
            raise ClipCutError(
                f"Cannot cut a clip without the source video for {demo.provenance.demo_id!r}"
            )
        out_name = f"{demo.provenance.demo_id}-{t_start:.3f}-{t_end:.3f}.mp4"
        out_path = (self._out_dir / out_name).absolute()
        argv = [
            ffmpeg,
            "-y",
            "-ss",
            f"{t_start:.3f}",
            "-to",
            f"{t_end:.3f}",
            "-i",
            source,
            "-c",
            "copy",
            str(out_path),
        ]
        try:
            run_command(argv, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ClipCutError(f"FFmpeg could not cut the clip: {exc}") from exc
        return out_path.as_uri()
