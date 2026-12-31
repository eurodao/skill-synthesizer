"""Use a shared origin for video and audio so their start-time offset survives extraction."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from skill_synthesizer.stopping import run_command

from .mp4_reader import Mp4AudioChunk, Mp4Frame

# Whisper expects 16 kHz audio.
_DEFAULT_SAMPLE_RATE_HZ = 16000
_DEFAULT_CHUNK_S = 0.1
_DEFAULT_TARGET_FPS = 5.0
_DEFAULT_CHANNELS = 1
_PCM_ENCODING = "pcm_s16le"


class FfmpegUnavailableError(RuntimeError):
    """FFmpeg or ffprobe is unavailable, or decoding failed."""


def _is_usable_executable(path: str | Path) -> bool:
    """Check that the path is an executable regular file."""
    p = Path(path)
    try:
        return p.is_file() and os.access(p, os.X_OK)
    except OSError:
        return False


def resolve_ffmpeg() -> str | None:
    """Find ffmpeg using SKILL_FFMPEG if set, otherwise search PATH."""
    env = os.environ.get("SKILL_FFMPEG")
    if env:
        env = env.strip()
        if env and _is_usable_executable(env):
            return env
        return None
    which = shutil.which("ffmpeg")
    if which and _is_usable_executable(which):
        return which
    return None


def resolve_ffprobe() -> str | None:
    """Find ffprobe using SKILL_FFPROBE, beside ffmpeg, or on PATH."""
    env = os.environ.get("SKILL_FFPROBE")
    if env:
        env = env.strip()
        if env and _is_usable_executable(env):
            return env
        return None
    ffmpeg = resolve_ffmpeg()
    if ffmpeg:
        sibling = Path(ffmpeg).parent / "ffprobe"
        if _is_usable_executable(sibling):
            return str(sibling)
    which = shutil.which("ffprobe")
    if which and _is_usable_executable(which):
        return which
    return None


def is_available() -> bool:
    """Check that ffmpeg and ffprobe are both available."""
    return resolve_ffmpeg() is not None and resolve_ffprobe() is not None


class FfmpegMp4Extractor:
    """Decode MP4 with FFmpeg and store frame images in the caller's working directory for later review."""

    def __init__(
        self,
        source: str | Path,
        *,
        work_dir: str | Path,
        target_fps: float = _DEFAULT_TARGET_FPS,
        sample_rate_hz: int = _DEFAULT_SAMPLE_RATE_HZ,
        chunk_s: float = _DEFAULT_CHUNK_S,
        channels: int = _DEFAULT_CHANNELS,
        max_long_edge: int | None = None,
    ) -> None:
        self._source = str(source)
        self._work_dir = Path(work_dir)
        self._target_fps = float(target_fps)
        self._sample_rate_hz = int(sample_rate_hz)
        self._chunk_s = float(chunk_s)
        self._channels = int(channels)
        if max_long_edge is not None and (type(max_long_edge) is not int or max_long_edge <= 0):
            raise ValueError("max_long_edge must be a positive integer or None")
        self._max_long_edge = max_long_edge
        self._frames_cache: list[Mp4Frame] | None = None
        self._audio_cache: list[Mp4AudioChunk] | None = None
        self._probe_cache: dict[str, object] | None = None

    def frames(self) -> list[Mp4Frame]:
        """Return timestamped frame URIs in ascending order, or an empty list without a video stream."""
        self._require_ffmpeg()
        if self._frames_cache is None:
            self._frames_cache = self._extract_frames()
        return list(self._frames_cache)

    def audio_chunks(self) -> list[Mp4AudioChunk]:
        """Return timestamped 16 kHz mono PCM chunks, or an empty list without an audio stream."""
        self._require_ffmpeg()
        if self._audio_cache is None:
            self._audio_cache = self._extract_audio()
        return list(self._audio_cache)


    def _require_ffmpeg(self) -> str:
        ffmpeg = resolve_ffmpeg()
        if not ffmpeg:
            env = (os.environ.get("SKILL_FFMPEG") or "").strip()
            if env:
                raise FfmpegUnavailableError(
                    f"SKILL_FFMPEG={env!r} is missing or not executable. "
                    "Set it to an executable "
                    "or unset it to use ffmpeg from PATH."
                )
            raise FfmpegUnavailableError(
                "Cannot find ffmpeg. "
                "Install ffmpeg (for example with apt install ffmpeg) "
                "or set SKILL_FFMPEG to its path."
            )
        return ffmpeg

    def _require_ffprobe(self) -> str:
        ffprobe = resolve_ffprobe()
        if not ffprobe:
            env = (os.environ.get("SKILL_FFPROBE") or "").strip()
            if env:
                raise FfmpegUnavailableError(
                    f"SKILL_FFPROBE={env!r} is missing or not executable. "
                    "Set it to an executable or unset it to look on PATH and beside ffmpeg."
                )
            raise FfmpegUnavailableError(
                "Cannot find ffprobe. "
                "Install the ffmpeg package or set SKILL_FFPROBE to an executable."
            )
        return ffprobe

    def _probe(self) -> dict[str, object]:
        if self._probe_cache is not None:
            return self._probe_cache
        ffprobe = self._require_ffprobe()
        argv = [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            self._source,
        ]
        try:
            proc = run_command(argv, check=True, text=True)
        except FileNotFoundError as exc:
            raise FfmpegUnavailableError(
                f"Cannot run ffprobe ({ffprobe!r}): {exc}"
            ) from exc
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or exc.stdout or "").strip()
            raise FfmpegUnavailableError(
                f"ffprobe failed (exit {exc.returncode}) for {self._source!r}: {err}"
            ) from exc
        try:
            data = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError as exc:
            raise FfmpegUnavailableError(
                f"ffprobe output is not valid JSON: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise FfmpegUnavailableError("ffprobe output must be a JSON object")
        self._probe_cache = data
        return data

    def _stream_start_time(self, codec_type: str) -> float | None:
        """Return the first matching stream's start time in seconds, or None when the stream is absent."""
        streams = self._probe().get("streams") or []
        if not isinstance(streams, list):
            return None
        for s in streams:
            if not isinstance(s, dict) or s.get("codec_type") != codec_type:
                continue
            raw = s.get("start_time")
            if raw is None or raw == "N/A":
                return 0.0
            try:
                return float(raw)
            except (TypeError, ValueError):
                return 0.0
        return None

    def _time_origin(self) -> float:
        """Use the earliest available stream start time as the common origin."""
        starts: list[float] = []
        for kind in ("video", "audio"):
            st = self._stream_start_time(kind)
            if st is not None:
                starts.append(st)
        return min(starts) if starts else 0.0

    def _extract_frames(self) -> list[Mp4Frame]:
        video_start = self._stream_start_time("video")
        if video_start is None:
            return []
        if self._target_fps <= 0:
            raise ValueError(f"target_fps must be positive, got {self._target_fps}")
        origin = self._time_origin()
        t_offset = video_start - origin
        ffmpeg = self._require_ffmpeg()
        self._work_dir.mkdir(parents=True, exist_ok=True)
        pattern = str(self._work_dir / "frame_%05d.jpg")
        filters = f"fps={self._target_fps}"
        if self._max_long_edge is not None:
            edge = self._max_long_edge
            filters += (
                f",scale=w='min(iw,{edge})':h='min(ih,{edge})'"
                ":force_original_aspect_ratio=decrease"
            )
        argv = [
            ffmpeg,
            "-y",
            "-i",
            self._source,
            "-vf",
            filters,
            "-q:v",
            "2",
            pattern,
        ]
        try:
            run_command(argv, check=True, text=True)
        except FileNotFoundError as exc:
            raise FfmpegUnavailableError(
                f"Cannot run ffmpeg ({ffmpeg!r}): {exc}"
            ) from exc
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or exc.stdout or "").strip()
            raise FfmpegUnavailableError(
                f"ffmpeg frame extraction failed (exit {exc.returncode}) for {self._source!r}: {err}"
            ) from exc

        # Use zero-based frame timestamps with the video stream's offset from the shared origin.
        files = sorted(self._work_dir.glob("frame_*.jpg"))
        return [
            Mp4Frame(
                t_rel=round(idx / self._target_fps + t_offset, 9),
                uri=str(path),
            )
            for idx, path in enumerate(files)
        ]

    def _extract_audio(self) -> list[Mp4AudioChunk]:
        audio_start = self._stream_start_time("audio")
        if audio_start is None:
            return []
        origin = self._time_origin()
        t_offset = audio_start - origin
        ffmpeg = self._require_ffmpeg()
        argv = [
            ffmpeg,
            "-y",
            "-i",
            self._source,
            "-vn",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(self._sample_rate_hz),
            "-ac",
            str(self._channels),
            "pipe:1",
        ]
        try:
            proc = run_command(argv, check=True)
        except FileNotFoundError as exc:
            raise FfmpegUnavailableError(
                f"Cannot run ffmpeg ({ffmpeg!r}): {exc}"
            ) from exc
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise FfmpegUnavailableError(
                f"ffmpeg audio extraction failed (exit {exc.returncode}) for {self._source!r}: {err}"
            ) from exc

        pcm = bytes(proc.stdout or b"")
        bytes_per_sample = 2 * self._channels
        if bytes_per_sample <= 0:
            return []
        n_total = len(pcm) // bytes_per_sample
        pcm = pcm[: n_total * bytes_per_sample]
        chunk_n = int(round(self._sample_rate_hz * self._chunk_s))
        if chunk_n <= 0:
            raise ValueError(
                f"Invalid audio chunk length: sample_rate_hz={self._sample_rate_hz} chunk_s={self._chunk_s}"
            )

        chunks: list[Mp4AudioChunk] = []
        offset = 0  # sample index
        while offset < n_total:
            n = min(chunk_n, n_total - offset)
            start_b = offset * bytes_per_sample
            end_b = (offset + n) * bytes_per_sample
            data = pcm[start_b:end_b]
            chunks.append(
                Mp4AudioChunk(
                    t_rel=round(offset / self._sample_rate_hz + t_offset, 9),
                    data=data,
                    n_samples=n,
                    sample_rate_hz=self._sample_rate_hz,
                    channels=self._channels,
                    encoding=_PCM_ENCODING,
                )
            )
            offset += n
        return chunks
