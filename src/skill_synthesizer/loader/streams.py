from __future__ import annotations

import bisect
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TypedDict

from skill_synthesizer.ai_models.model_call_types import Frame
from skill_synthesizer.synthesis_format.synced_demo import (
    AudioChunk,
    AudioTrack,
    TrajectorySamples,
)

from .raw_samples import RawSample

VIDEO_KEY = "uri"
AUDIO_KEY = "audio"


@dataclass
class AlignmentContext:
    """Shared timeline origin, sample grid, and clock offset for stream alignment."""

    t_start: float
    grid_rel: list[float]
    offset: float


@dataclass
class StreamContribution:
    """One stream processor's contribution to the synchronized demonstration."""

    video: list[Frame] | None = None
    audio: AudioTrack | None = None
    trajectory: TrajectorySamples | None = None
    signal_topics: list[str] = field(default_factory=list)


class StreamPlugin[T](ABC):
    def __init__(self) -> None:
        self._raw: list[tuple[float, T]] = []

    def sample_times(self) -> list[float]:
        return [t for t, _ in self._raw]

    @abstractmethod
    def matches(self, samples: list[RawSample]) -> bool:
        """Report whether this processor handles these samples."""
        ...

    @abstractmethod
    def ingest(self, topic: str, samples: list[RawSample]) -> None:
        """Collect samples for one role."""
        ...

    @abstractmethod
    def finalize(self, ctx: AlignmentContext) -> StreamContribution:
        """Build this processor's contribution using the shared timeline."""
        ...


class VideoStreamPlugin(StreamPlugin[str]):
    """Keep the original video samples and assign frame indices in time order."""

    def matches(self, samples: list[RawSample]) -> bool:
        return any(VIDEO_KEY in s.payload for s in samples)

    def ingest(self, topic: str, samples: list[RawSample]) -> None:
        for s in samples:
            uri = s.payload.get(VIDEO_KEY)
            if uri is not None:
                self._raw.append((float(s.t_rel), str(uri)))

    def finalize(self, ctx: AlignmentContext) -> StreamContribution:
        raw = sorted(self._raw, key=lambda tv: tv[0])
        video = [
            Frame(frame_idx=i, t_rel=round(t - ctx.t_start, 9), uri=uri)
            for i, (t, uri) in enumerate(raw)
        ]
        return StreamContribution(video=video)


class AudioPayload(TypedDict, total=False):
    # Raw audio samples can omit track metadata.
    n_samples: int
    sample_rate_hz: int
    channels: int
    encoding: str
    data: bytes | bytearray | memoryview | str | list[int]


class AudioStreamPlugin(StreamPlugin[AudioPayload]):
    """Keep original audio chunks and use the earliest chunk to determine the track format."""

    def matches(self, samples: list[RawSample]) -> bool:
        return any(AUDIO_KEY in s.payload for s in samples)

    def ingest(self, topic: str, samples: list[RawSample]) -> None:
        for s in samples:
            payload = s.payload.get(AUDIO_KEY)
            if isinstance(payload, dict):
                self._raw.append(
                    (
                        float(s.t_rel),
                        AudioPayload(
                            n_samples=payload.get("n_samples", 0),
                            channels=payload.get("channels", 1),
                            sample_rate_hz=payload.get("sample_rate_hz", 0),
                            encoding=payload.get("encoding", "pcm_s16le"),
                            data=payload.get("data", b""),
                        ),
                    )
                )

    def finalize(self, ctx: AlignmentContext) -> StreamContribution:
        return StreamContribution(audio=_build_audio_track(self._raw, t_start=ctx.t_start))


class ProprioceptionStreamPlugin(StreamPlugin[object]):
    """Resample numeric robot streams to the shared grid using nearest neighbors. Return no trajectory
    if no such streams exist.
    """

    def __init__(self) -> None:
        # Each field has sorted timestamps and corresponding values.
        self._field_series: dict[str, tuple[list[float], list[object]]] = {}
        self._topics: list[str] = []

    def matches(self, samples: list[RawSample]) -> bool:
        # Collect numeric streams that neither the video nor the audio processor handles.
        return True

    def ingest(self, topic: str, samples: list[RawSample]) -> None:
        self._topics.append(topic)
        _collect_numeric(samples, self._field_series)

    def sample_times(self) -> list[float]:
        times: list[float] = []
        for ts, _ in self._field_series.values():
            times.extend(ts)
        return times

    def finalize(self, ctx: AlignmentContext) -> StreamContribution:
        if not self._field_series:
            return StreamContribution(trajectory=None, signal_topics=list(self._topics))
        traj_kwargs: dict[str, object] = {"t_rel": ctx.grid_rel}
        for fname, (times, values) in self._field_series.items():
            traj_kwargs[fname] = _resample_nearest(
                times, values, ctx.grid_rel, t_start=ctx.t_start, offset=ctx.offset
            )
        return StreamContribution(
            trajectory=TrajectorySamples.model_validate(traj_kwargs),
            signal_topics=list(self._topics),
        )


def default_stream_plugins() -> list[
    VideoStreamPlugin | AudioStreamPlugin | ProprioceptionStreamPlugin
]:
    """Create fresh stream processors, ordered by video, audio, and other numeric streams."""
    return [VideoStreamPlugin(), AudioStreamPlugin(), ProprioceptionStreamPlugin()]


def _build_audio_track(
    audio_raw: list[tuple[float, AudioPayload]], *, t_start: float
) -> AudioTrack | None:
    """Build an audio track using the earliest chunk's format and times relative to the timeline origin."""
    if not audio_raw:
        return None
    audio_raw = sorted(audio_raw, key=lambda tc: tc[0])
    head = audio_raw[0][1]
    chunks = [
        AudioChunk(
            t_rel=round(t - t_start, 9),
            n_samples=int(chunk.get("n_samples", 0)),
            data=_as_audio_bytes(chunk.get("data", b"")),
        )
        for t, chunk in audio_raw
    ]
    return AudioTrack(
        sample_rate_hz=int(head.get("sample_rate_hz", 0)),
        channels=int(head.get("channels", 1)),
        encoding=str(head.get("encoding", "pcm_s16le")),
        chunks=chunks,
    )


def _as_audio_bytes(data: bytes | bytearray | memoryview | str | list[int]) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, bytearray | memoryview):
        return bytes(data)
    if isinstance(data, str):
        return data.encode("latin-1", errors="ignore")
    return bytes(data)


def _collect_numeric(
    samples: list[RawSample],
    field_series: dict[str, tuple[list[float], list[object]]],
) -> None:
    """Distribute samples into numeric time series by field."""
    keys: set[str] = set()
    for s in samples:
        keys.update(k for k in s.payload if k != VIDEO_KEY)
    for k in sorted(keys):
        times: list[float] = []
        values: list[object] = []
        for s in samples:
            if k in s.payload:
                times.append(float(s.t_rel))
                values.append(s.payload[k])
        if times:
            order = sorted(range(len(times)), key=lambda i: times[i])
            field_series[k] = ([times[i] for i in order], [values[i] for i in order])


def _resample_nearest(
    times: list[float],
    values: list[object],
    grid_rel: list[float],
    *,
    t_start: float,
    offset: float,
) -> list[object]:
    """Resample scalar or vector data at the nearest timestamp for each grid point."""
    out: list[object] = []
    for g in grid_rel:
        q = t_start + g + offset
        idx = _nearest_index(times, q)
        out.append(_clone_value(values[idx]))
    return out


def _nearest_index(times: list[float], q: float) -> int:
    """Find the closest timestamp in a sorted sequence."""
    n = len(times)
    if n == 1:
        return 0
    i = bisect.bisect_left(times, q)
    if i <= 0:
        return 0
    if i >= n:
        return n - 1
    before = times[i - 1]
    after = times[i]
    return i if (after - q) < (q - before) else i - 1


def _clone_value(v: object) -> object:
    """Copy sample values before passing them to downstream consumers."""
    if isinstance(v, list):
        return [float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else x
                for x in v]
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return v
