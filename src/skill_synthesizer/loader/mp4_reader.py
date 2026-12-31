from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from .raw_samples import RawSample


@dataclass(frozen=True)
class Mp4Frame:
    """Extracted color frame with its timestamp and image URI."""

    t_rel: float
    uri: str


@dataclass(frozen=True)
class Mp4AudioChunk:
    """Extracted audio chunk with raw samples and sampling information."""

    t_rel: float
    data: bytes
    n_samples: int
    sample_rate_hz: int
    channels: int = 1
    encoding: str = "pcm_s16le"


@runtime_checkable
class Mp4Extractor(Protocol):
    """An MP4 decoder supplies timestamped frames and 16 kHz audio chunks in ascending order."""

    def frames(self) -> list[Mp4Frame]:
        """Return timestamped color frame references."""
        ...

    def audio_chunks(self) -> list[Mp4AudioChunk]:
        """Return timestamped 16 kHz audio chunks."""
        ...


class Mp4SourceReader:
    """Adapt MP4 video and audio to the sample reader protocol."""

    demo_origin: Literal["recorded", "procedural"]

    def __init__(self, extractor: Mp4Extractor) -> None:
        self._extractor = extractor
        self.demo_origin = "recorded"

    def read_streams(self, roles: Mapping[str, str]) -> dict[str, list[RawSample]]:
        """Return each configured role's samples in time order."""
        out: dict[str, list[RawSample]] = {}
        for role in roles:
            r = str(role)
            if r == "color":
                out[r] = self._color_samples()
            elif r == "audio":
                out[r] = self._audio_samples()
            else:
                # MP4 has no robot streams. The loader checks which streams the mode requires.
                out[r] = []
        return out

    def _color_samples(self) -> list[RawSample]:
        frames = list(self._extractor.frames())
        if not frames:
            raise ValueError(
                "MP4 has no video frames. "
                "This learning mode requires color video "
            )
        frames.sort(key=lambda f: f.t_rel)
        return [
            RawSample(t_rel=float(f.t_rel), payload={"uri": str(f.uri)}) for f in frames
        ]

    def _audio_samples(self) -> list[RawSample]:
        chunks = list(self._extractor.audio_chunks())
        if not chunks:
            raise ValueError(
                "MP4 has no audio track. "
                "This learning mode requires audio "
            )
        chunks.sort(key=lambda c: c.t_rel)
        return [
            RawSample(
                t_rel=float(c.t_rel),
                payload={
                    "audio": {
                        "data": bytes(c.data),
                        "n_samples": int(c.n_samples),
                        "sample_rate_hz": int(c.sample_rate_hz),
                        "channels": int(c.channels),
                        "encoding": str(c.encoding),
                    }
                },
            )
            for c in chunks
        ]
