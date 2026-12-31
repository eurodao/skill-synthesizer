from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from skill_synthesizer.synthesis_format.synced_demo import AudioChunk, AudioTrack

from .service_http import DemoUnderstandingHttpClient

logger = logging.getLogger(__name__)

# Insert silence or trim overlaps only when chunk times differ by more than this tolerance.
GAP_TOLERANCE_S = 0.050


@dataclass(frozen=True)
class TranscriptSegment:
    """One utterance with times relative to the demonstration timeline."""

    t_start: float
    t_end: float
    text: str


@runtime_checkable
class AudioTranscriber(Protocol):
    """Interface for timestamped audio transcription."""

    def transcribe(self, audio: AudioTrack) -> list[TranscriptSegment]:
        """Return the audio track's transcript segments in time order."""
        ...


class FakeAudioTranscriber:
    """Generate one simulated utterance per run of consecutive chunks with nonzero samples."""

    def transcribe(self, audio: AudioTrack) -> list[TranscriptSegment]:
        sample_rate = float(getattr(audio, "sample_rate_hz", 0) or 0.0)
        chunks: Sequence[AudioChunk] = list(getattr(audio, "chunks", None) or [])
        segments: list[TranscriptSegment] = []
        cluster: list[AudioChunk] = []
        for ch in chunks:
            if _is_voiced(ch):
                cluster.append(ch)
            elif cluster:
                segments.append(_segment_from_cluster(cluster, sample_rate, len(segments) + 1))
                cluster = []
        if cluster:
            segments.append(_segment_from_cluster(cluster, sample_rate, len(segments) + 1))
        return segments


class WhisperTranscriber(DemoUnderstandingHttpClient):
    """Post aligned 16 kHz signed 16-bit PCM to /transcribe with sample_rate, channels, encoding, and
    model as query parameters. Shift the segment times to the demonstration clock.
    """

    default_model = "large-v3-turbo"
    _service_name = "whisper"
    _path = "/transcribe"

    def transcribe(self, audio: AudioTrack) -> list[TranscriptSegment]:
        chunks: Sequence[AudioChunk] = list(getattr(audio, "chunks", None) or [])
        sample_rate = int(getattr(audio, "sample_rate_hz", 0) or 0)
        channels = int(getattr(audio, "channels", 1) or 1)
        encoding = str(getattr(audio, "encoding", "pcm_s16le") or "pcm_s16le")
        pcm, t_offset = _align_pcm_for_whisper(
            chunks, sample_rate_hz=sample_rate, channels=channels, encoding=encoding
        )
        params = {
            "model": self._model,
            "sample_rate": sample_rate,
            "channels": channels,
            "encoding": encoding,
        }
        data = self._post_json(
            content=pcm, params=params, content_type="application/octet-stream"
        )
        segments = data.get("segments")
        if not isinstance(segments, list):
            return []
        return [
            TranscriptSegment(
                t_start=float(s.get("start", 0.0)) + t_offset,
                t_end=float(s.get("end", 0.0)) + t_offset,
                text=str(s.get("text", "")),
            )
            for s in segments
            if isinstance(s, dict)
        ]


_S16LE_ENCODINGS = frozenset({"pcm_s16le", "s16le", "pcm_s16", "linear16"})


def _bytes_per_frame(encoding: str, channels: int) -> int:
    """Return the byte width of a signed 16-bit sample frame across all channels."""
    enc = (encoding or "pcm_s16le").lower()
    if enc not in _S16LE_ENCODINGS:
        raise ValueError(
            f"whisper: unsupported audio encoding {encoding!r}; "
            f"only s16le family supported ({sorted(_S16LE_ENCODINGS)})"
        )
    bps = 2
    return max(1, int(channels) if channels else 1) * bps


def _align_pcm_for_whisper(
    chunks: Sequence[AudioChunk],
    *,
    sample_rate_hz: int,
    channels: int,
    encoding: str,
) -> tuple[bytes, float]:
    """Join PCM chunks in timestamp order. Align sample offsets to the first chunk, filling significant
    gaps with silence and trimming overlaps.
    """
    if not chunks:
        return b"", 0.0

    ordered = sorted(chunks, key=lambda ch: float(getattr(ch, "t_rel", 0.0) or 0.0))
    t0 = float(getattr(ordered[0], "t_rel", 0.0) or 0.0)
    t_offset = t0
    rate = float(sample_rate_hz)
    bpf = _bytes_per_frame(encoding, channels)

    if rate <= 0.0:
        pcm = b"".join(bytes(getattr(ch, "data", b"") or b"") for ch in ordered)
        return pcm, t_offset

    tol = int(round(GAP_TOLERANCE_S * rate))
    parts: list[bytes] = []
    cursor = 0  # Number of complete sample frames already written.
    for ch in ordered:
        t_rel = float(getattr(ch, "t_rel", 0.0) or 0.0)
        n_declared = int(getattr(ch, "n_samples", 0) or 0)
        data = bytes(getattr(ch, "data", b"") or b"")
        samples_i = len(data) // bpf
        if samples_i != n_declared:
            logger.warning(
                "whisper: chunk n_samples mismatch declared=%d actual_bytes_samples=%d; "
                "using byte-derived count",
                n_declared,
                samples_i,
            )
        # Discard an incomplete trailing sample frame.
        data = data[: samples_i * bpf]

        target = int(round((t_rel - t0) * rate))
        delta = target - cursor
        if abs(delta) <= tol:
            pass
        elif delta > 0:
            parts.append(b"\x00" * (delta * bpf))
            cursor += delta
        else:
            n_drop = -delta
            logger.warning(
                "whisper: audio chunk overlap %d samples (>%d tol); discarding head",
                n_drop,
                tol,
            )
            if n_drop >= samples_i:
                logger.warning(
                    "whisper: audio chunk fully covered by prior samples "
                    "(%d drop >= %d available); skipping chunk",
                    n_drop,
                    samples_i,
                )
                continue
            data = data[n_drop * bpf :]
            samples_i -= n_drop

        if samples_i > 0:
            parts.append(data)
            cursor += samples_i

    return b"".join(parts), t_offset


def _is_voiced(chunk: AudioChunk) -> bool:
    """Treat any chunk with nonzero sample bytes as voiced for simulation."""
    data = getattr(chunk, "data", b"") or b""
    return any(data)


def _chunk_duration(chunk: AudioChunk, sample_rate: float) -> float:
    """Return the chunk's duration in seconds."""
    n = int(getattr(chunk, "n_samples", 0) or 0)
    if sample_rate <= 0.0 or n <= 0:
        return 0.0
    return n / sample_rate


def _segment_from_cluster(
    cluster: Sequence[AudioChunk], sample_rate: float, ordinal: int
) -> TranscriptSegment:
    """Build one simulated utterance spanning a group of voiced chunks."""
    first, last = cluster[0], cluster[-1]
    t_start = float(getattr(first, "t_rel", 0.0))
    t_end = float(getattr(last, "t_rel", 0.0)) + _chunk_duration(last, sample_rate)
    return TranscriptSegment(t_start=t_start, t_end=t_end, text=f"utterance-{ordinal}")
