from __future__ import annotations

import struct
from pathlib import Path

from skill_format.text_translations import Language, draft_text
from skill_recorder.demo_format.demo_manifest import ManifestData, Stream

from skill_synthesizer.synthesis_format.synced_demo import SyncedDemo

from .load_demo import load_synced_demo
from .raw_samples import InMemorySampleReader, RawSample
from .sync_settings import SyncSettings
from .synthetic_frames import write_frame

SYNTHETIC_STEP_S = 2.0
_SPEECH_DURATION_S = 1.4  # The rest of each step is silent.
_VIDEO_HZ = 5.0
_SYNC_HZ = 30.0

# Use 100 ms chunks at Whisper's expected 16 kHz.
_AUDIO_SAMPLE_RATE_HZ = 16000
_AUDIO_CHUNK_S = 0.1
_AUDIO_CHANNELS = 1
_AUDIO_ENCODING = "pcm_s16le"

_TOPICS: dict[str, tuple[str, str]] = {
    "color": ("/camera/color/image_raw", "sensor_msgs/msg/Image"),
    "audio": ("/audio", "audio_common_msgs/msg/AudioStamped"),
}


def synthetic_demo_id_and_steps(task_class: str, n_steps: int, seed: int) -> tuple[str, int]:
    n_steps = max(1, int(n_steps))
    return f"synthetic-human-{task_class}-n{n_steps}-s{seed}", n_steps


def make_synthetic_human_demo(
    *,
    frames_dir: Path,
    task_class: str,
    language: Language,
    n_steps: int = 5,
    seed: int = 0,
) -> tuple[SyncedDemo, ManifestData]:
    demo_id, n_steps = synthetic_demo_id_and_steps(task_class, n_steps, seed)
    duration = n_steps * SYNTHETIC_STEP_S

    streams: dict[str, list[RawSample]] = {
        "color": _video_samples(duration, demo_id, frames_dir),
        "audio": _audio_samples(n_steps, seed),
    }
    reader = InMemorySampleReader(streams, demo_origin="procedural")

    manifest = _build_manifest(
        demo_id=demo_id,
        task_class=task_class,
        language=language,
        duration=duration,
        streams=streams,
    )

    sync_settings = SyncSettings.from_manifest(manifest, sync_rate_hz=_SYNC_HZ)
    demo = load_synced_demo(manifest=manifest, sync_settings=sync_settings, reader=reader)
    return demo, manifest


def _times(duration: float, hz: float) -> list[float]:
    """Generate sample times including both ends of the interval."""
    n = int(round(duration * hz))
    return [k / hz for k in range(n + 1)]


def _video_samples(duration: float, demo_id: str, frames_dir: Path) -> list[RawSample]:
    """Create timestamped references to fixed-camera frames."""
    out: list[RawSample] = []
    for idx, t in enumerate(_times(duration, _VIDEO_HZ)):
        path = write_frame(frames_dir, demo_id, idx, t)
        out.append(RawSample(t_rel=t, payload={"uri": str(path)}))
    return out


def _audio_chunk_samples() -> int:
    """Return the number of samples in a chunk."""
    return int(round(_AUDIO_SAMPLE_RATE_HZ * _AUDIO_CHUNK_S))


def _silence_pcm(n_samples: int) -> bytes:
    """Generate a silent chunk of zero-valued 16-bit samples."""
    return b"\x00\x00" * n_samples


def _speech_pcm(n_samples: int, seed: int, chunk_idx: int) -> bytes:
    """Generate repeatable nonzero PCM samples for tests of speech boundaries."""
    state = (2654435761 * (seed + 1) + 40503 * (chunk_idx + 1)) & 0xFFFFFFFF
    vals: list[int] = []
    for _ in range(n_samples):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        v = (state % 65535) - 32767  # Keep the sample in the signed 16-bit range.
        if v == 0:  # Reserve all-zero chunks for silence.
            v = 1
        vals.append(v)
    return struct.pack(f"<{n_samples}h", *vals)


def _audio_samples(n_steps: int, seed: int) -> list[RawSample]:
    """Generate a short burst of simulated speech followed by silence for each step."""
    chunk_n = _audio_chunk_samples()
    chunks_per_step = int(round(SYNTHETIC_STEP_S / _AUDIO_CHUNK_S))
    speech_chunks = int(round(_SPEECH_DURATION_S / _AUDIO_CHUNK_S))

    out: list[RawSample] = []
    for step in range(n_steps):
        for local in range(chunks_per_step):
            ci = step * chunks_per_step + local
            data = (
                _speech_pcm(chunk_n, seed, ci)
                if local < speech_chunks
                else _silence_pcm(chunk_n)
            )
            out.append(
                RawSample(
                    t_rel=round(ci * _AUDIO_CHUNK_S, 9),
                    payload={
                        "audio": {
                            "data": data,
                            "n_samples": chunk_n,
                            "sample_rate_hz": _AUDIO_SAMPLE_RATE_HZ,
                            "channels": _AUDIO_CHANNELS,
                            "encoding": _AUDIO_ENCODING,
                        }
                    },
                )
            )
    return out


def _build_manifest(
    *,
    demo_id: str,
    task_class: str,
    language: Language,
    duration: float,
    streams: dict[str, list[RawSample]],
) -> ManifestData:
    rate_by_role = {
        "color": _VIDEO_HZ,
        "audio": 1.0 / _AUDIO_CHUNK_S,  # Chunk rate in Hz.
    }
    stream_dicts: list[Stream] = []
    for role, (topic, msgtype) in _TOPICS.items():
        stream_dicts.append(
            {
                "role": role,
                "topic": topic,
                "type": msgtype,
                "rate_hz": rate_by_role[role],
                "count": len(streams.get(role, [])),
                "dropped": 0,
            }
        )

    return ManifestData(
        manifest_version="0.1",
        demo_id=demo_id,
        learning_mode="seedo",
        task_hint=draft_text("synthetic_hint", language, task_class=task_class),
        task_class=task_class,
        recorded_at="1970-01-01T00:00:00Z",
        operator_id="synthetic-human-operator",
        recorder={"name": "synthetic-human-recorder", "version": "0.1"},
        bag={
            # This reference refers to a synthetic demonstration.
            "storage_id": "synthetic-mp4",
            "path": f"/synthetic/{demo_id}.mp4",
            "uri": f"mp4://synthetic/{demo_id}",
            "duration_s": round(duration, 6),
        },
        clock={
            "use_sim_time": False,
            "time_authority": "header_stamp",
            "master_clock": "color",
            "sync_source": "synthetic-human",
            "max_observed_skew_ms": 5.0,
        },
        frames={"camera_optical": "camera_color_optical_frame"},
        audio={
            "type": "AudioStamped",
            "stamp_source": "capture",
            "chunk_samples": _audio_chunk_samples(),
        },
        streams=stream_dicts,
    )
