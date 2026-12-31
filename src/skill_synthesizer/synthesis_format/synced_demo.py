from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict
from skill_format.skill_data import ClockSync
from skill_recorder.demo_format.demo_manifest import BoardStatus, Frames
from skill_recorder.demo_format.learning_modes import LearningMode

from skill_synthesizer.ai_models.model_call_types import Frame


class AudioChunk(BaseModel):
    """Timestamped audio samples. The track defines the encoding and sample rate."""

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    t_rel: float
    n_samples: int
    data: bytes


class AudioTrack(BaseModel):
    """Audio sampling metadata and original audio chunks aligned to the demonstration timeline."""

    sample_rate_hz: int
    channels: int = 1
    encoding: str = "pcm_s16le"
    chunks: list[AudioChunk]


class TrajectorySamples(BaseModel):
    """Trajectory times and parallel arrays of samples."""

    t_rel: list[float]
    q: list[list[float]] | None = None
    qdot: list[list[float]] | None = None
    ee_pose: list[list[float]] | None = None
    wrench: list[list[float]] | None = None
    gripper: list[float] | None = None


class Timeline(BaseModel):
    """Start, end, duration, and sample rate of the shared timeline."""

    sync_rate_hz: float
    t_start: float
    t_end: float
    duration_s: float


class DemoProvenance(BaseModel):
    """Recording provenance with task and board details used during synthesis."""

    demo_id: str
    learning_mode: LearningMode
    demo_origin: Literal["recorded", "procedural"]
    bag_path: str
    bag_uri: str | None = None
    recorder: str
    recorder_version: str | None = None
    recorded_at: str | None = None
    operator_id: str | None = None
    topics: list[str] = []
    frames: Frames = {}
    clock: ClockSync = {}
    task_hint: str | None = None
    task_class: str | None = None
    board_brand: str | None = None
    board_model: str | None = None
    product_model_id: str | None = None
    board_status: BoardStatus | None = None


class SyncedDemo(BaseModel):
    synced_demo_version: Literal["0.1"] = "0.1"
    timeline: Timeline
    video: list[Frame]
    # Video-only demonstrations have no robot trajectory.
    trajectory: TrajectorySamples | None = None
    signals_index: list[str] = []
    # Every synchronized demonstration includes an audio track.

    audio: AudioTrack
    provenance: DemoProvenance
    warnings: list[str] = []
