from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict
from skill_format.skill_data import StepDescription
from skill_recorder.demo_format.learning_modes import LearningMode

from skill_synthesizer.segmenter.pose_tracker import PoseFrame

from .perception import Keyframe, ObjectTrack
from .step_parts import TimeRange
from .synced_demo import Timeline

# Speech boundaries can be recovered from transcript timestamps.
BoundarySource = Literal["hand_activity"]


class TranscriptLine(BaseModel):
    """A transcript utterance with an evidence ID that steps can reference."""

    model_config = ConfigDict(frozen=True)

    id: str
    t_start: float
    t_end: float
    text: str


class BoundaryEvidence(BaseModel):
    """A candidate transition time and its source, such as a pause in hand motion."""

    model_config = ConfigDict(frozen=True)

    t_rel: float
    source: BoundarySource


class VideoDynamicsClip(BaseModel):
    """A video clip reference and optional motion description for a candidate time range."""

    model_config = ConfigDict(frozen=True)

    time_range: TimeRange
    clip_uri: str
    description: StepDescription | None = None


class PerceptionEvidence(BaseModel):
    model_config = ConfigDict(frozen=True)

    evidence_version: Literal["0.1"] = "0.1"

    demo_id: str
    learning_mode: LearningMode
    timeline: Timeline

    transcript: tuple[TranscriptLine, ...] = ()

    objects: tuple[ObjectTrack, ...] = ()
    keyframes: tuple[Keyframe, ...] = ()

    # Video evidence is absent when the model cannot accept clips.
    video_dynamics: tuple[VideoDynamicsClip, ...] | None = None

    boundary_evidence: tuple[BoundaryEvidence, ...] = ()
    pose_keypoints: tuple[PoseFrame, ...] = ()
