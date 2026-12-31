from __future__ import annotations

from dataclasses import dataclass

from skill_synthesizer.ai_models.call_ai_model import provider_for
from skill_synthesizer.ai_models.errors import SettingsError
from skill_synthesizer.ai_models.model_call_types import STAGE_ROLES
from skill_synthesizer.ai_models.model_settings import DeploymentSettings, ModelSettings, ServiceSettings
from skill_synthesizer.synthesis_error import SynthesisError

from .clip_cutter import ClipCutter, FakeClipCutter, FfmpegClipCutter
from .object_tracker import FakeObjectDetector, ObjectDetector, Sam3Detector
from .pose_tracker import FakePoseTracker, PoseServiceTracker, PoseTracker
from .track_human_hands import FakeHandTracker, HandServiceTracker, HandTracker
from .transcribe_speech import AudioTranscriber, FakeAudioTranscriber, WhisperTranscriber
from .vlm_detector import VlmObjectDetector


@dataclass(frozen=True)
class DemoUnderstandingClients:
    """Object, speech, pose, and hand clients, plus a video clip cutter."""

    detector: ObjectDetector
    transcriber: AudioTranscriber
    pose_tracker: PoseTracker
    hand_tracker: HandTracker
    clip_cutter: ClipCutter


def check_synthesis_services(settings: DeploymentSettings, *, allow_fake: bool = False) -> None:
    """Check all eligible backends before running synthesis."""
    if allow_fake:
        return
    backends = [settings.backends[name] for name in settings.tiers]
    required = {"sam3", "whisper", "pose", "hand"}
    if any(backend.video for backend in backends):
        required.add("clip")
    missing = required - settings.services.keys()
    simulated = required.intersection(
        name for name, service in settings.services.items() if service.type == "fake"
    )
    problems = []
    if missing:
        problems.append("Missing demo understanding services: " + ", ".join(sorted(missing)))
    if simulated:
        problems.append("Simulated demo understanding services: " + ", ".join(sorted(simulated)))
    if backends[0].type == "fake":
        problems.append("The model backend is simulated")
    if problems:
        raise SynthesisError(
            "ai_model_unavailable",
            ". ".join(problems) + ". To permit simulation, set allow_fake (--allow-fake in the CLI).",
        )


def build_demo_understanding_clients(
    settings: ModelSettings, *, video_source: str | None = None,
) -> DemoUnderstandingClients:
    """Build the configured clients. Omitted services use simulators when the caller permits them."""
    services: dict[str, ServiceSettings] = dict(getattr(settings, "services", None) or {})
    return DemoUnderstandingClients(
        detector=_build_detector(services.get("sam3"), settings=settings),
        transcriber=_build_transcriber(services.get("whisper")),
        pose_tracker=_build_pose(services.get("pose")),
        hand_tracker=_build_hand(services.get("hand")),
        clip_cutter=_build_clip(services.get("clip"), source=video_source),
    )


def service_kinds_from_clients(clients: DemoUnderstandingClients) -> dict[str, str]:
    """Report the types of the instantiated services for diagnostics."""
    if isinstance(clients.detector, FakeObjectDetector):
        sam3_kind = "fake"
    elif isinstance(clients.detector, VlmObjectDetector):
        sam3_kind = "vlm"
    else:
        sam3_kind = "http"
    return {
        "sam3": sam3_kind,
        "whisper": (
            "fake" if isinstance(clients.transcriber, FakeAudioTranscriber) else "http"
        ),
        "pose": "fake" if isinstance(clients.pose_tracker, FakePoseTracker) else "http",
        "hand": "fake" if isinstance(clients.hand_tracker, FakeHandTracker) else "http",
        "clip": "fake" if isinstance(clients.clip_cutter, FakeClipCutter) else "ffmpeg",
    }


def _require_http_endpoint(name: str, svc: ServiceSettings) -> str:
    """Require an endpoint for an HTTP service."""
    if not svc.endpoint:
        raise SettingsError(f"Demo understanding service {name!r} has type=http and requires an endpoint")
    return svc.endpoint


def _reject_unknown(name: str, svc: ServiceSettings, *, allowed: tuple[str, ...]) -> None:
    if svc.type not in allowed:
        raise SettingsError(
            f"Demo understanding service {name!r} has unsupported type {svc.type!r}. Choose from {list(allowed)}"
        )


def _build_detector(
    svc: ServiceSettings | None,
    *,
    settings: ModelSettings,
) -> ObjectDetector:
    if svc is None or svc.type == "fake":
        return FakeObjectDetector()
    _reject_unknown("sam3", svc, allowed=("fake", "http", "vlm"))
    if svc.type == "vlm":
        provider = provider_for(settings, stage="perceive", role=STAGE_ROLES["perceive"])
        # Require image parts in structured calls so frames cannot become text.
        if not getattr(provider, "supports_image_frames", False):
            cls_name = type(provider).__name__
            raise SettingsError(
                f"sam3 with type=vlm requires a backend that accepts frames in structured requests. "
                f"{cls_name} does not accept them. "
                "Use an OpenAI-compatible vision backend, type=http for SAM 3, or type=fake for tests"
            )
        return VlmObjectDetector(provider, model=svc.model, max_frames=settings.perceive.max_frames)
    return Sam3Detector(
        endpoint=_require_http_endpoint("sam3", svc),
        model=svc.model or None,
        api_key_env=svc.api_key_env,
        timeout=svc.timeout,
    )


def _build_transcriber(svc: ServiceSettings | None) -> AudioTranscriber:
    if svc is None or svc.type == "fake":
        return FakeAudioTranscriber()
    _reject_unknown("whisper", svc, allowed=("fake", "http"))
    return WhisperTranscriber(
        endpoint=_require_http_endpoint("whisper", svc),
        model=svc.model or None,
        api_key_env=svc.api_key_env,
        timeout=svc.timeout,
    )


def _build_pose(svc: ServiceSettings | None) -> PoseTracker:
    if svc is None or svc.type == "fake":
        return FakePoseTracker()
    _reject_unknown("pose", svc, allowed=("fake", "http"))
    return PoseServiceTracker(
        endpoint=_require_http_endpoint("pose", svc),
        model=svc.model,
        api_key_env=svc.api_key_env,
        timeout=svc.timeout,
    )


def _build_hand(svc: ServiceSettings | None) -> HandTracker:
    if svc is None or svc.type == "fake":
        return FakeHandTracker()
    _reject_unknown("hand", svc, allowed=("fake", "http"))
    return HandServiceTracker(
        endpoint=_require_http_endpoint("hand", svc),
        model=svc.model,
        api_key_env=svc.api_key_env,
        timeout=svc.timeout,
    )


def _build_clip(svc: ServiceSettings | None, *, source: str | None) -> ClipCutter:
    if svc is None or svc.type == "fake":
        return FakeClipCutter()
    _reject_unknown("clip", svc, allowed=("fake", "ffmpeg"))
    return FfmpegClipCutter(out_dir=svc.out_dir or ".", source=source)
