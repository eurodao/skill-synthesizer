from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import logging
import math
import os
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import unquote, urlparse

import numpy as np
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("demo_understanding")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
DEFAULT_WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "auto")  # auto|cuda|cpu
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE_TYPE", "default")  # default|int8|float16|...
_vad_filter = os.environ.get("WHISPER_VAD_FILTER", "1")
if _vad_filter not in ("0", "1"):
    raise ValueError(f"WHISPER_VAD_FILTER must be '0' or '1', got {_vad_filter!r}")
WHISPER_VAD_FILTER = _vad_filter == "1"
# DEMO_UNDERSTANDING_MEDIA_ROOT: when set, every frame URI must resolve under this directory
# (realpath prefix). Unset = unrestricted local paths (dev mode only).

# Client-expected pose keypoint names (pose_tracker.POSE_KEYPOINT_NAMES) → MediaPipe index.
POSE_NAME_TO_IDX: dict[str, int] = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
}

# Client-expected hand names → MediaPipe hand landmark index.
HAND_NAME_TO_IDX: dict[str, int] = {
    "wrist": 0,
    "thumb_tip": 4,
    "index_tip": 8,  # index_finger_tip
    "middle_tip": 12,  # middle_finger_tip
    "ring_tip": 16,  # ring_finger_tip
    "pinky_tip": 20,
}

app = FastAPI(title="demo-understanding-services", version="0.1.0")


@app.on_event("startup")
async def _startup_media_root_notice() -> None:
    if _media_root() is None:
        logger.warning(
            "DEMO_UNDERSTANDING_MEDIA_ROOT unset; frame URIs unrestricted (local dev mode). "
            "Set DEMO_UNDERSTANDING_MEDIA_ROOT to confine readable paths."
        )
    else:
        logger.info("DEMO_UNDERSTANDING_MEDIA_ROOT=%s", _media_root())


_whisper_lock = threading.Lock()
_pose_lock = threading.Lock()
_hand_lock = threading.Lock()
class Segment(Protocol):
    start: float
    end: float
    text: str


class Whisper(Protocol):
    _demo_understanding_identity: dict[str, str]

    def transcribe(
        self, audio: np.ndarray, *, language: str | None, word_timestamps: bool, vad_filter: bool
    ) -> tuple[Iterable[Segment], object]: ...


class Landmark(Protocol):
    x: float
    y: float


class Category(Protocol):
    category_name: str


class PoseResult(Protocol):
    pose_landmarks: Sequence[Sequence[Landmark]]


class HandResult(Protocol):
    hand_landmarks: Sequence[Sequence[Landmark]]
    handedness: Sequence[Sequence[Category]]


class Detector[Result](Protocol):
    def detect(self, image: object) -> Result: ...


_whisper_models: dict[str, Whisper] = {}
_pose_landmarker: Detector[PoseResult] | None = None
_hand_landmarker: Detector[HandResult] | None = None
_asset_lock = threading.Lock()
_asset_identities: dict[str, dict[str, object]] = {}


def _asset_identity(name: str) -> dict[str, object]:
    with _asset_lock:
        if name not in _asset_identities:
            asset = "pose_landmarker_lite.task" if name == "pose" else "hand_landmarker.task"
            path = (MODELS_DIR / asset).resolve()
            present = path.is_file()
            digest = None
            size = None
            if present:
                try:
                    with path.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                        size = stream.tell()
                except OSError:
                    present = path.is_file()
            _asset_identities[name] = {
                "kind": f"mediapipe_{name}_landmarker", "asset": asset, "path": str(path),
                "sha256": digest, "bytes": size, "present": present,
            }
        return dict(_asset_identities[name])


def _track_identity(name: str) -> dict[str, object]:
    identity = _asset_identity(name)
    return {key: identity[key] for key in ("kind", "asset", "sha256")}


def _library_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@app.get("/models")
async def models() -> dict[str, object]:
    pose = {**_asset_identity("pose"), "loaded": _pose_landmarker is not None}
    hand = {
        **_asset_identity("hand"), "loaded": _hand_landmarker is not None,
        "mirrored": _demo_understanding_mirrored(),
    }
    with _whisper_lock:
        loaded = [dict(model._demo_understanding_identity) for model in _whisper_models.values()]
    return {
        "schema_version": "0.1", "service": "demo-understanding-services",
        "service_version": app.version,
        "libraries": {
            name: _library_version(name)
            for name in ("mediapipe", "faster_whisper", "ctranslate2")
        },
        "models": {
            "pose": pose, "hand": hand,
            "whisper": {
                "kind": "faster_whisper", "default_model": DEFAULT_WHISPER_MODEL,
                "vad_filter": WHISPER_VAD_FILTER,
                "loaded": loaded,
            },
        },
    }


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
class FrameIn(BaseModel):
    """Frame request format for the standalone HTTP service."""

    uri: str
    frame_idx: int
    t_rel: float


class TrackRequest(BaseModel):
    model: str = "default"
    frames: list[FrameIn] = Field(default_factory=list)


def _err(status: int, code: str, detail: str, **extra: object) -> JSONResponse:
    """Stable JSON error body (non-2xx). Client maps to InferenceError via raise_for_status."""
    body: dict[str, object] = {"error": code, "detail": detail}
    body.update(extra)
    return JSONResponse(status_code=status, content=body)


class FrameUriError(Exception):
    """Stable frame-URI failure: maps to non-2xx JSON via _err."""

    def __init__(self, code: str, detail: str, **extra: object) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.extra = extra


def _media_root() -> Path | None:
    """Resolved DEMO_UNDERSTANDING_MEDIA_ROOT, or None when unset (dev unrestricted mode)."""
    raw = os.environ.get("DEMO_UNDERSTANDING_MEDIA_ROOT", "").strip()
    if not raw:
        return None
    try:
        return Path(raw).expanduser().resolve(strict=False)
    except OSError:
        return Path(raw).expanduser()


def _is_under_root(path: Path, root: Path) -> bool:
    """True iff path is root or a descendant (realpath prefix; blocks ../ escape)."""
    try:
        path_r = path.resolve(strict=False)
        root_r = root.resolve(strict=False)
    except OSError:
        return False
    try:
        path_r.relative_to(root_r)
        return True
    except ValueError:
        return False


def resolve_local_uri(uri: str) -> Path:
    """Resolve local path or file:// URI under optional DEMO_UNDERSTANDING_MEDIA_ROOT.

    Raises FrameUriError on missing/unreachable file or root escape.
    """
    if not uri or not isinstance(uri, str):
        raise FrameUriError(
            "frame_uri_unreachable",
            "only local path or file:// URI supported; file missing or unreachable",
            uri=uri,
        )
    raw = uri.strip()
    if raw.startswith("file:"):
        parsed = urlparse(raw)
        # file:///abs/path → path=/abs/path; file://localhost/abs → path=/abs
        path_str = unquote(parsed.path or "")
        if parsed.netloc and parsed.netloc not in ("", "localhost", "127.0.0.1"):
            # Non-local host — not supported this milestone
            raise FrameUriError(
                "frame_uri_unreachable",
                "only local path or file:// URI supported; file missing or unreachable",
                uri=uri,
            )
        path = Path(path_str)
    else:
        path = Path(raw)
    try:
        path = path.expanduser().resolve(strict=False)
    except OSError as exc:
        raise FrameUriError(
            "frame_uri_unreachable",
            "only local path or file:// URI supported; file missing or unreachable",
            uri=uri,
        ) from exc

    root = _media_root()
    if root is not None and not _is_under_root(path, root):
        raise FrameUriError(
            "frame_uri_outside_root",
            "frame URI resolves outside DEMO_UNDERSTANDING_MEDIA_ROOT",
            uri=uri,
            media_root=str(root),
        )

    if not path.is_file():
        raise FrameUriError(
            "frame_uri_unreachable",
            "only local path or file:// URI supported; file missing or unreachable",
            uri=uri,
        )
    return path


def _clip01(v: float) -> float:
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return float(v)


# --------------------------------------------------------------------------- #
# Whisper
# --------------------------------------------------------------------------- #
# Shared libs CTranslate2 needs on CUDA, with the nvidia wheel package that ships each.
CUDA_LIBS: tuple[tuple[str, str], ...] = (
    ("libcublas.so.12", "nvidia.cublas.lib"),
    ("libcudnn_ops.so.9", "nvidia.cudnn.lib"),
)


def _cuda_library_loadable(soname: str, wheel_module: str) -> bool:
    """True if this process can dlopen the library, by soname or from the nvidia wheel dir."""
    import ctypes

    try:
        ctypes.CDLL(soname)
        return True
    except OSError:
        pass
    # Also probe the wheel location under this venv (not on LD_LIBRARY_PATH outside run.sh)
    try:
        module = importlib.import_module(wheel_module)

        for lib_dir in module.__path__:
            library = Path(lib_dir).resolve() / soname
            if library.is_file():
                try:
                    ctypes.CDLL(str(library))
                    return True
                except OSError:
                    continue
    except (ImportError, OSError):
        pass
    return False


def _missing_cuda_libs() -> list[str]:
    """Sonames CTranslate2 needs on CUDA that this process cannot load."""
    return [
        soname for soname, wheel_module in CUDA_LIBS
        if not _cuda_library_loadable(soname, wheel_module)
    ]


def _pick_whisper_device() -> tuple[str, str]:
    """Return (device, compute_type). CUDA needs every lib in CUDA_LIBS loadable here."""
    device = WHISPER_DEVICE
    compute = WHISPER_COMPUTE
    if device == "auto":
        try:
            import ctranslate2

            has_gpu = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            has_gpu = False
        device = "cpu"
        if has_gpu:
            missing = _missing_cuda_libs()
            if missing:
                logger.warning(
                    "CUDA device present but %s not loadable (LD_LIBRARY_PATH lacks the nvidia "
                    "wheel libs — run.sh beside this file adds them); using CPU whisper",
                    ", ".join(missing),
                )
            else:
                device = "cuda"
    elif device == "cuda":
        missing = _missing_cuda_libs()
        if missing:
            logger.warning(
                "WHISPER_DEVICE=cuda but %s not loadable; the CUDA load will fail at runtime "
                "(start via run.sh beside this file to get LD_LIBRARY_PATH)",
                ", ".join(missing),
            )
    if compute == "default":
        compute = "int8" if device in ("cuda", "cpu") else "float16"
    return device, compute


def get_whisper(model_name: str) -> Whisper:
    key = model_name or DEFAULT_WHISPER_MODEL
    with _whisper_lock:
        if key in _whisper_models:
            return _whisper_models[key]
        from faster_whisper import WhisperModel

        device, compute = _pick_whisper_device()
        logger.info("Loading faster-whisper model=%s device=%s compute=%s", key, device, compute)
        try:
            m: Whisper = WhisperModel(key, device=device, compute_type=compute)
        except Exception as exc:  # fall back to CPU int8
            logger.warning("Whisper load failed (%s); falling back to cpu/int8: %s", device, exc)
            device, compute = "cpu", "int8"
            m = WhisperModel(key, device=device, compute_type=compute)
        _remember_whisper(m, key, device, compute)
        _whisper_models[key] = m
        return m


def _remember_whisper(model: Whisper, name: str, device: str, compute: str) -> None:
    runtime = getattr(model, "model", None)
    model._demo_understanding_identity = {
        "name": name,
        "device": getattr(runtime, "device", device),
        "compute_type": getattr(runtime, "compute_type", compute),
    }


def _transcribe_segments(wmodel: Whisper, audio: np.ndarray) -> list[dict[str, object]]:
    segments_iter, _info = wmodel.transcribe(
        audio, language=None, word_timestamps=False, vad_filter=WHISPER_VAD_FILTER
    )
    return [
        {"start": float(s.start), "end": float(s.end), "text": (s.text or "").strip()}
        for s in segments_iter
    ]


def _transcribe_with_fallback(
    model_name: str, audio: np.ndarray
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Transcribe; if CUDA runtime fails mid-flight, reload on CPU and retry once."""
    wmodel = get_whisper(model_name)
    try:
        segments = _transcribe_segments(wmodel, audio)
    except RuntimeError as exc:
        msg = str(exc).lower()
        if not any(token in msg for token in ("cublas", "cudnn", "cuda")):
            raise
        logger.warning("Whisper CUDA runtime error; reloading on CPU: %s", exc)
        with _whisper_lock:
            from faster_whisper import WhisperModel

            key = model_name or DEFAULT_WHISPER_MODEL
            m = WhisperModel(key, device="cpu", compute_type="int8")
            _remember_whisper(m, key, "cpu", "int8")
            _whisper_models[key] = m
            wmodel = m
        segments = _transcribe_segments(wmodel, audio)
    return segments, {
        "kind": "faster_whisper", **wmodel._demo_understanding_identity,
        "vad_filter": WHISPER_VAD_FILTER,
    }


def pcm_to_float32(
    pcm: bytes, *, sample_rate: int, channels: int, encoding: str
) -> tuple[np.ndarray, int]:
    """Decode raw PCM to mono float32 waveform; resample to 16 kHz if needed.

    Returns (audio_f32_mono, out_sample_rate). Empty input → empty array at 16 kHz.
    """
    enc = (encoding or "pcm_s16le").lower()
    if enc not in ("pcm_s16le", "s16le", "pcm_s16", "linear16"):
        raise ValueError(f"unsupported encoding: {encoding!r} (only pcm_s16le)")
    if sample_rate <= 0:
        raise ValueError(f"invalid sample_rate: {sample_rate}")
    ch = max(1, int(channels) if channels else 1)
    if not pcm:
        return np.zeros(0, dtype=np.float32), 16000

    # Drop trailing odd byte so int16 view is safe
    if len(pcm) % 2 == 1:
        pcm = pcm[:-1]
    samples = np.frombuffer(pcm, dtype="<i2")  # little-endian int16
    if ch > 1:
        if samples.size % ch != 0:
            samples = samples[: samples.size - (samples.size % ch)]
        samples = samples.reshape(-1, ch).mean(axis=1).astype(np.float64)
    else:
        samples = samples.astype(np.float64)

    audio = (samples / 32768.0).astype(np.float32)

    target_sr = 16000
    if sample_rate != target_sr and audio.size > 0:
        # Polyphase resample with built-in anti-alias lowpass (avoids imaging/aliasing).
        from scipy.signal import resample_poly

        g = math.gcd(int(sample_rate), int(target_sr))
        up = int(target_sr) // g
        down = int(sample_rate) // g
        audio = resample_poly(audio, up, down).astype(np.float32)
        return audio, target_sr
    return audio, int(sample_rate)


@app.post("/whisper/transcribe", response_model=None)
async def whisper_transcribe(
    request: Request,
    sample_rate: int = Query(16000),
    channels: int = Query(1),
    encoding: str = Query("pcm_s16le"),
    model: str = Query(DEFAULT_WHISPER_MODEL),
) -> object:
    pcm = await request.body()
    try:
        audio, _sr = pcm_to_float32(
            pcm, sample_rate=sample_rate, channels=channels, encoding=encoding
        )
    except ValueError as exc:
        return _err(400, "invalid_audio_params", str(exc))

    if audio.size == 0:
        return {
            "segments": [],
            "model_identity": {
                "kind": "faster_whisper", "name": model or DEFAULT_WHISPER_MODEL,
                "device": None, "compute_type": None,
                "vad_filter": WHISPER_VAD_FILTER,
            },
        }

    try:
        segments, identity = _transcribe_with_fallback(model, audio)
    except Exception as exc:
        logger.exception("whisper transcribe failed")
        return _err(500, "transcribe_failed", str(exc))
    return {"segments": segments, "model_identity": identity}


# --------------------------------------------------------------------------- #
# MediaPipe pose / hand
# --------------------------------------------------------------------------- #
def _ensure_pose() -> Detector[PoseResult]:
    global _pose_landmarker
    with _pose_lock:
        if _pose_landmarker is not None:
            return _pose_landmarker
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_path = MODELS_DIR / "pose_landmarker_lite.task"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"pose model missing: {model_path} (run run.sh beside this file to download)"
            )
        base = mp_python.BaseOptions(model_asset_path=str(model_path))
        opts = vision.PoseLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
        )
        _pose_landmarker = vision.PoseLandmarker.create_from_options(opts)
        return _pose_landmarker


def _ensure_hand() -> Detector[HandResult]:
    global _hand_landmarker
    with _hand_lock:
        if _hand_landmarker is not None:
            return _hand_landmarker
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_path = MODELS_DIR / "hand_landmarker.task"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"hand model missing: {model_path} (run run.sh beside this file to download)"
            )
        base = mp_python.BaseOptions(model_asset_path=str(model_path))
        opts = vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
        )
        _hand_landmarker = vision.HandLandmarker.create_from_options(opts)
        return _hand_landmarker


def _load_mp_image(path: Path) -> object:
    import mediapipe as mp

    return mp.Image.create_from_file(str(path))


def _landmark_confidence(lm: object) -> float:
    vis = float(getattr(lm, "visibility", 0.0) or 0.0)
    pres = float(getattr(lm, "presence", 0.0) or 0.0)
    conf = max(vis, pres)
    if conf <= 0.0:
        # Some packs leave visibility/presence unset; treat observed landmark as present.
        conf = 1.0
    return _clip01(conf)


def _pose_keypoints_from_result(result: PoseResult) -> list[dict[str, object]]:
    if not result.pose_landmarks:
        return []
    landmarks = result.pose_landmarks[0]
    out: list[dict[str, object]] = []
    for name, idx in POSE_NAME_TO_IDX.items():
        if idx >= len(landmarks):
            continue
        lm = landmarks[idx]
        out.append(
            {
                "name": name,
                "x": _clip01(float(lm.x)),
                "y": _clip01(float(lm.y)),
                "confidence": _landmark_confidence(lm),
            }
        )
    return out


def _demo_understanding_mirrored() -> bool:
    """True when camera is selfie/mirror view (DEMO_UNDERSTANDING_MIRRORED=1). Default 0."""
    return os.environ.get("DEMO_UNDERSTANDING_MIRRORED", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def map_hand_side(
    label: str, *, mirrored: bool
) -> Literal["left", "right"] | None:
    """Map MediaPipe handedness label to world-space side.

    MediaPipe Hand Landmarker reports handedness in a *selfie-view* (mirrored)
    convention: labels match what a user sees in a front camera mirror. For a
    fixed non-mirrored camera (our default, DEMO_UNDERSTANDING_MIRRORED=0), left/right
    must be swapped so ``side`` matches the subject's anatomical side.
    """
    side = (label or "").strip().lower()
    if side not in ("left", "right"):
        return None
    if mirrored:
        return "left" if side == "left" else "right"
    return "right" if side == "left" else "left"


def _hand_side(
    handedness_list: Sequence[Sequence[Category]], hand_i: int
) -> Literal["left", "right"] | None:
    try:
        cats = handedness_list[hand_i]
        # Category list; first is top score
        label = str(cats[0].category_name).strip().lower()
    except Exception:
        return None
    return map_hand_side(label, mirrored=_demo_understanding_mirrored())


def _hand_keypoints_from_landmarks(landmarks: Sequence[Landmark]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for name, idx in HAND_NAME_TO_IDX.items():
        if idx >= len(landmarks):
            continue
        lm = landmarks[idx]
        out.append(
            {
                "name": name,
                "x": _clip01(float(lm.x)),
                "y": _clip01(float(lm.y)),
                "confidence": _landmark_confidence(lm),
            }
        )
    return out


@app.post("/pose/track", response_model=None)
async def pose_track(body: TrackRequest) -> object:
    try:
        landmarker = _ensure_pose()
    except Exception as exc:
        return _err(503, "pose_model_unavailable", str(exc))

    out_frames: list[dict[str, object]] = []
    for fr in body.frames:
        try:
            path = resolve_local_uri(fr.uri)
        except FrameUriError as exc:
            return _err(400, exc.code, exc.detail, frame_idx=fr.frame_idx, **exc.extra)
        try:
            image = _load_mp_image(path)
            result = landmarker.detect(image)
            kps = _pose_keypoints_from_result(result)
        except Exception as exc:
            logger.exception("pose detect failed frame_idx=%s", fr.frame_idx)
            return _err(
                500,
                "pose_detect_failed",
                str(exc),
                uri=fr.uri,
                frame_idx=fr.frame_idx,
            )
        out_frames.append(
            {
                "frame_idx": int(fr.frame_idx),
                "t_rel": float(fr.t_rel),
                "keypoints": kps,  # empty when no person — keep frame alignment
            }
        )
    return {"frames": out_frames, "model_identity": _track_identity("pose")}


@app.post("/hand/track", response_model=None)
async def hand_track(body: TrackRequest) -> object:
    try:
        landmarker = _ensure_hand()
    except Exception as exc:
        return _err(503, "hand_model_unavailable", str(exc))

    out_frames: list[dict[str, object]] = []
    for fr in body.frames:
        try:
            path = resolve_local_uri(fr.uri)
        except FrameUriError as exc:
            return _err(400, exc.code, exc.detail, frame_idx=fr.frame_idx, **exc.extra)
        try:
            image = _load_mp_image(path)
            result = landmarker.detect(image)
            hands: list[dict[str, object]] = []
            if result.hand_landmarks:
                for i, lms in enumerate(result.hand_landmarks):
                    side = _hand_side(result.handedness, i) if result.handedness else None
                    if side is None:
                        # Fallback by x position if handedness missing
                        xs = [float(lm.x) for lm in lms]
                        side = "left" if (sum(xs) / max(len(xs), 1)) < 0.5 else "right"
                    hands.append(
                        {
                            "side": side,
                            "keypoints": _hand_keypoints_from_landmarks(lms),
                        }
                    )
        except Exception as exc:
            logger.exception("hand detect failed frame_idx=%s", fr.frame_idx)
            return _err(
                500,
                "hand_detect_failed",
                str(exc),
                uri=fr.uri,
                frame_idx=fr.frame_idx,
            )
        out_frames.append(
            {
                "frame_idx": int(fr.frame_idx),
                "t_rel": float(fr.t_rel),
                "hands": hands,
            }
        )
    return {"frames": out_frames, "model_identity": _track_identity("hand")}
