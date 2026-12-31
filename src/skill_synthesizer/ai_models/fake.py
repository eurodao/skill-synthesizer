from __future__ import annotations

from .errors import StructuredOutputError
from .model_call_types import Frame, InferResult, VideoClip
from .model_provider import ModelProvider


class FakeProvider(ModelProvider):
    """Deterministic simulated backend."""

    supports_video: bool = True
    supports_image_frames: bool = True

    def __init__(self, model: str = "fake-model", *, backend: str = "fake") -> None:
        self.model = model
        self.backend = backend

    def infer(
        self,
        prompt: str,
        *,
        frames: list[Frame] | None = None,
        video: VideoClip | None = None,
    ) -> InferResult:
        n_frames = len(frames) if frames else 0
        head = (prompt or "").strip().splitlines()[0][:96] if prompt else ""
        text = f"[fake:{self.model}] {head}".strip()
        if not head:
            text = f"[fake:{self.model}] ok"
        raw: dict[str, object] = {
            "fake": True,
            "n_frames": n_frames,
            "has_audio": False,
            "has_traj_ctx": False,
        }
        if video is not None:
            raw["video"] = {"uri": video.uri, "t_start": video.t_start, "t_end": video.t_end}
        return InferResult(
            text=text,
            model=self.model,
            backend=self.backend,
            raw=raw,
        )

    def generate_structured(
        self, schema: dict[str, object], inputs: dict[str, object]
    ) -> dict[str, object]:
        if schema.get("required") == ["detections"]:
            return {"detections": []}
        raise StructuredOutputError("The simulated backend has no response for this schema")
