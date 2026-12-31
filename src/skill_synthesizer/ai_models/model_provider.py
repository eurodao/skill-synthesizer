from __future__ import annotations

from abc import ABC, abstractmethod

from .model_call_types import Frame, InferResult, VideoClip


class ModelProvider(ABC):
    """Interface for inference backends."""

    max_frames: int
    backend: str = "abstract"
    model: str = "abstract"
    # Whether this backend accepts video input.
    supports_video: bool = False
    # Whether structured requests can send frames as image parts.
    supports_image_frames: bool = False

    @abstractmethod
    def infer(
        self,
        prompt: str,
        *,
        frames: list[Frame] | None = None,
        video: VideoClip | None = None,
    ) -> InferResult:
        """Run one inference request and return the text with provenance."""
        raise NotImplementedError

    @abstractmethod
    def generate_structured(
        self, schema: dict[str, object], inputs: dict[str, object]
    ) -> dict[str, object]:
        """Generate a dictionary that conforms to the schema, using inputs as context."""
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"{type(self).__name__}(backend={self.backend!r}, model={self.model!r})"
