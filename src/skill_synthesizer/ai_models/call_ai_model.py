from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .client import ModelConnection
from .errors import SettingsError
from .fake import FakeProvider
from .model_provider import ModelProvider
from .model_settings import BackendSettings, ModelSettings, Target


def effective_model(target: Target, backend_settings: BackendSettings) -> str:
    """Return the model name for an assignment."""
    model = target.model or backend_settings.model
    if model:
        return model
    if backend_settings.type == "fake":
        return "model"
    raise SettingsError(f"Backend {target.backend!r} does not declare a model name")


def build_provider(
    target: Target, backend_settings: BackendSettings, *, external_models: Sequence[str] = (),
    api_key_file: Path | None = None,
) -> ModelProvider:
    """Build the provider for the configured backend type."""
    model = effective_model(target, backend_settings)
    if backend_settings.type == "fake":
        return FakeProvider(model=model, backend=target.backend)

    from .local import LocalProvider

    connection = ModelConnection.from_backend(
        backend_settings, models=(model,), external_models=external_models, api_key_file=api_key_file,
        backend_name=target.backend,
    )

    return LocalProvider(
        model=model,
        backend=target.backend,
        structured_outputs=backend_settings.structured_outputs,
        reasoning_effort=backend_settings.reasoning_effort,
        connection=connection,
        supports_video=backend_settings.video,
        max_tokens=backend_settings.max_tokens,
        max_tokens_param=backend_settings.max_tokens_param,
        schema_dialect=backend_settings.schema_dialect,
    )


def provider_for(
    settings: ModelSettings,
    *,
    stage: str | None = None,
    role: str | None = None,
) -> ModelProvider:
    """Resolve the model assignment and construct its provider."""
    target, backend_settings = settings.resolve(stage=stage, role=role)
    provider = build_provider(
        target, backend_settings, external_models=settings.external_models, api_key_file=settings.api_key_file,
    )
    if stage == "perceive":
        provider.max_frames = settings.perceive.max_frames
    if stage == "reason" and settings.reason.output_mode == "json_validated":
        from .local import LocalProvider

        if not isinstance(provider, LocalProvider):
            raise SettingsError("reason.output_mode=json_validated requires an OpenAI-compatible backend")
        provider.output_mode = settings.reason.output_mode
    return provider
