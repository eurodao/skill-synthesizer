from __future__ import annotations


class ModelProviderError(Exception):
    """Base error for model providers."""


class SettingsError(ModelProviderError):
    """Model settings are invalid or inconsistent."""


class BackendNotAvailable(ModelProviderError):
    """A configured dependency or credential is unavailable."""


class TLSConfigurationError(BackendNotAvailable):
    """The configured certificate file or directory cannot be used."""


class InferenceError(ModelProviderError):
    """The inference request failed or the response was unusable."""


class OutputTruncatedError(InferenceError):
    """The model stopped at its output limit, so its partial answer is unusable."""

    def __init__(self, limit: int | None, parameter: str) -> None:
        self.limit = limit
        value = limit if limit is not None else "backend default"
        super().__init__(f"Model output was truncated ({parameter}={value})")


class StructuredOutputError(ModelProviderError):
    """The model response could not be parsed or failed schema validation."""
