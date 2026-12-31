"""Read the skill row of the model policy."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .errors import SettingsError

MISSING_POLICY = "Model policy required. Pass --model-policy"


def validate_external_models(
    backend: str, models: Sequence[object], external_models: Sequence[str],
) -> None:
    for model in models:
        if model not in external_models:
            raise ValueError(f"Backend {backend!r} uses model {model!r}, which is absent from external_models")


class ModelPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    tiers: list[str] = Field(min_length=1)
    external_models: list[str]

    @field_validator("tiers")
    @classmethod
    def _distinct_names(cls, names: list[str]) -> list[str]:
        if any(not name for name in names) or len(names) != len(set(names)):
            raise ValueError("tiers requires a nonempty list of unique backend names")
        return names

    @classmethod
    def read(cls, path: str | Path) -> ModelPolicy:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SettingsError(f"Cannot read --model-policy file {path} ({type(exc).__name__})") from None
        if (
            not isinstance(data, dict) or data.keys() != {"schema_version", "packages"}
            or data["schema_version"] != "1.0" or not isinstance(data["packages"], dict)
        ):
            raise SettingsError("--model-policy requires schema_version 1.0 and a packages object")
        packages = data["packages"]
        if "skill" not in packages:
            raise SettingsError("--model-policy is missing packages.skill")
        try:
            return cls.model_validate(packages["skill"])
        except ValidationError as exc:
            fields = ", ".join(
                ".".join(map(str, err["loc"])) or "packages.skill"
                for err in exc.errors(include_input=False)
            )
            raise SettingsError(
                f"Missing or invalid fields in packages.skill in --model-policy: {fields}"
            ) from None
