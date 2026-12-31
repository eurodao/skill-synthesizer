"""Model deployment declarations and single-backend routing for a command."""

from __future__ import annotations

import difflib
import math
import types
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal, Union, get_args, get_origin

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic.dataclasses import dataclass
from pydantic.fields import FieldInfo

from skill_synthesizer.synthesis_format.understanding import ReleaseCount

from .client import ModelConnection, is_local_http_endpoint, validate_model_endpoint
from .errors import SettingsError
from .model_call_types import Role, Stage
from .policy import MISSING_POLICY, ModelPolicy, validate_external_models

DEMO_UNDERSTANDING_SERVICE_NAMES: tuple[str, ...] = ("sam3", "whisper", "pose", "hand", "clip")


class Target(BaseModel):
    """Assignment to a specific backend and model."""

    model_config = ConfigDict(extra="forbid")

    backend: str
    model: str


_SCRIPT_KINDS = frozenset({"action", "narration"})
# Allow floating-point rounding error at adjacent script boundaries.
_SCRIPT_EDGE_TOL = 1e-9


@dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class ScriptedSegment:
    """A configured script segment before trimming and numbering."""

    start: float
    end: float
    kind: str
    action: str = ""
    object: str = ""
    what: str = ""
    release_count: ReleaseCount = None
    continues_previous: bool = False

    @model_validator(mode="after")
    def _kind_and_span(self) -> ScriptedSegment:
        if self.kind not in _SCRIPT_KINDS:
            raise ValueError(f"Segment kind must be action or narration: {self.kind!r}")
        if not (math.isfinite(self.start) and math.isfinite(self.end) and self.start < self.end):
            raise ValueError(f"Segment times must be finite and start must precede end: [{self.start}, {self.end}]")
        return self


def ordered_script(script: Sequence[ScriptedSegment]) -> tuple[ScriptedSegment, ...]:
    """Sort scripted segments by time and reject overlaps."""
    ordered = tuple(sorted(script, key=lambda seg: (seg.start, seg.end)))
    for prev, seg in zip(ordered, ordered[1:], strict=False):
        if seg.start < prev.end - _SCRIPT_EDGE_TOL:
            raise ValueError(
                f"Overlapping script segments: [{prev.start}, {prev.end}] and [{seg.start}, {seg.end}]"
            )
    return ordered


class _BackendOptions(BaseModel):
    """Connection and capability settings for a backend. The timeout is in seconds. Enable video to
    send clips. The simulated reasoning backend can replay an optional script with validated time
    intervals.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["fake", "openai"]
    api: Literal["openai_compatible"] = "openai_compatible"
    endpoint: str | None = None
    external: bool = Field(strict=True)
    api_key_env: str | None = None
    max_tokens: int | None = Field(default=None, gt=0, strict=True)
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] | None = None
    extra_headers: dict[str, str] | None = None
    schema_dialect: Literal["strict"] | None = None
    structured_outputs: bool | None = None
    # Ollama accepts "none" to disable model reasoning.
    reasoning_effort: str | None = None
    timeout: float = Field(default=60.0, gt=0)
    video: bool | None = None
    script: list[ScriptedSegment] | None = None

    @field_validator("type", mode="before")
    @classmethod
    def _known_type(cls, value: object) -> object:
        if value not in ("fake", "openai"):
            raise ValueError("Unsupported backend type. Use type: openai for compatible model services")
        return value

    @model_validator(mode="after")
    def _connection_options(self) -> _BackendOptions:
        if self.type == "fake":
            if self.external:
                raise ValueError("A simulated backend requires external: false")
            if self.api_key_env is not None or self.extra_headers is not None:
                raise ValueError("A simulated backend does not support api_key_env or extra_headers")
            if self.max_tokens is not None or self.max_tokens_param is not None:
                raise ValueError("A simulated backend does not support max_tokens or max_tokens_param")
            if self.schema_dialect is not None:
                raise ValueError("A simulated backend does not support schema_dialect")
            if self.reasoning_effort is not None:
                raise ValueError("A simulated backend does not support reasoning_effort")
        if self.type != "fake" or self.endpoint is not None:
            validate_model_endpoint(self.endpoint, external=self.external)
        if self.api_key_env is not None and not self.api_key_env.isidentifier():
            raise ValueError("api_key_env must be an environment variable name")
        if self.extra_headers is not None:
            if any(name.strip().lower() in {"authorization", "x-api-key"}
                   for name in self.extra_headers):
                raise ValueError("Use api_key_env to configure credentials for extra headers")
        if self.max_tokens_param is not None and self.max_tokens is None:
            raise ValueError("max_tokens_param requires max_tokens")
        if self.schema_dialect is not None and (
            self.api != "openai_compatible" or self.structured_outputs is not True
        ):
            raise ValueError("schema_dialect requires an OpenAI-compatible backend with structured_outputs: true")
        return self

    @model_validator(mode="after")
    def _script_only_for_fake_backend(self) -> _BackendOptions:
        if self.script is not None and self.type != "fake":
            raise ValueError(f"Backend type {self.type!r} does not support script. Use type: fake for scripts")
        if self.script is not None:
            ordered_script(self.script)
        return self


class BackendSettings(_BackendOptions):
    """Backend in the in-memory routing projection."""

    model: str | None = None

    @model_validator(mode="after")
    def _model_present(self) -> BackendSettings:
        if self.type != "fake" and not (self.model and self.model.strip()):
            raise ValueError("The backend must declare a model")
        return self


class Routes(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default: str
    roles: dict[str, str] = {}
    stages: dict[str, str] = {}

    def models(self) -> tuple[str, ...]:
        return (self.default, *self.roles.values(), *self.stages.values())

    @model_validator(mode="after")
    def _validate_routes(self) -> Routes:
        _check_keys(self.roles, "routes.roles", {r.value for r in Role})
        _check_stages(self.stages, "routes.stages")
        if any(not model.strip() for model in self.models()):
            raise ValueError("Model names in routes must be nonempty")
        return self


class BackendDeclaration(_BackendOptions):
    routes: Routes

    @model_validator(mode="before")
    @classmethod
    def _reject_old_model(cls, raw: object) -> object:
        if isinstance(raw, dict) and "model" in raw:
            raise ValueError("Move the backend's model to routes.default")
        return raw


class ServiceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["fake", "http", "ffmpeg", "vlm"] = "fake"
    endpoint: str | None = None
    model: str | None = None
    api_key_env: str | None = None
    timeout: float = 120.0
    out_dir: str | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        values: dict[str, object] = handler(self)
        if self.type == "vlm" and self.model is None:
            values.pop("model", None)
        return values


class PerceiveSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_frames: int = Field(default=6, gt=0, strict=True)


class ReasonSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_frames: int = Field(default=6, gt=0, strict=True)
    output_mode: Literal["schema", "json_validated"] = "schema"


class FramesSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_long_edge: int | None = Field(default=960, gt=0, strict=True)


def _check_stages(value: Mapping[str, object], field: str) -> None:
    _check_keys(value, field, {s.value for s in Stage})


def _check_keys(value: Mapping[str, object], field: str, allowed: set[str]) -> None:
    if bad := sorted(value.keys() - allowed):
        hints = _nearest_hints(field, bad, allowed, list_legal=False)
        raise ValueError(f"Invalid keys in {field}: {bad}. Valid keys: {sorted(allowed)}{hints}")


def _nearest_hints(
    where: str, names: Iterable[str], allowed: Iterable[str], *, list_legal: bool = True,
) -> str:
    """Suggest similar valid keys at the same nesting level."""
    legal = sorted(allowed)
    prefix = f"{where}." if where else ""
    hints, unmatched = [], []
    for name in names:
        if match := difflib.get_close_matches(name, legal, n=1):
            hints.append(f". Did you mean {match[0]!r} for {prefix}{name}?")
        else:
            unmatched.append(f"{prefix}{name}")
    if unmatched and list_legal:
        hints.append(f". Unknown keys: {', '.join(unmatched)}. Valid keys: {legal}")
    return "".join(hints)


class _SharedSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    settings_version: str = "0.1"
    api_key_file: Path | None = Field(default=None, exclude=True)
    profile: Literal["sovereign", "balanced", "max_quality"] = "balanced"
    services: dict[str, ServiceSettings] = {}
    perceive: PerceiveSettings = Field(default_factory=PerceiveSettings)
    reason: ReasonSettings = Field(default_factory=ReasonSettings)
    frames: FramesSettings = Field(default_factory=FramesSettings)

    @field_validator("services")
    @classmethod
    def _known_service_names(cls, services: dict[str, ServiceSettings]) -> dict[str, ServiceSettings]:
        _check_keys(services, "services", set(DEMO_UNDERSTANDING_SERVICE_NAMES))
        for name, service in services.items():
            _check_real_fields_typed(name, service)
        return services


_HTTP_FIELDS = {field: {"http"} for field in ("endpoint", "model", "api_key_env", "timeout")}
# Service types that consume each field.
_REAL_SERVICE_FIELDS: dict[str, dict[str, set[str]]] = {
    "sam3": {**_HTTP_FIELDS, "model": {"http", "vlm"}},
    "whisper": _HTTP_FIELDS,
    "pose": _HTTP_FIELDS,
    "hand": _HTTP_FIELDS,
    "clip": {"out_dir": {"ffmpeg"}},
}


def _check_real_fields_typed(name: str, service: ServiceSettings) -> None:
    """Require an explicit type when service-specific options are present."""
    if "type" in service.model_fields_set:
        return
    reads = _REAL_SERVICE_FIELDS.get(name, {})
    given = [
        field for field in reads
        if field in service.model_fields_set and getattr(service, field) is not None
    ]
    if given:
        types = sorted(set.intersection(*(reads[field] for field in given)))
        raise ValueError(
            f"services.{name} supplies {given} without a type. "
            f"Set type to {' or '.join(types)}, or remove {given} to use a simulated service"
        )


class ModelSettings(_SharedSettings):
    """Single-backend projection consumed by the routing and pipeline code."""

    external_models: list[str]
    default: Target
    backends: dict[str, BackendSettings]
    roles: dict[str, Target] = {}
    stage_overrides: dict[str, Target] = {}

    @field_validator("stage_overrides")
    @classmethod
    def _stage_override_keys_known(cls, value: dict[str, Target]) -> dict[str, Target]:
        _check_stages(value, "stage_overrides")
        return value

    def resolve(
        self, *, stage: str | None = None, role: str | None = None
    ) -> tuple[Target, BackendSettings]:
        """Resolve the assignment in order of stage override, role override, then the default."""
        target = self.default
        if role is not None and role in self.roles:
            target = self.roles[role]
        if stage is not None and stage in self.stage_overrides:
            target = self.stage_overrides[stage]

        backend_settings = self.backends.get(target.backend)
        if backend_settings is None:
            avail = sorted(self.backends)
            raise SettingsError(
                f"Target backend {target.backend!r} is undeclared. Available backends: {avail}"
            )
        return target, backend_settings

    @classmethod
    def from_yaml(
        cls, path: str | Path, model_policy: str | Path | None = None,
    ) -> ModelSettings:
        """Read the declared first backend for views that do not run models."""
        return DeploymentSettings.from_yaml(path, model_policy).project()

    def as_deployment(self) -> DeploymentSettings:
        """Serialize single-backend settings generated in memory."""
        name = self.default.backend
        backend = self.backends[name]
        return DeploymentSettings(
            **self.model_dump(exclude={"default", "backends", "roles", "stage_overrides"}),
            tiers=[name],
            api_key_file=self.api_key_file,
            backends={name: BackendDeclaration(
                **backend.model_dump(exclude={"model"}),
                routes=Routes(
                    default=self.default.model,
                    roles={k: t.model for k, t in self.roles.items()},
                    stages={k: t.model for k, t in self.stage_overrides.items()},
                ),
            )},
        )


class _DeclaredSettings(_SharedSettings):
    @model_validator(mode="before")
    @classmethod
    def _route_placement(cls, raw: object) -> object:
        if isinstance(raw, dict):
            old = {"default", "roles", "stage_overrides"} & raw.keys()
            if old:
                raise ValueError(
                    f"Move {sorted(old)} to each backend's routes (default, roles, stages)"
                )
            services = raw.get("services")
            sam3 = services.get("sam3") if isinstance(services, dict) else None
            if isinstance(sam3, dict) and sam3.get("type") == "vlm" and "model" in sam3:
                raise ValueError("Remove services.sam3.model. The vlm service uses the backend's perception route")
        return raw


class ModelBackendSettings(_DeclaredSettings):
    """Connection declarations accepted from a model YAML file."""

    backends: dict[str, BackendDeclaration] = Field(min_length=1)

    @field_validator("api_key_file")
    @classmethod
    def _absolute_key_file(cls, value: Path | None) -> Path:
        if value is None or not value.is_absolute():
            raise ValueError("api_key_file must be an absolute path starting with /")
        return value

    @field_validator("services")
    @classmethod
    def _local_demo_understanding_services(
        cls, services: dict[str, ServiceSettings]
    ) -> dict[str, ServiceSettings]:
        for name in ("whisper", "pose", "hand", "sam3"):
            service = services.get(name)
            if service is None or service.type != "http":
                continue
            if not is_local_http_endpoint(service.endpoint):
                raise ValueError(
                    f"services.{name}.endpoint requires a literal local or private HTTP(S) address"
                )
        return services

    @model_validator(mode="before")
    @classmethod
    def _policy_placement(cls, raw: object) -> object:
        if isinstance(raw, dict) and (old := {"tiers", "external_models"} & raw.keys()):
            raise ValueError(f"Move {sorted(old)} to packages.skill in --model-policy")
        return raw

    @property
    def fake_only(self) -> bool:
        return all(backend.type == "fake" for backend in self.backends.values())

    def bind(self, model_policy: str | Path | None) -> DeploymentSettings:
        if model_policy is None:
            if len(self.backends) != 1 or not self.fake_only:
                raise SettingsError(MISSING_POLICY)
            policy = ModelPolicy(tiers=list(self.backends), external_models=[])
        else:
            policy = ModelPolicy.read(model_policy)
        return bind_policy(self, policy)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelBackendSettings:
        """Read declarations without contacting any backend."""
        import yaml

        p = Path(path)
        text = p.read_text(encoding="utf-8")
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise SettingsError(
                f"Expected a mapping in {p}, got {type(data).__name__}"
            )
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            # Include custom validation messages and use field names for unknown keys.
            custom_msgs = [
                f"{'.'.join(map(str, err['loc']))}: {err['msg']}"
                for err in exc.errors(include_input=False)
                if err.get("type") == "value_error" and err.get("msg")
            ]
            if custom_msgs:
                detail = "; ".join(custom_msgs)
            else:
                fields = _unknown_or_error_fields(exc)
                detail = f"Missing or invalid fields: {fields}. Remove unsupported fields"
                detail += _unknown_key_hints(cls, exc)
            raise SettingsError(f"Invalid model settings in {p}: {detail}") from None
        except Exception as exc:
            raise SettingsError(f"Invalid model settings in {p}: {exc}") from exc


class DeploymentSettings(_DeclaredSettings):
    """Policy-bound configuration and the recorded experiment format."""

    tiers: list[str] = Field(min_length=1)
    external_models: list[str]
    backends: dict[str, BackendDeclaration]

    @classmethod
    def from_yaml(
        cls, path: str | Path, model_policy: str | Path | None = None,
    ) -> DeploymentSettings:
        return ModelBackendSettings.from_yaml(path).bind(model_policy)

    def connection(self, name: str) -> ModelConnection:
        backend = self.backends[name]
        return ModelConnection.from_backend(
            backend, models=backend.routes.models(), external_models=self.external_models,
            api_key_file=self.api_key_file, backend_name=name,
        )

    def check_startup_configuration(self) -> None:
        """Validate local requirements for all eligible tiers before any request."""
        for name in self.tiers:
            backend = self.backends[name]
            if backend.type == "fake":
                continue
            self.connection(name).check_startup_configuration()

    @model_validator(mode="after")
    def _validate_policy(self) -> DeploymentSettings:
        for name, backend in self.backends.items():
            if backend.external:
                validate_external_models(name, backend.routes.models(), self.external_models)
        names = set(self.tiers)
        if len(names) != len(self.tiers):
            raise ValueError("Backend names in tiers must be unique")
        if missing := names - self.backends.keys():
            raise ValueError(f"Undeclared backends in tiers: {sorted(missing)}")
        if len(names) > 1 and any(self.backends[name].type == "fake" for name in names):
            raise ValueError("A simulated backend must be the only tier")
        first = self.backends[self.tiers[0]].routes
        for name in self.tiers[1:]:
            routes = self.backends[name].routes
            if (routes.roles.keys(), routes.stages.keys()) != (
                first.roles.keys(), first.stages.keys()
            ):
                raise ValueError(f"Backend {name!r} must match the first tier's routes.roles and routes.stages keys")
        return self

    def project(self, name: str | None = None) -> ModelSettings:
        name = self.tiers[0] if name is None else name
        backend = self.backends[name]
        routes = backend.routes
        return ModelSettings(
            **self.model_dump(exclude={"tiers", "backends"}),
            api_key_file=self.api_key_file,
            default=Target(backend=name, model=routes.default),
            backends={name: BackendSettings(
                **backend.model_dump(exclude={"routes"}), model=routes.default,
            )},
            roles={k: Target(backend=name, model=v) for k, v in routes.roles.items()},
            stage_overrides={k: Target(backend=name, model=v) for k, v in routes.stages.items()},
        )


def bind_policy(settings: ModelBackendSettings, policy: ModelPolicy) -> DeploymentSettings:
    if missing := set(policy.tiers) - settings.backends.keys():
        raise SettingsError(f"Backends named in --model-policy are undeclared: {sorted(missing)}")
    try:
        return DeploymentSettings(
            **settings.model_dump(), api_key_file=settings.api_key_file,
            tiers=policy.tiers, external_models=policy.external_models,
        )
    except ValidationError as exc:
        detail = "; ".join(err["msg"] for err in exc.errors(include_input=False))
        raise SettingsError(detail) from None


def _unknown_or_error_fields(exc: ValidationError) -> list[str]:
    """Extract field paths from a validation error, including unknown keys."""
    names: list[str] = []
    for err in exc.errors():
        loc = err.get("loc") or ()
        if loc:
            names.append(".".join(str(x) for x in loc))
    return names


_UNKNOWN_KEY_ERRORS = frozenset({"extra_forbidden", "unexpected_keyword_argument"})


def _unknown_key_hints(model: type, exc: ValidationError) -> str:
    """Suggest valid keys at the same nesting level as each unknown key."""
    unknown: dict[tuple[str | int, ...], list[str]] = {}
    for err in exc.errors(include_input=False):
        loc = err.get("loc") or ()
        if err.get("type") in _UNKNOWN_KEY_ERRORS and loc:
            unknown.setdefault(tuple(loc[:-1]), []).append(str(loc[-1]))
    return "".join(
        _nearest_hints(".".join(map(str, parent)), names, legal)
        for parent, names in unknown.items()
        if (legal := _legal_keys(model, parent))
    )


def _legal_keys(model: type, path: tuple[str | int, ...]) -> list[str] | None:
    """Return the valid field names at the given path within the model."""
    tp: object = model
    for seg in path:
        fields = _model_fields(tp)
        if fields is not None:
            tp = fields[seg].annotation if isinstance(seg, str) and seg in fields else None
        elif get_origin(tp := _unwrap_optional(tp)) is dict:
            tp = get_args(tp)[1]
        elif get_origin(tp) is list:
            tp = get_args(tp)[0]
        else:
            return None
    fields = _model_fields(tp)
    return None if fields is None else [f.alias or name for name, f in fields.items()]


def _model_fields(tp: object) -> dict[str, FieldInfo] | None:
    tp = _unwrap_optional(tp)
    if isinstance(tp, type) and issubclass(tp, BaseModel):
        return tp.model_fields
    return getattr(tp, "__pydantic_fields__", None) if isinstance(tp, type) else None


def _unwrap_optional(tp: object) -> object:
    if get_origin(tp) in (Union, types.UnionType):
        args = [a for a in get_args(tp) if a is not type(None)]
        return args[0] if len(args) == 1 else tp
    return tp


def default_fake_settings() -> ModelSettings:
    """Configuration for a fully simulated, offline run."""
    fake_target = Target(backend="fake", model="fake-model")
    return ModelSettings(
        settings_version="0.1",
        default=fake_target,
        backends={"fake": BackendSettings(type="fake", model="fake-model", external=False)},
        roles={},
        stage_overrides={},
        external_models=[],
        profile="sovereign",
    )
