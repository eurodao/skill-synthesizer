"""Check FFmpeg, model configuration, and the reachability of configured backends."""

from __future__ import annotations

from dataclasses import asdict
from typing import NotRequired, TypedDict
from urllib.parse import urlparse

from skill_synthesizer.loader.ffmpeg_extractor import (
    FfmpegMp4Extractor,
    FfmpegUnavailableError,
    is_available,
    resolve_ffmpeg,
    resolve_ffprobe,
)
from skill_synthesizer.segmenter.object_tracker import Sam3Detector
from skill_synthesizer.segmenter.pose_tracker import PoseServiceTracker
from skill_synthesizer.segmenter.service_clients import (
    build_demo_understanding_clients,
    service_kinds_from_clients,
)
from skill_synthesizer.segmenter.track_human_hands import HandServiceTracker
from skill_synthesizer.segmenter.transcribe_speech import WhisperTranscriber

from .call_ai_model import effective_model
from .client import NONLOCAL_ENDPOINT_DETAIL, is_local_http_endpoint
from .errors import SettingsError
from .model_list import model_listed, split_endpoint
from .model_settings import DEMO_UNDERSTANDING_SERVICE_NAMES, DeploymentSettings, ModelSettings, Target
from .selection import Selection, probe_tiers
from .service_transport import HttpxTransport

_HEALTH_SKIP = "SKIP"
_HEALTH_OK = "ok"
_HEALTH_RED = "red"
_HEALTH_FAIL = "FAIL"
_PROCESS_ROOT_HEALTHZ = frozenset({"whisper", "pose", "hand"})

_MODEL_UNREACHABLE = "unreachable"
_MODEL_MISSING = "model_missing"
_MODEL_SKIP_FAKE = "SKIP(fake)"
_MODEL_SKIP_NO_ENDPOINT = "SKIP(no-endpoint)"
_MODEL_SKIP_OFFLINE = "SKIP(offline)"

# Keep URLs and exception details out of service status.
_STATUS_OK = "ok"
_STATUS_UNREACHABLE = "unreachable"
_STATUS_INVALID_ENDPOINT = "invalid-endpoint"
_STATUS_SETTINGS_ERROR = "settings-error"
_STATUS_SKIP = "skip"
_STATUS_HTTP = {code: f"HTTP {code}" for code in range(100, 600)}
_STATUS_HTTP_NONSTANDARD = "HTTP non-standard"

# Match HTTP paths to the service clients.
_SERVICE_ACTION: dict[str, str] = {
    "sam3": Sam3Detector._path,
    "whisper": WhisperTranscriber._path,
    "pose": PoseServiceTracker._path,
    "hand": HandServiceTracker._path,
    "clip": "local",
}

_JSON_KEYS = ("ffmpeg", "settings_ok", "settings_source", "models", "services", "selected", "tiers")
_MODEL_JSON_KEYS = ("name", "backend", "kind", "health", "model", "endpoint")
_SERVICE_JSON_KEYS = ("name", "kind", "endpoint", "action", "health", "status")


class InvalidEndpointError(ValueError):
    """An HTTP service endpoint is missing or invalid."""


def health_url(name: str, kind: str, endpoint: str | None) -> str | None:
    if kind in {"fake", "vlm"} or name == "clip":
        return None
    if kind != "http":
        return None
    if split_endpoint(endpoint) is None or not isinstance(endpoint, str):
        raise InvalidEndpointError(_STATUS_INVALID_ENDPOINT)
    parsed = urlparse(endpoint)
    if name in _PROCESS_ROOT_HEALTHZ:
        return f"{parsed.scheme}://{parsed.netloc}/healthz"
    if name == "sam3":
        path = parsed.path.rstrip("/")
        return f"{parsed.scheme}://{parsed.netloc}{path}/health"
    return None


class Diagnosis(TypedDict):
    ffmpeg: dict[str, object]
    settings_ok: bool
    settings_source: str
    models: list[dict[str, object]]
    services: list[dict[str, object]]
    selected: str | None
    tiers: list[dict[str, object]]
    _no_selection: NotRequired[bool]
    _models_human: NotRequired[list[dict[str, object]]]
    _switch: NotRequired[str | None]


def diagnose(
    settings: DeploymentSettings | ModelSettings,
    *,
    settings_source: str,
    offline: bool = False,
) -> Diagnosis:
    ffmpeg = _ffmpeg_report()
    deployment = settings if isinstance(settings, DeploymentSettings) else settings.as_deployment()
    if offline:
        deployment.check_startup_configuration()
    selection = probe_tiers(deployment, offline=offline, probe_remaining=True)
    name = selection.selected or selection.first_probed or deployment.tiers[0]
    projected = deployment.project(name)
    models_internal = _model_rows(
        projected, offline=offline, selection=selection,
    )
    services_internal = _service_rows(projected, offline=offline)
    settings_ok = not any(row.get("_settings_error") for row in models_internal) and not any(
        row.get("_settings_error") for row in services_internal
    )
    models = [{k: row[k] for k in _MODEL_JSON_KEYS} for row in models_internal]
    services = [{k: row[k] for k in _SERVICE_JSON_KEYS} for row in services_internal]
    report: Diagnosis = {
        "ffmpeg": ffmpeg,
        "settings_ok": settings_ok,
        "settings_source": settings_source,
        "models": models,
        "services": services,
        "selected": selection.selected,
        "tiers": [asdict(row) for row in selection.tiers],
    }
    report["_no_selection"] = (
        not offline and selection.selected is None
        and projected.backends[name].type != "fake"
    )
    report["_models_human"] = models_internal
    if selection.selected is not None:
        report["_switch"] = selection.message()
    return report


def json_payload(report: Diagnosis) -> dict[str, object]:
    return {k: v for k, v in report.items() if k in _JSON_KEYS}


def exit_code(report: Diagnosis) -> int:
    """Return zero unless a check failed."""
    return 1 if _has_red(report) else 0


def format_human(report: Diagnosis) -> str:
    """Write the human-readable report to stderr."""
    ffmpeg = report["ffmpeg"]
    ff_label = "OK" if ffmpeg["ok"] else "RED"
    source = report["settings_source"]
    if source == "default_fake":
        settings_line = "default_fake (no -c option)"
    else:
        settings_line = "flag (-c supplied)"
    lines = [
        "doctor",
        f"ffmpeg     : {ff_label}  {ffmpeg['detail']}",
        f"settings   : {settings_line}  settings_ok={report['settings_ok']}",
        "",
        "models",
    ]
    for row in report.get("_models_human") or report["models"]:
        endpoint = _endpoint_text(row.get("endpoint"))
        extra = row.get("error")
        tail = f"  {extra}" if extra else ""
        lines.append(
            f"  {row['name']:<18} backend={row['backend']}  kind={row['kind']}  "
            f"endpoint={endpoint}  health={row['health']}{tail}"
        )
    if any(row["reason"] != "fake" for row in report["tiers"]):
        lines.extend(["", f"selected: {report['selected'] or '-'}", "tiers"])
        for tier in report["tiers"]:
            reason = f"  {tier['reason']}" if tier["reason"] else ""
            lines.append(f"  {tier['name']}  {tier['result']}{reason}")
    lines.extend(["", "services"])
    for row in report["services"]:
        endpoint = _endpoint_text(row["endpoint"])
        lines.append(
            f"  {row['name']:<8} kind={row['kind']:<6}  endpoint={endpoint}  "
            f"action={row['action']}  health={row['health']}  status={row['status']}"
        )
    if switch := report.get("_switch"):
        lines.insert(0, switch)
    return "\n".join(lines)


def _endpoint_text(endpoint: object) -> str:
    if not isinstance(endpoint, dict) or not endpoint:
        return "-"
    return f"{endpoint['scheme']}://{endpoint['host']}:{endpoint['port']}"


def _endpoint_view(endpoint: str | None) -> dict[str, str | int] | None:
    parts = split_endpoint(endpoint)
    return parts.public() if parts is not None else None


def _ffmpeg_report() -> dict[str, object]:
    try:
        if not is_available():
            dummy = FfmpegMp4Extractor(source=".", work_dir=".")
            dummy._require_ffmpeg()
            dummy._require_ffprobe()
            raise FfmpegUnavailableError("ffmpeg/ffprobe unavailable")
        ffmpeg = resolve_ffmpeg()
        ffprobe = resolve_ffprobe()
        return {"ok": True, "detail": f"ffmpeg={ffmpeg} ffprobe={ffprobe}"}
    except FfmpegUnavailableError as exc:
        return {"ok": False, "detail": str(exc)}


def _model_rows(
    settings: ModelSettings,
    *,
    offline: bool,
    selection: Selection,
) -> list[dict[str, object]]:
    items: list[tuple[str, str | None, str | None]] = [("default", None, None)]
    for role_name in sorted(settings.roles):
        items.append((f"role:{role_name}", None, role_name))
    for stage_name in sorted(settings.stage_overrides):
        items.append((f"stage:{stage_name}", stage_name, None))
    rows: list[dict[str, object]] = []
    for name, stage, role in items:
        try:
            target, backend_settings = settings.resolve(stage=stage, role=role)
        except SettingsError as exc:
            guess = _target_guess(settings, stage=stage, role=role)
            rows.append(
                {
                    "name": name,
                    "backend": guess.backend,
                    "kind": "settings-error",
                    "health": _HEALTH_RED,
                    "model": guess.model or None,
                    "endpoint": None,
                    "error": str(exc),
                    "_settings_error": True,
                }
            )
            continue
        model = effective_model(target, backend_settings)
        endpoint = split_endpoint(backend_settings.endpoint)
        kind = backend_settings.type
        if kind == "fake":
            health = _MODEL_SKIP_FAKE
        elif not backend_settings.endpoint:
            health = _MODEL_SKIP_NO_ENDPOINT
        elif offline:
            health = _MODEL_SKIP_OFFLINE
        elif endpoint is None:
            health = _MODEL_UNREACHABLE
        else:
            ids = selection.model_ids
            if ids is None:
                health = _MODEL_UNREACHABLE
            elif model_listed(model, ids):
                health = _HEALTH_OK
            else:
                health = _MODEL_MISSING
        rows.append(
            {
                "name": name,
                "backend": target.backend,
                "kind": kind,
                "health": health,
                "model": model,
                "endpoint": endpoint.public() if endpoint is not None else None,
                "_settings_error": False,
            }
        )
    return rows


def _target_guess(settings: ModelSettings, *, stage: str | None, role: str | None) -> Target:
    target = settings.default
    if role is not None and role in settings.roles:
        target = settings.roles[role]
    if stage is not None and stage in settings.stage_overrides:
        target = settings.stage_overrides[stage]
    return target


def _service_rows(
    settings: ModelSettings, *, offline: bool
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name in dict.fromkeys((*DEMO_UNDERSTANDING_SERVICE_NAMES, *(settings.services or {}))):
        kind, endpoint, settings_error = _assemble_service(settings, name)
        action = _SERVICE_ACTION.get(name, "—")
        endpoint_view = _endpoint_view(endpoint)
        if endpoint and endpoint_view is not None and not is_local_http_endpoint(endpoint):
            rows.append(
                {
                    "name": name,
                    "kind": kind,
                    "endpoint": endpoint_view,
                    "action": action,
                    "health": _HEALTH_FAIL,
                    "status": NONLOCAL_ENDPOINT_DETAIL,
                    "_settings_error": False,
                }
            )
            continue
        if settings_error:
            rows.append(
                {
                    "name": name,
                    "kind": kind,
                    "endpoint": _endpoint_view(endpoint),
                    "action": action,
                    "health": _HEALTH_RED,
                    "status": _STATUS_SETTINGS_ERROR,
                    "_settings_error": True,
                }
            )
            continue
        try:
            url = health_url(name, kind, endpoint)
        except InvalidEndpointError:
            rows.append(
                {
                    "name": name,
                    "kind": kind,
                    "endpoint": _endpoint_view(endpoint),
                    "action": action,
                    "health": _HEALTH_FAIL,
                    "status": _STATUS_INVALID_ENDPOINT,
                    "_settings_error": False,
                }
            )
            continue
        if offline or url is None:
            rows.append(
                {
                    "name": name,
                    "kind": kind,
                    "endpoint": _endpoint_view(endpoint),
                    "action": action,
                    "health": _HEALTH_SKIP,
                    "status": _STATUS_SKIP,
                    "_settings_error": False,
                }
            )
            continue
        health, status = _probe(url)
        rows.append(
            {
                "name": name,
                "kind": kind,
                "endpoint": _endpoint_view(endpoint),
                "action": action,
                "health": health,
                "status": status,
                "_settings_error": False,
            }
        )
    return rows


def _assemble_service(settings: ModelSettings, name: str) -> tuple[str, str | None, bool]:
    """Return the service type, endpoint, and whether assembly failed. Keep exceptions out of the report."""
    declared = (settings.services or {}).get(name)
    endpoint = declared.endpoint if declared is not None else None
    if declared is not None and name not in DEMO_UNDERSTANDING_SERVICE_NAMES:
        return declared.type, endpoint, False
    isolated = settings.model_copy(
        update={"services": {name: declared} if declared is not None else {}}
    )
    try:
        clients = build_demo_understanding_clients(isolated)
        kind = service_kinds_from_clients(clients)[name]
        return kind, endpoint, False
    except SettingsError:
        kind = declared.type if declared is not None else "fake"
        return kind, endpoint, True


def _probe(url: str) -> tuple[str, str]:
    try:
        status, _body = HttpxTransport().get_text(url)
    except Exception:
        return _HEALTH_RED, _STATUS_UNREACHABLE
    if status == 200:
        return _HEALTH_OK, _STATUS_OK
    return _HEALTH_RED, _STATUS_HTTP.get(status, _STATUS_HTTP_NONSTANDARD)


def _health_is_red(health: str) -> bool:
    text = health.strip()
    if text in {_HEALTH_OK, _HEALTH_SKIP, "WARN"}:
        return False
    if text.startswith("SKIP") or text.startswith("WARN"):
        return False
    return True


def _has_red(report: Diagnosis) -> bool:
    ffmpeg = report.get("ffmpeg") or {}
    if not ffmpeg.get("ok"):
        return True
    if not report.get("settings_ok") or report.get("_no_selection"):
        return True
    for row in report.get("models") or []:
        if _health_is_red(str(row.get("health", ""))):
            return True
    for row in report.get("services") or []:
        if _health_is_red(str(row.get("health", ""))):
            return True
    return False
