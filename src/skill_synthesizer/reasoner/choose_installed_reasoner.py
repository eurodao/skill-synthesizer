from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib import metadata

from skill_synthesizer.ai_models.call_ai_model import provider_for
from skill_synthesizer.ai_models.model_call_types import Stage
from skill_synthesizer.ai_models.model_settings import ModelSettings, ScriptedSegment
from skill_synthesizer.task_domains.task_domain import TaskDomain

from .explain_each_step import FakeReasoner
from .reasoner_protocol import Reasoner

REASON_STAGE = Stage.REASON
REASONER_GROUP = "skill_synthesizer.reasoners"


class ReasonerLoadError(RuntimeError):
    pass


def settings_script(settings: ModelSettings) -> tuple[ScriptedSegment, ...] | None:
    """Return the script declared on the simulated reasoning backend, if any."""
    _target, backend_settings = settings.resolve(stage=REASON_STAGE)
    if backend_settings.type != "fake" or backend_settings.script is None:
        return None
    return tuple(backend_settings.script)


def _installed_reasoner() -> Callable[..., Reasoner] | None:
    entries = list(metadata.entry_points(group=REASONER_GROUP))
    if not entries:
        return None
    if len(entries) > 1:
        names = ", ".join(sorted(entry.value for entry in entries))
        raise ReasonerLoadError(f"Install only one reasoning plugin. Found {len(entries)}: {names}")
    try:
        factory: Callable[..., Reasoner] = entries[0].load()
        return factory
    except Exception as exc:
        raise ReasonerLoadError(
            f"Could not load reasoning plugin {entries[0].value}: {type(exc).__name__}: {exc}"
        ) from exc


def build_reasoner(
    settings: ModelSettings,
    *,
    domain: TaskDomain | None = None,
    script: Sequence[ScriptedSegment] | None = None,
) -> Reasoner | None:
    """Construct the configured reasoner. The simulated backend uses its declared script or the
    supplied synthetic script. Omit the reason stage to use built-in step interpretation.
    """
    stage_overrides = getattr(settings, "stage_overrides", None) or {}
    if REASON_STAGE not in stage_overrides:
        return None

    _target, backend_settings = settings.resolve(stage=REASON_STAGE)
    if backend_settings.type == "fake":
        configured = settings_script(settings)
        return FakeReasoner(
            domain=domain,
            script=configured if configured is not None else script,
        )
    reasoner = _installed_reasoner()
    if reasoner is None:
        raise ReasonerLoadError(
            f"The reason stage uses backend type {backend_settings.type} and requires a reasoning plugin. "
            f"Install a plugin that registers in {REASONER_GROUP!r}, "
            "or remove the reason stage to use built-in step interpretation"
        )
    provider = provider_for(settings, stage=REASON_STAGE)
    allowed_categories = domain.applicability_categories() if domain is not None else None
    return reasoner(
        provider, domain=domain, allowed_categories=allowed_categories,
        max_frames=settings.reason.max_frames, output_mode=settings.reason.output_mode,
    )
