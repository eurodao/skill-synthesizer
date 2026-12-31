"""Probe a deployment once and project the selected backend for the command."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Literal

from .errors import BackendNotAvailable
from .model_list import (
    fetch_model_ids,
    model_list_url,
    model_listed,
    split_endpoint,
)
from .model_settings import DeploymentSettings, ModelSettings

Result = Literal["ok", "unreachable", "model_missing", "not_probed"]


@dataclass(frozen=True)
class TierResult:
    name: str
    external: bool
    result: Result
    reason: str | None = None


@dataclass(frozen=True)
class Selection:
    selected: str | None
    tiers: tuple[TierResult, ...]
    first_probed: str | None = None
    model_ids: tuple[str, ...] | None = None

    def message(self) -> str | None:
        skipped = []
        for row in self.tiers:
            if row.name == self.selected:
                break
            skipped.append(f"{row.name}: {row.reason}")
        if not skipped:
            return None
        details = "; ".join(skipped)
        if self.selected is not None:
            return f"backend switch: selected={self.selected}; skipped {details}"
        return f"no model backend selected: {details}"


def probe_tiers(
    settings: DeploymentSettings,
    *,
    offline: bool = False,
    probe_remaining: bool = False,
) -> Selection:
    if not offline:
        settings.check_startup_configuration()
    rows = []
    first_probed = selected = None
    selected_ids = first_ids = None
    result: Result
    for name in settings.tiers:
        backend = settings.backends[name]
        reason = None
        if offline or backend.type == "fake":
            result = "not_probed"
            reason = "offline" if offline else "fake"
        elif selected is not None and not probe_remaining:
            result, reason = "not_probed", "higher tier selected"
        else:
            connection = settings.connection(name)
            endpoint = split_endpoint(connection.url)
            assert endpoint is not None
            ids = fetch_model_ids(model_list_url(endpoint), connection=connection)
            if first_probed is None:
                first_probed, first_ids = name, ids
            models = set(backend.routes.models())
            missing = sorted(model for model in models if ids is not None
                             and not model_listed(model, ids))
            if ids is None:
                result, reason = "unreachable", "model list unavailable"
            elif missing:
                result, reason = "model_missing", "models absent: " + ", ".join(missing)
            else:
                result = "ok"
                if selected is None:
                    selected, selected_ids = name, ids
        rows.append(TierResult(name, backend.external, result, reason))
    return Selection(
        selected, tuple(rows), first_probed, selected_ids if selected is not None else first_ids,
    )


def select_for_run(settings: DeploymentSettings) -> ModelSettings:
    selection = probe_tiers(settings)
    if settings.backends[settings.tiers[0]].type == "fake":
        return settings.project()
    message = selection.message()
    if selection.selected is None:
        raise BackendNotAvailable(message or "no model backend selected")
    print(message or f"model backend selected: {selection.selected}", file=sys.stderr)
    return settings.project(selection.selected)
