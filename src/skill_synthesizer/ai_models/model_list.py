"""Fetch the model list in one request. Only external backends can use environment proxies."""

from __future__ import annotations

import json
from typing import NamedTuple
from urllib.parse import urlsplit

from .client import ModelConnection
from .errors import BackendNotAvailable

_DEFAULT_PORTS = {"http": 80, "https": 443}


class Endpoint(NamedTuple):
    scheme: str
    host: str
    port: int
    path: str

    def public(self) -> dict[str, str | int]:
        """Endpoint details that can be shown in diagnostics."""
        return {"scheme": self.scheme, "host": self.host, "port": self.port}


def split_endpoint(endpoint: str | None) -> Endpoint | None:
    if not endpoint:
        return None
    try:
        parts = urlsplit(endpoint)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme not in _DEFAULT_PORTS or not parts.hostname:
        return None
    if port is None:
        port = _DEFAULT_PORTS[parts.scheme]
    return Endpoint(parts.scheme, parts.hostname, port, parts.path)


def model_list_url(endpoint: Endpoint) -> str:
    host = f"[{endpoint.host}]" if ":" in endpoint.host else endpoint.host
    origin = f"{endpoint.scheme}://{host}:{endpoint.port}"
    path = endpoint.path.rstrip("/")
    if path.endswith("/v1"):
        return f"{origin}{path}/models"
    return f"{origin}/v1/models"


def fetch_model_ids(url: str, *, connection: ModelConnection) -> tuple[str, ...] | None:
    try:
        status, body = connection.get_model_list(url)
        if not 200 <= status < 300:
            return None
        data = json.loads(body)
    except BackendNotAvailable:
        raise
    except Exception:  # Avoid exposing network exception details.
        return None
    entries = data.get("data") if isinstance(data, dict) else None
    if not isinstance(entries, list) or any(
        not isinstance(entry, dict) or not isinstance(entry.get("id"), str) for entry in entries
    ):
        return None
    return tuple(entry["id"] for entry in entries)


def model_listed(model: str, ids: tuple[str, ...]) -> bool:
    """An untagged name also matches the same model with a :latest tag."""
    return model in ids or (":" not in model and f"{model}:latest" in ids)
