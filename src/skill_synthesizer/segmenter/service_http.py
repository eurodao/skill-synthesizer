"""Shared HTTP client code for demo understanding services."""

from __future__ import annotations

import os
from collections.abc import Sequence

from skill_synthesizer.ai_models.errors import BackendNotAvailable
from skill_synthesizer.ai_models.service_transport import HttpxTransport, QueryParams

from .keypoint import Keypoint


class DemoUnderstandingHttpClient:
    _path: str = ""
    _service_name: str = ""
    default_model: str | None = None

    def __init__(
        self,
        *,
        endpoint: str | None,
        model: str | None = None,
        api_key_env: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._endpoint = endpoint
        self._model = self.default_model if model is None else model
        self._api_key_env = api_key_env
        self._timeout = timeout
        self._transport = HttpxTransport(
            service_name=self._service_name or type(self).__name__,
        )

    def _url(self) -> str:
        if not self._endpoint:
            raise BackendNotAvailable(
                f"{type(self).__name__} requires a service endpoint"
            )
        return self._endpoint.rstrip("/") + self._path

    def _headers(self, *, content_type: str = "application/json") -> dict[str, str]:
        headers = {"content-type": content_type}
        key = os.environ.get(self._api_key_env) if self._api_key_env else None
        if key:
            headers["authorization"] = f"Bearer {key}"
        return headers

    def _post_json(
        self,
        *,
        json_body: dict[str, object] | None = None,
        content: bytes | None = None,
        params: QueryParams | None = None,
        content_type: str = "application/json",
    ) -> dict[str, object]:
        return self._transport.post_json(
            self._url(),
            json_body=json_body,
            content=content,
            params=params,
            headers=self._headers(content_type=content_type),
            timeout=self._timeout,
        )


def parse_keypoints(raw: Sequence[object] | None) -> list[Keypoint]:
    """Parse normalized 2D keypoints from a pose or hand tracking response."""
    out: list[Keypoint] = []
    for kp in raw or []:
        if not isinstance(kp, dict):
            continue
        out.append(
            Keypoint(
                name=str(kp.get("name", "")),
                x=float(kp.get("x", 0.0)),
                y=float(kp.get("y", 0.0)),
                confidence=(
                    float(kp["confidence"]) if kp.get("confidence") is not None else None
                ),
            )
        )
    return out
