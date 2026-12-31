"""Direct HTTP transport for configured demo understanding services."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .client import (
    NONLOCAL_ENDPOINT_DETAIL,
    httpx_verify,
    is_local_http_endpoint,
)
from .errors import BackendNotAvailable, InferenceError
from .model_list import split_endpoint

_QueryScalar = str | int | float | bool | None
QueryParams = Mapping[str, _QueryScalar | Sequence[_QueryScalar]]


class HttpxTransport:
    """Send requests directly to demo understanding services and parse their JSON responses."""

    def __init__(self, *, service_name: str = "unnamed") -> None:
        self._service_name = service_name

    def check_endpoint(self, url: str) -> None:
        if is_local_http_endpoint(url):
            return
        endpoint = split_endpoint(url)
        address = "invalid HTTP(S) address"
        if endpoint is not None:
            host = f"[{endpoint.host}]" if ":" in endpoint.host else endpoint.host
            address = f"{endpoint.scheme}://{host}:{endpoint.port}"
        raise BackendNotAvailable(
            f"Demo understanding service {self._service_name} ({address}): {NONLOCAL_ENDPOINT_DETAIL}"
        )

    def get_text(self, url: str) -> tuple[int, str]:
        self.check_endpoint(url)
        import httpx

        response = httpx.get(
            url, timeout=3.0, trust_env=False, verify=httpx_verify(url),
            follow_redirects=False,
        )
        return response.status_code, response.content.decode("utf-8", errors="replace")

    def post_json(
        self,
        url: str,
        *,
        json_body: dict[str, object] | None = None,
        content: bytes | None = None,
        params: QueryParams | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 60.0,
    ) -> dict[str, object]:
        self.check_endpoint(url)
        from .stoppable_transport import stoppable_client

        try:
            with stoppable_client(verify=httpx_verify(url)) as client:
                resp = client.post(
                    url,
                    json=json_body,
                    content=content,
                    params=dict(params) if params else None,
                    headers=dict(headers) if headers else None,
                    timeout=timeout,
                )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise InferenceError(f"Demo understanding request failed: {exc}") from exc
        if not isinstance(data, dict):
            raise InferenceError("Demo understanding response must be a JSON object")
        return data
