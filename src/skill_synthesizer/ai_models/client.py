"""Connection, endpoint and credential handling for inference and model probes."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import ssl
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from skill_synthesizer.stopping import run_until_stopped

from .errors import BackendNotAvailable, InferenceError, TLSConfigurationError
from .key_file import read_keys
from .policy import validate_external_models

if TYPE_CHECKING:
    # Load the inference SDK only when making a request.
    from openai import OpenAI
    from openai.types.chat import ChatCompletion

    # The settings module uses ModelConnection at runtime.
    from .model_settings import BackendDeclaration, BackendSettings

_AUTH_HEADERS = ("authorization", "x-api-key")
MODEL_LIST_TIMEOUT_S = 5.0
MODEL_LIST_MAX_BYTES = 1024 * 1024
NONLOCAL_ENDPOINT_DETAIL = "Address is outside the local or private network"
_NUMERIC_V4 = re.compile(r"(?:[0-9]+|0x[0-9a-f]+)(?:\.(?:[0-9]+|0x[0-9a-f]+)){0,3}\.?", re.I)


def _http_endpoint_host(endpoint: str | None) -> str | None:
    if not endpoint or endpoint != endpoint.strip() or "#" in endpoint:
        return None
    try:
        url = urlsplit(endpoint)
        _ = url.port
        host = url.hostname
        if url.scheme not in {"http", "https"} or not host or url.username is not None:
            return None
        # Numeric IPv4 aliases are interpreted differently by URL parsers and resolvers.
        if _NUMERIC_V4.fullmatch(host):
            ipaddress.IPv4Address(host)
    except ValueError:
        return None
    return host


def valid_endpoint(endpoint: str | None) -> bool:
    return _http_endpoint_host(endpoint) is not None


_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(cidr)
    for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "fc00::/7")
)
_NO_MODEL_HOST = re.compile(
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+invalid", re.IGNORECASE | re.ASCII,
)


def is_local_model_host(host: str) -> bool:
    """Classify the literal host without DNS."""
    if host.lower() == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (
        address.is_loopback
        or address.is_link_local
        or any(address in network for network in _PRIVATE_NETWORKS)
    )


def is_local_http_endpoint(endpoint: str | None) -> bool:
    host = _http_endpoint_host(endpoint)
    return host is not None and is_local_model_host(host)


def validate_model_endpoint(endpoint: str | None, *, external: bool) -> None:
    host = _http_endpoint_host(endpoint)
    if host is None:
        raise ValueError("Model backend requires a valid HTTP(S) endpoint")
    if external:
        return
    if is_local_model_host(host) or _NO_MODEL_HOST.fullmatch(host):
        return
    raise ValueError(
        "An endpoint with external: false requires a literal local address, private address, or .invalid hostname"
        " (use a local or private IP address, or set external: true)"
    )


def _has_loadable_hashed_ca(path: Path) -> bool:
    # OpenSSL loads capath lazily. Parse at least one hashed entry before connecting.
    validator = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    for entry in path.iterdir():
        if not re.fullmatch(r"[0-9a-f]{8}\.[0-9]+", entry.name):
            continue
        try:
            if not entry.is_file():
                continue
            validator.load_verify_locations(cafile=entry)
        except (OSError, ValueError):
            continue
        return True
    return False


def _validate_ca_directories(value: str) -> None:
    for directory in filter(None, value.split(os.pathsep)):
        try:
            if _has_loadable_hashed_ca(Path(directory)):
                return
        except OSError:
            continue
    raise ValueError("The directory contains no readable hashed CA certificates")


def _configured_ca_context(endpoint: str) -> ssl.SSLContext | None:
    if urlsplit(endpoint).scheme != "https":
        return None
    for variable in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        path = os.environ.get(variable)
        if not path:
            continue
        try:
            if variable == "SSL_CERT_FILE":
                return ssl.create_default_context(cafile=path)
            _validate_ca_directories(path)
            return ssl.create_default_context(capath=path)
        except (OSError, ValueError) as exc:
            raise TLSConfigurationError(f"{variable} could not load certificates from {path!r}: {exc}") from None
    return None


def _https_context(endpoint: str) -> ssl.SSLContext:
    """Use the same configured or default trust store for all HTTPS model requests."""
    configured = _configured_ca_context(endpoint)
    if configured is not None:
        return configured
    import certifi

    return ssl.create_default_context(cafile=certifi.where())


def httpx_verify(endpoint: str) -> ssl.SSLContext:
    """Supply CA settings explicitly so HTTPX can handle proxies independently."""
    if urlsplit(endpoint).scheme == "http":
        # HTTPX initializes its TLS context even for an HTTP URL. Keep peer
        # verification enabled in the unused context without loading any CA.
        return ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    return _https_context(endpoint)


class ModelConnection:
    def __init__(
        self,
        endpoint: str | None,
        timeout: float,
        *,
        backend_name: str,
        external: bool,
        models: tuple[str, ...],
        external_models: Sequence[str],
        api_key_env: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        api_key_file: Path | None = None,
    ) -> None:
        self.external = external
        self.models = models
        self.external_models = tuple(external_models)
        self.endpoint = endpoint
        self.timeout = timeout
        self.api_key_env = api_key_env
        self.api_key_file = api_key_file
        self.backend_name = backend_name
        self.extra_headers = dict(extra_headers or {})

    @classmethod
    def from_backend(
        cls, backend: BackendSettings | BackendDeclaration, *, backend_name: str,
        models: tuple[str, ...], external_models: Sequence[str], api_key_file: Path | None = None,
    ) -> ModelConnection:
        return cls(
            backend.endpoint, backend.timeout,
            api_key_env=backend.api_key_env, extra_headers=backend.extra_headers,
            external=backend.external, models=models, external_models=external_models,
            api_key_file=api_key_file, backend_name=backend_name,
        )

    def check_access(self, *models: object) -> None:
        if self.external:
            try:
                validate_external_models(self.backend_name, models or self.models, self.external_models)
            except ValueError as exc:
                raise BackendNotAvailable(str(exc)) from None
        try:
            validate_model_endpoint(self.endpoint, external=self.external)
        except ValueError as exc:
            raise BackendNotAvailable(f"Backend {self.backend_name!r}: {exc}") from None

    @property
    def url(self) -> str:
        self.check_access()
        assert self.endpoint is not None
        return self.endpoint

    def _request_url(self, url: str) -> str:
        endpoint = self.url
        if not valid_endpoint(url) or _origin(url) != _origin(endpoint):
            raise BackendNotAvailable("Model request URL does not match the configured backend")
        return url

    def check_startup_configuration(self) -> None:
        self.headers()
        try:
            _configured_ca_context(self.url)
        except TLSConfigurationError as exc:
            raise TLSConfigurationError(f"Backend {self.backend_name!r}: {exc}") from None

    def headers(self) -> dict[str, str]:
        self.check_access()
        headers = self.extra_headers.copy()
        if self.api_key_env is not None:
            where = f"environment variable {self.api_key_env}"
            backend = f"Backend {self.backend_name!r}: "
            key = os.environ.get(self.api_key_env)
            if not key or not key.strip():
                if self.external_models and self.api_key_file is not None:
                    where += f" and key file {self.api_key_file}"
                    try:
                        key = read_keys(self.api_key_file).get(self.api_key_env)
                    except ValueError as exc:
                        raise BackendNotAvailable(f"{backend}could not read {where}: {exc}") from None
                else:
                    where += " (no key file configured)"
            if not key or not key.strip():
                raise BackendNotAvailable(f"{backend}missing API key, checked {where}")
            if any(c.isspace() for c in key) or not key.isascii():
                raise BackendNotAvailable(f"{backend}invalid key format in {where}")
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def openai_client(self) -> OpenAI:
        import httpx
        from openai import DefaultHttpxClient, OpenAI

        from .stoppable_transport import StoppableTransport

        endpoint = self.url
        headers = self.headers()

        def apply_headers(request: httpx.Request) -> None:
            # The SDK can read custom headers from its own environment. Enforce the
            # configured authentication at the HTTP boundary, case-insensitively.
            for name in _AUTH_HEADERS:
                request.headers.pop(name, None)
            request.headers.update(headers)

        def check_reply(response: httpx.Response) -> None:
            if response.is_success and "Authorization" in headers:
                reject_credential_echo(response.read(), headers)

        http_client = DefaultHttpxClient(
            transport=StoppableTransport(
                verify=httpx_verify(endpoint), trust_env=self.external,
            ),
            trust_env=self.external, follow_redirects=False,
            event_hooks={"request": [apply_headers], "response": [check_reply]},
        )
        return OpenAI(
            base_url=endpoint,
            api_key=lambda: "",
            timeout=self.timeout,
            http_client=http_client,
        )

    def complete(self, client: OpenAI, kwargs: dict[str, object]) -> ChatCompletion:
        from openai import Omit

        self.check_access(kwargs["model"])
        create: Callable[..., ChatCompletion] = client.chat.completions.create
        # The SDK delegates authentication to the transport configured above.
        return create(**kwargs, extra_headers={"Authorization": Omit()})

    def get_model_list(self, url: str) -> tuple[int, str]:
        endpoint = self._request_url(url)
        headers = {"Accept": "application/json", **self.headers()}
        import httpx

        try:
            status, content = _read_bounded_response(
                endpoint, MODEL_LIST_TIMEOUT_S,
                headers=headers, external=self.external,
            )
        except httpx.TimeoutException as exc:
            raise TimeoutError from exc
        body = content.decode("utf-8", errors="replace")
        if 200 <= status < 300:
            reject_credential_echo(body.encode(), headers)
        return status, body


def _origin(url: str) -> tuple[str, str | None, int]:
    parsed = urlsplit(url)
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    return parsed.scheme, parsed.hostname, port


class ResponseTooLargeError(ValueError):
    """The model list response exceeded MODEL_LIST_MAX_BYTES."""


def _read_bounded_response(
    endpoint: str, timeout: float, *,
    headers: Mapping[str, str], external: bool,
) -> tuple[int, bytearray]:
    import httpx

    if timeout <= 0:
        raise httpx.ReadTimeout("Availability deadline exceeded")
    deadline = time.monotonic() + timeout
    try:
        return run_until_stopped(
            _read_response(
                endpoint, headers, deadline, external,
            )
        )
    except TimeoutError as exc:
        raise httpx.ReadTimeout("Availability deadline exceeded") from exc


async def _read_response(
    endpoint: str,
    headers: Mapping[str, str],
    deadline: float,
    external: bool,
) -> tuple[int, bytearray]:
    import httpx

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise httpx.ReadTimeout("Availability deadline exceeded")
    async with asyncio.timeout(remaining):
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(remaining, connect=min(2.0, remaining)),
            follow_redirects=False,
            trust_env=external,
            verify=httpx_verify(endpoint),
        ) as client:
            async with client.stream("GET", endpoint, headers=headers) as response:
                status = response.status_code
                content = bytearray()
                async for chunk in response.aiter_bytes():
                    if time.monotonic() > deadline:
                        raise httpx.ReadTimeout("Availability deadline exceeded")
                    content.extend(chunk)
                    if len(content) > MODEL_LIST_MAX_BYTES:
                        raise ResponseTooLargeError("Response too large")
    if time.monotonic() > deadline:
        raise httpx.ReadTimeout("Availability deadline exceeded")
    return status, content


def reject_credential_echo(body: bytes | bytearray, headers: Mapping[str, str]) -> None:
    credential = headers.get("Authorization", "").removeprefix("Bearer ")
    if credential and credential.encode() in body:
        raise InferenceError("Rejected a model response that echoed the configured key")


def safe_request_error(exc: Exception) -> InferenceError:
    """Network exceptions can contain an entire server echo, including headers."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    suffix = f"HTTP {status}" if isinstance(status, int) else type(exc).__name__
    return InferenceError(f"Model request failed ({suffix})")
