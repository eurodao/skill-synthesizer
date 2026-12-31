from __future__ import annotations

import ssl

import httpx

from skill_synthesizer.stopping import run_until_stopped


class StoppableTransport(httpx.BaseTransport):
    def __init__(self, *, verify: ssl.SSLContext | bool, trust_env: bool) -> None:
        self._verify = verify
        self._trust_env = trust_env

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return run_until_stopped(self._send(request))

    async def _send(self, request: httpx.Request) -> httpx.Response:
        async with httpx.AsyncClient(
            verify=self._verify, trust_env=self._trust_env, follow_redirects=False,
        ) as client:
            response = await client.send(
                httpx.Request(
                    request.method, request.url, headers=request.headers,
                    content=request.read(), extensions=request.extensions,
                ),
                stream=True,
            )
            body = b"".join([chunk async for chunk in response.aiter_raw()])
        extensions = {
            key: response.extensions[key]
            for key in ("http_version", "reason_phrase") if key in response.extensions
        }
        return httpx.Response(
            response.status_code, headers=response.headers,
            stream=httpx.ByteStream(body), extensions=extensions,
        )


def stoppable_client(*, verify: ssl.SSLContext | bool) -> httpx.Client:
    return httpx.Client(
        transport=StoppableTransport(verify=verify, trust_env=False),
        trust_env=False, follow_redirects=False,
    )
