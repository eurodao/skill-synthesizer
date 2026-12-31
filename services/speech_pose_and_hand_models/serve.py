from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import time

import uvicorn
from starlette.types import ASGIApp, Receive, Scope, Send
from version import service_version

# Capture the loaded version before importing the app so later edits trigger a swap.
LOADED = service_version()

from app import app  # noqa: E402

logger = logging.getLogger("demo_understanding")

# A demo may pause between two of these; it must not get another version there.
USE_PATHS = {"/whisper/transcribe", "/pose/track", "/hand/track"}
SWAP_IDLE_SEC = 1800.0
# Not 0, so systemd starts the service again.
EXIT_SWAP = 75


def disk_version() -> str:
    try:
        return service_version()
    except OSError:
        return ""


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok", "version": LOADED}


class TrackedApp:
    """The ASGI app plus whether it is in use. Runs on the event loop only, so no lock."""

    def __init__(self, asgi: ASGIApp) -> None:
        self.asgi = asgi
        self.in_flight = 0
        self.last_used = float("-inf")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("method") != "POST" or scope["path"] not in USE_PATHS:
            await self.asgi(scope, receive, send)
            return
        self.in_flight += 1
        self.last_used = time.monotonic()
        try:
            await self.asgi(scope, receive, send)
        finally:
            self.in_flight -= 1
            self.last_used = time.monotonic()

    def should_swap(self) -> bool:
        unused = not self.in_flight and time.monotonic() - self.last_used >= SWAP_IDLE_SEC
        return unused and disk_version() != LOADED


async def swap_when_unused(tracked: TrackedApp, server: uvicorn.Server) -> None:
    while not tracked.should_swap():
        await asyncio.sleep(1)
    logger.info("files changed (loaded %s, disk %s); stopping", LOADED, disk_version())
    server.should_exit = True


async def serve() -> int:

    tracked = TrackedApp(app)
    host, port = os.environ.get("HOST") or "127.0.0.1", int(os.environ.get("PORT") or 9800)
    server = uvicorn.Server(uvicorn.Config(tracked, host=host, port=port))
    swap = asyncio.create_task(swap_when_unused(tracked, server))
    # Stops listening, then returns once the requests in flight are answered.
    await server.serve()
    return EXIT_SWAP if swap.done() else 0


def main() -> int:
    # uvicorn raises the signal again after its clean stop; that lands here.
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: sys.exit(0))
    # Whisper's VAD loads ONNX Runtime in this process.
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    return asyncio.run(serve())


if __name__ == "__main__":
    raise SystemExit(main())
