from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import time
from collections.abc import Coroutine, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event
from typing import Literal, overload

POLL_S = 0.05
TERM_GRACE_S = 2.0

_stop_event: ContextVar[Event | None] = ContextVar("synthesis_stop_event", default=None)


class SynthesisStopped(BaseException):
    pass


@contextmanager
def stop_on(event: Event | None) -> Iterator[None]:
    token = _stop_event.set(event)
    try:
        yield
    finally:
        _stop_event.reset(token)


@contextmanager
def stop_on_signals() -> Iterator[Event]:
    event = Event()

    def request_stop(_signum: int, _frame: object) -> None:
        event.set()

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        for sig in previous:
            signal.signal(sig, request_stop)
        with stop_on(event):
            yield event
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def check_stop() -> None:
    event = _stop_event.get()
    if event is not None and event.is_set():
        raise SynthesisStopped("Synthesis stopped")


def run_until_stopped[T](coroutine: Coroutine[object, object, T]) -> T:
    async def watch() -> T:
        task = asyncio.ensure_future(coroutine)
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=POLL_S)
                if not task.done():
                    check_stop()
            return task.result()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    try:
        check_stop()
    except BaseException:
        coroutine.close()
        raise
    loop = asyncio.new_event_loop()
    main = loop.create_task(watch())
    try:
        return loop.run_until_complete(main)
    finally:
        if not main.done():
            main.cancel()
            loop.run_until_complete(asyncio.gather(main, return_exceptions=True))
        loop.close()


@overload
def run_command(
    argv: Sequence[str],
    *,
    check: bool = ...,
    capture_output: bool = ...,
    text: Literal[True],
    timeout: float | None = ...,
) -> subprocess.CompletedProcess[str]: ...


@overload
def run_command(
    argv: Sequence[str],
    *,
    check: bool = ...,
    capture_output: bool = ...,
    text: Literal[False] = ...,
    timeout: float | None = ...,
) -> subprocess.CompletedProcess[bytes]: ...


def run_command(
    argv: Sequence[str],
    *,
    check: bool = False,
    capture_output: bool = True,
    text: bool = False,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
    check_stop()
    pipe = subprocess.PIPE if capture_output else None
    deadline = None if timeout is None else time.monotonic() + timeout
    with subprocess.Popen(
        argv, stdin=subprocess.DEVNULL, stdout=pipe, stderr=pipe, text=text,
        start_new_session=True,
    ) as process:
        try:
            while True:
                try:
                    stdout, stderr = process.communicate(timeout=POLL_S)
                    break
                except subprocess.TimeoutExpired:
                    check_stop()
                    if deadline is not None and time.monotonic() >= deadline:
                        assert timeout is not None
                        raise subprocess.TimeoutExpired(argv, timeout) from None
        except BaseException:
            _end_process_group(process)
            raise
    result = subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)
    if check:
        result.check_returncode()
    return result


def _end_process_group(process: subprocess.Popen[bytes]) -> None:
    _signal_group(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + TERM_GRACE_S
    while time.monotonic() < deadline and process.returncode is None:
        if os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
            break
        time.sleep(POLL_S)
    _signal_group(process.pid, signal.SIGKILL)


def _signal_group(group: int, sig: signal.Signals) -> None:
    try:
        os.killpg(group, sig)
    except ProcessLookupError:
        pass
