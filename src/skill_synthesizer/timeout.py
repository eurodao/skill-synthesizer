"""Optional deadline for the entire CLI run, independent of HTTP timeouts."""

from __future__ import annotations

import math
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from time import monotonic
from types import FrameType


class SynthesisTimeout(BaseException):
    """Stop the run even through exception handlers around inference calls."""


@contextmanager
def synthesis_deadline(seconds: float | None) -> Iterator[None]:
    if seconds is None:
        yield
        return
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("timeout must be a finite positive number in seconds")

    def expired(_signum: int, _frame: FrameType | None) -> None:
        raise SynthesisTimeout(f"Synthesis exceeded the {seconds:g}-second timeout")

    previous_handler = signal.getsignal(signal.SIGALRM)
    started = monotonic()
    signal.signal(signal.SIGALRM, expired)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        delay, interval = previous_timer
        if delay:
            signal.setitimer(
                signal.ITIMER_REAL, max(1e-6, delay - (monotonic() - started)), interval
            )
