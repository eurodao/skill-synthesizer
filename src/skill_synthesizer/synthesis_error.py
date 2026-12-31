from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

ErrorCode = Literal[
    "demo_incomplete", "ai_model_unavailable", "stopped", "no_step_found",
    "invalid_version", "version_in_use", "missing_actions",
]


class SynthesisError(Exception):
    def __init__(self, code: ErrorCode, message: str, problems: Sequence[str] = ()) -> None:
        super().__init__(". ".join((f"{code}: {message}", *problems)))
        self.code = code
        self.message = message
        self.problems = list(problems)
