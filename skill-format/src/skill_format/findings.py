from __future__ import annotations

from pydantic import BaseModel


class Finding(BaseModel):
    pointer: str
    message: str


class ValidationReport(BaseModel):
    ok: bool
    errors: list[Finding] = []
