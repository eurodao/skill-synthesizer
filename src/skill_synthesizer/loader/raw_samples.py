from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol


@dataclass(frozen=True)
class RawSample:
    t_rel: float
    payload: dict[str, object] = field(default_factory=dict)


class SampleReader(Protocol):
    demo_origin: Literal["recorded", "procedural"]

    def read_streams(self, roles: Mapping[str, str]) -> dict[str, list[RawSample]]: ...


class InMemorySampleReader:
    def __init__(
        self, streams: Mapping[str, list[RawSample]],
        *, demo_origin: Literal["recorded", "procedural"],
    ) -> None:
        self.demo_origin = demo_origin
        self._streams = streams

    def read_streams(self, roles: Mapping[str, str]) -> dict[str, list[RawSample]]:
        return {
            role: sorted(self._streams.get(role, []), key=lambda sample: sample.t_rel)
            for role in roles
        }
