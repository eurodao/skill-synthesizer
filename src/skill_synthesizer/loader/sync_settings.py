from __future__ import annotations

from pydantic import BaseModel, Field
from skill_recorder.demo_format.demo_manifest import ManifestData


class SyncSettings(BaseModel):
    roles: dict[str, str]
    sync_rate_hz: float = 30.0
    offset_ms: float = 0.0
    master_clock: str = "color"
    policy: dict[str, object] = Field(default_factory=dict)

    @classmethod
    def from_manifest(cls, m: ManifestData, *, sync_rate_hz: float = 30.0) -> SyncSettings:
        return cls(
            roles={s["role"]: s["topic"] for s in m["streams"] if s["role"] and s["topic"]},
            sync_rate_hz=sync_rate_hz,
            master_clock=m["clock"].get("master_clock") or "color",
        )

    def topic_for(self, role: str) -> str | None:
        """Return the topic for a configured role."""
        return self.roles.get(role)
