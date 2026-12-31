"""Shared identifiers and enumeration values for SkillSpec."""
from enum import StrEnum
from typing import Final, Literal, NewType

SkillId = NewType("SkillId", str)
StepId = NewType("StepId", str)
ObjectId = NewType("ObjectId", str)
PartTypeId = NewType("PartTypeId", str)
ProductModelId = NewType("ProductModelId", str)

SHA256_HEX: Final = r"[0-9a-f]{64}"
SHA256_PATTERN: Final = f"^{SHA256_HEX}$"
CONTENT_HASH_PATTERN: Final = f"^sha256:{SHA256_HEX}$"


class ActionResult(StrEnum):
    RELEASED = "released"
    REMOVED = "removed"
    UNCHANGED = "unchanged"


class OnFailure(StrEnum):
    ABORT = "abort"
    RETRY = "retry"
    SKIP = "skip"
    REQUEST_PERSON = "request_person"
    ROLLBACK = "rollback"


class ObjectRelation(StrEnum):
    FASTENER_OF = "fastener_of"
    COVER_OF = "cover_of"
    MOUNT_OF = "mount_of"
    CABLE_TO = "cable_to"
    TOOL_FOR = "tool_for"
    PART_OF = "part_of"


type BlockingRelation = Literal[
    ObjectRelation.FASTENER_OF, ObjectRelation.COVER_OF,
    ObjectRelation.MOUNT_OF, ObjectRelation.CABLE_TO,
]
