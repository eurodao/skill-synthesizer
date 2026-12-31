"""SkillSpec 0.3 fields. Validation preserves numeric representations and omitted fields."""

from enum import StrEnum
from typing import Annotated, Literal, NotRequired, TypedDict

from pydantic import ConfigDict, Field, with_config
from pydantic.json_schema import SkipJsonSchema

from .terms import (
    CONTENT_HASH_PATTERN,
    ActionResult,
    ObjectId,
    ObjectRelation,
    OnFailure,
    PartTypeId,
    ProductModelId,
    SkillId,
    StepId,
)

SKILL_ID_PATTERN = r"^[a-z0-9][a-z0-9._-]{2,63}$"

# Shared name length limit for synthesis and review.
MAX_NAME_LENGTH = 120

# Keep origin fixed. Record a person's confirmation in confirmed_by and confirmed_at.
Origin = Literal["template", "inferred", "operator"]

CheckMethod = Literal["vision", "force_torque", "tf", "joint_state", "audio", "manual", "compute"]

PredicateOperator = Literal["==", "!=", ">", ">=", "<", "<=", "exists", "not_exists"]

SpatialRelation = Literal["on", "under", "beside", "corner_of", "near", "inside"]


class ReviewStatus(StrEnum):
    DRAFT = "draft"
    IN_REVIEW = "in_review"
    APPROVED = "approved"
    REJECTED = "rejected"


class ValidationEventType(StrEnum):
    IMPORTED = "imported"
    SUBMITTED = "submitted"
    EDITED = "edited"
    APPROVED = ReviewStatus.APPROVED.value
    NEEDS_REVISION = "needs_revision"
    REJECTED = ReviewStatus.REJECTED.value
    REOPENED = "reopened"
    PLAYED = "played"
    CONFIRMED = "confirmed"
    COUNTED = "counted"
    WITHDRAWN = "withdrawn"


BoardStatus = Literal["exact", "corrected", "ambiguous", "not_in_library"]


class Synthesizer(TypedDict):
    name: NotRequired[str]
    version: NotRequired[str]
    profile: NotRequired[
        Annotated[
            str,
            Field(description=("Deployment profile: sovereign, balanced, or max_quality.")),
        ]
    ]
    models: NotRequired[list[str]]
    generated_at: NotRequired[Annotated[str, Field(json_schema_extra={"format": "date-time"})]]
    run_id: NotRequired[
        Annotated[
            str, Field(description="Synthesis run identifier found in older drafts.")
        ]
    ]


class Frames(TypedDict):
    # Read saved frame metadata without depending on the recording package.
    base: NotRequired[str]
    tool: NotRequired[str]
    camera_optical: NotRequired[str]


class ClockSync(TypedDict):
    authority: NotRequired[Annotated[str, Field(description="For example, header_stamp.")]]
    source: NotRequired[Annotated[str, Field(description="For example, ptp or ntp.")]]
    max_skew_ms: NotRequired[float]


class Source(TypedDict):
    """Recording provenance, including the recorder, synthesizer, operator, frames, and clock."""

    learning_mode: Annotated[
        Literal["seedo", "teleoperation"],
        Field(
            description=(
                "Required learning mode from "
                "demo_manifest.learning_mode."
            )
        ),
    ]
    bag_path: Annotated[str, Field(description="Recording path.")]
    recorder: Annotated[str, Field(description="Recorder name.")]
    recorded_at: Annotated[
        str, Field(description="Demonstration recording time.", json_schema_extra={"format": "date-time"})
    ]
    demo_origin: NotRequired[
        Annotated[
            str, Field(description="Origin of the demonstration. Approval requires recorded.")
        ]
    ]
    bag_uri: NotRequired[Annotated[str, Field(json_schema_extra={"format": "uri"})]]
    demo_id: NotRequired[
        Annotated[str, Field(description="Demonstration identifier from demo_manifest.demo_id.")]
    ]
    recorder_version: NotRequired[str]
    operator_id: NotRequired[Annotated[str, Field(description="Identifier of the demonstration operator.")]]
    synthesizer: NotRequired[
        Annotated[Synthesizer, Field(description="Synthesizer and models used to generate the draft.")]
    ]
    topics: NotRequired[
        Annotated[
            list[str],
            Field(
                description=(
                    "ROS topics from the recording manifest's "
                    "streams[].topic entries."
                )
            ),
        ]
    ]
    frames: NotRequired[
        Annotated[Frames, Field(description="Coordinate frames used by the demonstration and predicate checks.")]
    ]
    clock_sync: NotRequired[Annotated[ClockSync, Field(description="Clock synchronization information for replay.")]]


class Check(TypedDict):
    method: CheckMethod
    topic: NotRequired[
        Annotated[
            str,
            Field(
                description=(
                    "Canonical role (color, depth, camera_info, tf, tf_static, "
                    "joint_states, wrench, gripper, or audio). "
                    "The workcell configuration maps this role to a ROS topic."
                )
            ),
        ]
    ]
    frames: NotRequired[
        Annotated[
            list[str],
            Field(
                description="Coordinate frames used for TF, depth, or position checks, such as [base_link, tool0]."
            ),
        ]
    ]
    executable: NotRequired[
        Annotated[
            bool,
            Field(
                description="Set false if this condition requires human confirmation.",
                default=True,
            ),
        ]
    ]
    detail: NotRequired[str]


@with_config(ConfigDict(json_schema_extra={"dependentRequired": {"value": ["operator"]}}))
class Predicate(TypedDict):
    """A predicate used in a precondition, postcondition, or variation."""

    id: Annotated[str, Field(description="Unique condition identifier.")]
    predicate: Annotated[
        str, Field(description="Predicate name, such as is_removed, remaining_screws, or is_grasped.")
    ]
    description: Annotated[str, Field(description="Explanation of the condition in natural language.")]
    args: NotRequired[
        Annotated[
            list[str],
            Field(default_factory=list, description="Predicate operands. Object operands refer to objects[].id."),
        ]
    ]
    operator: NotRequired[
        Annotated[PredicateOperator, Field(description="Comparison operator. Optional for Boolean predicates.")]
    ]
    value: NotRequired[
        Annotated[
            str | SkipJsonSchema[int] | float | bool | None,
            Field(description="Expected value. Requires operator."),
        ]
    ]
    check: NotRequired[Annotated[Check, Field(description="How to verify the condition.")]]
    origin: NotRequired[
        Annotated[
            Origin,
            Field(
                description=(
                    "Fixed origin of the condition: template for a rule, inferred for synthesis, "
                    "or operator for a person."
                ),
                default="inferred",
            ),
        ]
    ]
    confirmed_by: NotRequired[Annotated[str, Field(description="Person who confirmed this condition.")]]
    confirmed_at: NotRequired[Annotated[str, Field(json_schema_extra={"format": "date-time"})]]


class ParameterSource(TypedDict):
    document: NotRequired[str]
    measured_by: NotRequired[str]
    measured_at: NotRequired[Annotated[str, Field(json_schema_extra={"format": "date-time"})]]


class Adjustable(TypedDict):
    """An adjustable number or option. Approval requires a source for numbers with units."""

    type: Literal["number", "integer", "string", "boolean", "enum", "vector3", "pose"]
    description: str
    unit: NotRequired[Annotated[str, Field(description="Unit such as mm, deg, N, s, or mm/s.")]]
    default: NotRequired[object]
    min: NotRequired[float]
    max: NotRequired[float]
    enum: NotRequired[list[object]]
    safety_ref: NotRequired[Annotated[str, Field(description="Identifier of the applicable safety rule.")]]
    adjustable_by: NotRequired[
        Annotated[
            Literal["operator", "synthesizer", "runtime"],
            Field(json_schema_extra={"default": "operator"}),
        ]
    ]
    source: NotRequired[Annotated[ParameterSource, Field(description="Measurement author and source.")]]


class Variation(TypedDict):
    """An alternative procedure or parameter override for a given condition."""

    id: str
    condition: Predicate
    description: Annotated[str, Field(description="How to handle this situation, in natural language.")]
    parameter_overrides: NotRequired[
        Annotated[
            dict[str, object],
            Field(
                description=(
                    "Parameter overrides keyed by name, resolved against parameters.adjustable "
                    "on the step or the skill."
                )
            ),
        ]
    ]


class Parameters(TypedDict):
    """Adjustable parameters and conditional variations."""

    adjustable: NotRequired[
        Annotated[dict[str, Adjustable], Field(description="Adjustable parameters keyed by name.")]
    ]
    variations: NotRequired[
        Annotated[list[Variation], Field(description="Variations for specific conditions.")]
    ]


class Role(TypedDict):
    relation: Annotated[ObjectRelation, Field(description="Type of relationship.")]
    of: Annotated[
        str,
        Field(
            description=(
                "Target object identifier. The relations fastener_of, cover_of, mount_of, "
                "and cable_to require an ID from objects[]."
            ),
            min_length=1,
        ),
    ]


class Cardinality(TypedDict):
    observed: Annotated[int, Field(description="Number actually observed during the demonstration.", ge=0)]
    completeness: Literal["partial", "complete", "unknown"]
    expected: NotRequired[
        Annotated[
            Annotated[int, Field(ge=0)] | None, Field(description="Expected count, entered or confirmed by a person.")
        ]
    ]


class Spatial(TypedDict):
    relation: SpatialRelation
    of: Annotated[
        str, Field(description="Reference object, given as an objects[].id or name.", min_length=1)
    ]
    detail: NotRequired[Annotated[str, Field(description="Spatial description in natural language.")]]


class Grounding(TypedDict):
    """Reviewable evidence about an object."""

    evidence_refs: Annotated[
        list[str],
        Field(
            description=(
                "Evidence identifiers that resolve to entries in this specification, "
                "such as references or steps."
            ),
            min_length=1,
        ),
    ]
    role: NotRequired[
        Annotated[Role, Field(description="Controlled relationship to another object or concept.")]
    ]
    cardinality: NotRequired[
        Annotated[
            Cardinality,
            Field(
                description=(
                    "Record only observed counts. A person must supply or confirm the expected count."
                )
            ),
        ]
    ]
    spatial: NotRequired[
        Annotated[Spatial, Field(description="Relative spatial description.")]
    ]
    visual_hint: NotRequired[
        Annotated[str, Field(description="Editable appearance description from a vision model.")]
    ]
    reference_ids: NotRequired[
        Annotated[
            list[str],
            Field(
                description="Frame reference identifiers from references[].id (kf-*).",
                json_schema_extra={"uniqueItems": True},
            ),
        ]
    ]


@with_config(ConfigDict(json_schema_extra={"dependentRequired": {"grounding": ["origin"]}}))
class SkillObject(TypedDict):
    """One object in the skill."""

    id: Annotated[
        ObjectId, Field(description="Unique object identifier within this skill.", pattern="^o-[a-z0-9-]+$")
    ]
    type_id: Annotated[
        PartTypeId | None,
        Field(
            description="Part type identifier from the catalog. A null value requires resolution before approval.",
            json_schema_extra={"minLength": 1},
        ),
    ]
    name: NotRequired[Annotated[str, Field(description="Human-readable object name.")]]
    type: NotRequired[
        Annotated[
            Literal["tool", "part", "fixture", "consumable", "surface"],
            Field(description="Object category."),
        ]
    ]
    track_ids: NotRequired[
        Annotated[
            list[Annotated[str, Field(pattern="^obj-[0-9]+$")]],
            Field(
                description="Demonstration track identifiers (obj-N), scoped to this recording.",
                json_schema_extra={"uniqueItems": True},
            ),
        ]
    ]
    grounding: NotRequired[Grounding]
    origin: NotRequired[
        Annotated[
            Origin,
            Field(
                description=(
                    "Fixed origin: template, inferred, or operator. Required when grounding is present."
                )
            ),
        ]
    ]
    confirmed_by: NotRequired[Annotated[str, Field(description="Identifier of the person who confirmed this object.")]]
    confirmed_at: NotRequired[Annotated[str, Field(json_schema_extra={"format": "date-time"})]]


class InstanceHint(TypedDict):
    text: Annotated[str, Field(min_length=1)]
    evidence_refs: Annotated[list[str], Field(min_length=1)]


class Applicability(TypedDict):
    """Product applicability, including category, instance clues, and confirmation."""

    origin: Annotated[
        Origin, Field(description="Fixed origin: template, inferred, or operator.")
    ]
    category: NotRequired[
        Annotated[str, Field(description="Applicable product category from the task's product categories.")]
    ]
    instance_hints: NotRequired[
        Annotated[
            list[InstanceHint], Field(description="Observable instance clues with evidence references.")
        ]
    ]
    layout_style: NotRequired[str]
    distinguishing_features: NotRequired[list[str]]
    confirmed_by: NotRequired[Annotated[str, Field(description="Person who confirmed applicability.")]]
    confirmed_at: NotRequired[Annotated[str, Field(json_schema_extra={"format": "date-time"})]]


class Demonstration(TypedDict):
    origin: Literal["operator"]
    declared_by: Annotated[str, Field(min_length=1)]
    declared_at: Annotated[str, Field(json_schema_extra={"format": "date-time"})]


class Product(TypedDict):
    brand: Annotated[str, Field(description="Canonical brand name, preserved verbatim.", min_length=1)]
    model: Annotated[str, Field(description="Canonical model name, preserved verbatim.", min_length=1)]
    demos: Annotated[list[Demonstration], Field(min_length=1)]
    product_model_id: NotRequired[
        Annotated[
            ProductModelId | None,
            Field(description="Catalog product model identifier. Populated for exact or corrected matches."),
        ]
    ]
    board_status: NotRequired[
        Annotated[BoardStatus, Field(description="Board match status from the catalog.")]
    ]


type DemonstratedOn = Annotated[
    list[Product],
    Field(
        description=(
            "Nonempty list of boards on which this skill was demonstrated, as declared by a person. "
            "Omit when undeclared."
        ),
        min_length=1,
    ),
]


class TimeRange(TypedDict):
    # A stored reference may omit either endpoint.
    start: NotRequired[float]
    end: NotRequired[float]


class Reference(TypedDict):
    """A supporting resource."""

    id: str
    kind: Literal[
        "keyframe", "bag_segment", "video_clip", "document", "image", "point_cloud", "transcript"
    ]
    uri: str
    step_id: NotRequired[Annotated[StepId, Field(description="Related step identifier, when applicable.")]]
    time_range: NotRequired[Annotated[TimeRange, Field(description="Time range in the recording, in seconds.")]]
    caption: NotRequired[str]


type Postcondition = Annotated[
    Predicate,
    Field(
        description="Conditions expected after the step. The action catalog defines the action result.",
        json_schema_extra={
            "properties": {
                "predicate": {
                    "not": {
                        "enum": [
                            *ActionResult,
                            "fastener_removed",
                            "detached",
                            "disconnected",
                        ]
                    }
                }
            }
        },
    ),
]


class StepDescription(TypedDict):
    what: str
    why: NotRequired[str]
    how: NotRequired[str]


class VideoRange(TypedDict):
    start_ms: Annotated[int, Field(ge=0)]
    end_ms: Annotated[int, Field(ge=1)]


class SkillStep(TypedDict):
    """One skill step."""

    id: Annotated[StepId, Field(description="Unique step identifier, such as s1.", min_length=1)]
    name: Annotated[str, Field(max_length=MAX_NAME_LENGTH)]
    description: Annotated[StepDescription, Field(description="Natural-language explanation of what, why, and how.")]
    action: Annotated[
        str | None, Field(description="Catalog action identifier. A null value requires resolution before approval.")
    ]
    target_object_id: Annotated[
        ObjectId | None,
        Field(description="Target objects[].id. A null value requires resolution before approval."),
    ]
    video_range: Annotated[VideoRange, Field(description="Step interval in integer milliseconds.")]
    preconditions: NotRequired[list[Predicate]]
    postconditions: NotRequired[list[Postcondition]]
    parameters: NotRequired[Parameters]
    on_failure: NotRequired[
        Annotated[
            OnFailure,
            Field(
                description="What to do if the step fails.",
                json_schema_extra={"default": OnFailure.REQUEST_PERSON.value},
            ),
        ]
    ]
    references: NotRequired[Annotated[list[str], Field(description="Related references[].id entries.")]]
    confirmed_by: NotRequired[
        Annotated[str, Field(description="Person who reviewed this section of the recording. Required for approval.")]
    ]
    confirmed_at: NotRequired[Annotated[str, Field(json_schema_extra={"format": "date-time"})]]


class Comment(TypedDict):
    by: NotRequired[str]
    at: NotRequired[Annotated[str, Field(json_schema_extra={"format": "date-time"})]]
    target: NotRequired[Annotated[str, Field(description="Step identifier or field path.")]]
    text: NotRequired[str]
    resolved: NotRequired[bool]


class Change(TypedDict):
    at: Annotated[str, Field(json_schema_extra={"format": "date-time"})]
    by: str
    action: Literal[
        "created", ValidationEventType.EDITED, ValidationEventType.APPROVED,
        ValidationEventType.REJECTED, ValidationEventType.REOPENED,
    ]
    note: NotRequired[str]


@with_config(
    ConfigDict(
        json_schema_extra={
            "allOf": [
                {
                    "if": {
                        "properties": {"status": {"const": ReviewStatus.APPROVED.value}},
                        "required": ["status"],
                    },
                    "then": {
                        "required": [
                            "status",
                            "validated_by",
                            "validated_at",
                            "signature",
                            "review_method",
                        ]
                    },
                }
            ]
        }
    )
)
class ReviewData(TypedDict):
    """Review status and approval details."""

    status: Annotated[
        ReviewStatus,
        Field(
            description=(
                "Review status: draft, in_review, approved, or rejected. "
                "A request for revision returns the skill to draft "
                "with unresolved comments."
            )
        ),
    ]
    review_method: NotRequired[
        Annotated[
            Literal["person", "auto", "fixture"],
            Field(description="Review method. Required for approval and covered by the signature."),
        ]
    ]
    validated_by: NotRequired[Annotated[str, Field(description="Approver identifier. Required for approval.")]]
    validated_at: NotRequired[Annotated[str, Field(json_schema_extra={"format": "date-time"})]]
    signature: NotRequired[
        Annotated[str, Field(description="Approval hash or digital signature. Required for approval.")]
    ]
    revision: NotRequired[Annotated[int, Field(description="Number of review revisions.", ge=0)]]
    comments: NotRequired[list[Comment]]
    change_log: NotRequired[list[Change]]


class DraftCount(TypedDict):
    object_id: Annotated[
        ObjectId, Field(description="Fastener identifier from objects[].id.", min_length=1)
    ]
    count: Annotated[int, Field(description="Total count of fasteners of the same type securing the same part.", ge=0)]
    counted_by: NotRequired[str]
    counted_at: NotRequired[Annotated[str, Field(json_schema_extra={"format": "date-time"})]]


class Description(TypedDict):
    what: Annotated[str, Field(min_length=1)]
    when: Annotated[str, Field(min_length=1)]
    summary: NotRequired[str]


class SkillData(TypedDict):
    schema_version: Annotated[
        Literal["0.3"], Field(description="Version of the SkillSpec format.")
    ]
    skill_id: Annotated[
        SkillId,
        Field(description="Globally unique skill identifier (slug).", pattern=SKILL_ID_PATTERN)
    ]
    name: Annotated[
        str, Field(description="Human-readable skill name.", max_length=MAX_NAME_LENGTH, min_length=1)
    ]
    version: Annotated[
        str,
        Field(description="Semantic version of the skill content.", pattern="^\\d+\\.\\d+\\.\\d+$"),
    ]
    description: Annotated[
        Description,
        Field(
            description=(
                "Summary of what the skill does and when to use it."
            )
        ),
    ]
    task_class: Annotated[
        str,
        Field(
            description="Task class used to select actions, safety rules, and product categories.",
            min_length=1,
        ),
    ]
    source: Source
    safety_rules_version: Annotated[
        str,
        Field(
            description="SHA-256 identifier of the safety rules used by this skill.",
            pattern=CONTENT_HASH_PATTERN,
        ),
    ]
    applicability: Annotated[Applicability, Field(description="Product applicability.")]
    objects: Annotated[list[SkillObject], Field(description="Objects in the skill, each with a unique identifier.")]
    steps: Annotated[list[SkillStep], Field(description="Steps in execution order.", min_length=1)]
    review: ReviewData
    labels: NotRequired[
        Annotated[
            list[str],
            Field(
                description="Tags for search and classification.", json_schema_extra={"uniqueItems": True}
            ),
        ]
    ]
    demonstrated_on: NotRequired[DemonstratedOn]
    release_counts: NotRequired[
        Annotated[
            list[DraftCount],
            Field(
                description=(
                    "One entry per fastener. Fasteners of the same type securing the same item "
                    "share a total confirmed during review."
                )
            ),
        ]
    ]
    parameters: NotRequired[
        Annotated[Parameters, Field(description="Skill-level parameters shared by steps.")]
    ]
    references: NotRequired[
        Annotated[
            list[Reference],
            Field(description="Supporting resources, such as keyframes, recording excerpts, or external documents."),
        ]
    ]
