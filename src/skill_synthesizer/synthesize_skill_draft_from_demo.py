from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from skill_format.findings import ValidationReport
from skill_recorder.demo_format.demo_manifest import ManifestData

from skill_synthesizer.generator.assemble_ir import assemble_ir
from skill_synthesizer.generator.needs_attention import AttentionItem
from skill_synthesizer.stopping import check_stop
from skill_synthesizer.synthesis_format.synced_demo import SyncedDemo
from skill_synthesizer.task_domains.known_parts import NO_PARTS, KnownParts
from skill_synthesizer.task_domains.registry import domain_for

from . import __version__
from .ai_models.call_ai_model import provider_for
from .ai_models.model_call_types import STAGE_ROLES
from .ai_models.model_provider import ModelProvider
from .ai_models.model_settings import ModelSettings
from .conditions.annotator import annotate
from .conditions.predicates import PredicateRegistry, default_registry
from .generator.write_skill_draft import write_skill_draft
from .loader.load_demo import load_synced_demo
from .loader.raw_samples import SampleReader
from .loader.sync_settings import SyncSettings
from .reasoner.reasoner_protocol import Reasoner
from .segmenter.service_clients import build_demo_understanding_clients
from .segmenter.split_demo_into_steps import SeeDoPerceiver
from .synthesis_format.perception import PerceptionSegmentation, ReasonSegmentation


def _all_backends_fake(settings: ModelSettings) -> bool:
    backends = settings.backends
    if not backends:
        return False
    return all(b.type == "fake" for b in backends.values())


_SEGMENT_ID_RE = re.compile(r"^s(\d+)$")


@dataclass(frozen=True)
class SynthesizedDraft:
    skillspec: dict[str, object]
    validation: ValidationReport
    low_confidence_items: list[str]
    needs_attention: list[AttentionItem]


class NoStepFound(ValueError):
    pass


class ReasonerSegmentationError(ValueError):
    """A reasoner's segmentation contains invalid IDs or references."""


class Orchestrator:
    """Coordinate perception, inference, and draft generation."""

    def __init__(
        self,
        model_settings: ModelSettings,
        *,
        registry: PredicateRegistry | None = None,
        reasoner: Reasoner | None = None,
        known_parts: KnownParts = NO_PARTS,
        on_progress: Callable[[str], None] | None = None,
    ) -> None:
        self.model_settings = model_settings
        self.known_parts = known_parts
        self._on_progress = on_progress
        self.registry: PredicateRegistry = (
            registry if registry is not None else default_registry()
        )
        self.reasoner: Reasoner | None = reasoner

    def _enter(self, progress: str) -> None:
        check_stop()
        if self._on_progress is not None:
            self._on_progress(progress)

    def synthesize(
        self,
        *,
        manifest: ManifestData,
        sync_settings: SyncSettings,
        reader: SampleReader | None = None,
        video_source: str | None = None,
        synced_demo: SyncedDemo | None = None,
        store_root: str | Path | None = None,
        ws_root: str | Path | None = None,
    ) -> SynthesizedDraft:
        settings = self.model_settings
        clients = build_demo_understanding_clients(settings, video_source=video_source)
        self._enter("loading")
        demo = synced_demo
        if demo is None:
            if reader is None:
                raise ValueError("synthesize requires a reader or a synchronized demonstration")
            demo = load_synced_demo(
                manifest=manifest,
                sync_settings=sync_settings,
                reader=reader,
                store_root=store_root,
                ws_root=ws_root,
            )
        else:
            # Perception reads the manifest mode while evidence records the provenance mode.
            m_mode = manifest["learning_mode"]
            p_mode = demo.provenance.learning_mode
            if m_mode != p_mode:
                raise ValueError(
                    "Learning modes must match: "
                    f"manifest={m_mode!r} provenance={p_mode!r}"
                )

        task_hint = manifest.get("task_hint") or demo.provenance.task_hint
        task_class = manifest.get("task_class") or demo.provenance.task_class
        domain = domain_for(task_class, self.known_parts)

        self._enter("splitting_steps")
        vlm = provider_for(settings, stage="perceive", role=STAGE_ROLES["perceive"])
        perceiver = SeeDoPerceiver(
            vlm=vlm,
            detector=clients.detector,
            transcriber=clients.transcriber,
            pose_tracker=clients.pose_tracker,
            hand_tracker=clients.hand_tracker,
            clip_cutter=clients.clip_cutter,
            domain=domain,
        )
        understanding = None
        perception: PerceptionSegmentation | ReasonSegmentation
        if self.reasoner is None:
            perception = perceiver.perceive(
                demo=demo,
                task_hint=task_hint,
            )
        else:
            evidence = perceiver.perceive_evidence(
                demo=demo,
                task_hint=task_hint,
            )
            self._enter("explaining_steps")
            perception, understanding = self.reasoner.reason(evidence)
            # Check reasoner references before annotation and draft generation use them.
            _validate_reasoner_segmentation(perception)

        if not perception.segments:
            raise NoStepFound("No steps were detected in the demonstration")
        if self.reasoner is None:
            self._enter("explaining_steps")
        llm_annotate = provider_for(settings, stage="annotate", role=STAGE_ROLES["annotate"])
        annotation, report = annotate(
            llm=llm_annotate,
            registry=self.registry,
            domain=domain,
            perception=perception,
            understanding=understanding,
        )

        self._enter("writing_draft")
        ir = assemble_ir(
            perception=perception,
            annotation=annotation,
            report=report,
            demo=demo,
            manifest=manifest,
        )

        synthesizer_info = self._synthesizer_info(settings, (vlm, llm_annotate))
        # Preserve the transcript so draft references can resolve cited utterances.
        generate_transcript = (
            evidence.transcript if understanding is not None else None
        )
        draft, validation, needs_attention = write_skill_draft(
            domain=domain,
            ir=ir,
            synthesizer_info=synthesizer_info,
            understanding=understanding,
            transcript=generate_transcript,
        )

        return SynthesizedDraft(
            skillspec=draft,
            validation=validation,
            low_confidence_items=_low_confidence_items(ir),
            needs_attention=needs_attention,
        )

    def _synthesizer_info(
        self,
        settings: ModelSettings,
        providers: tuple[ModelProvider, ...],
    ) -> dict[str, object]:
        """Build provenance metadata for the models used in the draft."""
        models = sorted({f"{p.backend}:{p.model}" for p in providers if getattr(p, "model", None)})
        return {
            "models": models,
            "synthesizer": {
                "name": "skill-synthesizer",
                "version": __version__,
                "profile": settings.profile,
            },
            "all_backends_fake": _all_backends_fake(settings),
        }


def _validate_reasoner_segmentation(seg: object) -> None:
    """Require consecutive segment IDs and references to existing tracks and keyframes."""
    segments = list(getattr(seg, "segments", []) or [])
    obj_ids = {o.track_id for o in getattr(seg, "objects", []) or []}
    kf_ids = {kf.id for kf in getattr(seg, "keyframes", []) or []}

    if not segments:
        raise NoStepFound("No steps were detected in the demonstration")

    seg_ids = [s.id for s in segments]
    dups = sorted({sid for sid in seg_ids if seg_ids.count(sid) > 1})
    if dups:
        raise ReasonerSegmentationError(f"Duplicate segment IDs: {dups}")
    nums: list[int] = []
    for sid in seg_ids:
        m = _SEGMENT_ID_RE.match(str(sid))
        if m is None:
            raise ReasonerSegmentationError(f"Expected a segment ID of the form sN, got {sid!r}")
        nums.append(int(m.group(1)))
    if sorted(nums) != list(range(1, len(segments) + 1)):
        raise ReasonerSegmentationError(
            f"Expected segment IDs numbered from 1 to {len(segments)}, got {sorted(seg_ids)}"
        )

    for s in segments:
        for oid in getattr(s, "object_track_ids", []) or []:
            if oid not in obj_ids:
                raise ReasonerSegmentationError(
                    f"Segment {s.id} references unknown object track {oid!r}"
                )

    for s in segments:
        for kfid in getattr(s, "keyframe_ids", []) or []:
            if kfid not in kf_ids:
                raise ReasonerSegmentationError(
                    f"Segment {s.id} references unknown keyframe {kfid!r}"
                )


def _low_confidence_items(ir: object) -> list[str]:
    """Collect low-confidence findings for the synthesis result."""
    report = getattr(ir, "report", None)
    low: list[str] = []
    for item in getattr(report, "low_confidence", None) or []:
        s = str(item)
        if s and s not in low:
            low.append(s)
    return low
