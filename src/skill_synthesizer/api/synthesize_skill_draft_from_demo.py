from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from typing import TypedDict

from skill_format.path_ref import rewrite_path_fields
from skill_recorder.demo_format.demo_manifest import ManifestData, load_manifest
from skill_recorder.demo_format.validate_demo import read_validated_demo

from skill_synthesizer.ai_models.errors import ModelProviderError
from skill_synthesizer.ai_models.model_settings import DeploymentSettings, ModelSettings
from skill_synthesizer.ai_models.selection import select_for_run
from skill_synthesizer.generator.fill_in_skill_header import skill_id_for_demo
from skill_synthesizer.generator.needs_attention import AttentionItem
from skill_synthesizer.loader.ffmpeg_extractor import FfmpegUnavailableError
from skill_synthesizer.loader.sync_settings import SyncSettings
from skill_synthesizer.loader.synthetic_human import make_synthetic_human_demo, synthetic_demo_id_and_steps
from skill_synthesizer.reasoner.choose_installed_reasoner import ReasonerLoadError, build_reasoner
from skill_synthesizer.reasoner.explain_each_step import script_for_demo
from skill_synthesizer.save_skill_draft import DraftPlace, reserve_draft_place
from skill_synthesizer.segmenter.clip_cutter import ClipCutError
from skill_synthesizer.segmenter.service_clients import check_synthesis_services
from skill_synthesizer.source_readers import (
    fill_in_product_model,
    find_video,
    read_mp4,
    require_ffmpeg,
)
from skill_synthesizer.stopping import SynthesisStopped, check_stop, run_command, stop_on
from skill_synthesizer.synthesis_error import SynthesisError
from skill_synthesizer.synthesize_skill_draft_from_demo import (
    NoStepFound,
    Orchestrator,
    SynthesizedDraft,
)
from skill_synthesizer.task_domains.known_parts import KnownParts
from skill_synthesizer.task_domains.registry import domain_for
from skill_synthesizer.timeout import synthesis_deadline


class SkillDraft(TypedDict):
    skill_id: str
    version: str
    draft_file: str
    needs_attention: list[AttentionItem]


def synthesize_skill_draft_from_demo(
    demo_folder: str | Path,
    *,
    task_class: str,
    catalog: KnownParts,
    ai_models: DeploymentSettings,
    drafts_folder: str | Path,
    stop_event: Event | None = None,
    on_progress: Callable[[str], None] | None = None,
    version: str | None = None,
    allow_fake: bool = False,
) -> SkillDraft:
    demo = Path(demo_folder).absolute()
    drafts = Path(drafts_folder).absolute()
    progress = ""

    def report(current: str) -> None:
        nonlocal progress
        if current != progress:
            progress = current
            if on_progress is not None:
                on_progress(current)

    try:
        with stop_on(stop_event):
            report("loading")
            place, result, _ = _synthesize(
                manifest_file=demo / "demo_manifest.json", task_class=task_class, parts=catalog,
                ai_models=ai_models, drafts=drafts, report=report, version=version, allow_fake=allow_fake,
            )
            skill_id = result.skillspec["skill_id"]
            assert isinstance(skill_id, str)
            return {
                "skill_id": skill_id,
                "version": place.version,
                "draft_file": str(place.draft_file),
                "needs_attention": result.needs_attention,
            }
    except SynthesisStopped as exc:
        raise SynthesisError("stopped", "Synthesis stopped before saving a draft") from exc
    except NoStepFound as exc:
        raise SynthesisError("no_step_found", str(exc)) from exc
    except (ModelProviderError, ReasonerLoadError) as exc:
        raise SynthesisError("ai_model_unavailable", str(exc)) from exc
    except (FfmpegUnavailableError, ClipCutError, ValueError) as exc:
        if isinstance(exc, ValueError) and progress != "loading":
            raise
        raise SynthesisError("demo_incomplete", f"Cannot read demonstration: {demo}", [str(exc)]) from exc


def _read_demo(manifest_file: Path, task_class: str | None) -> ManifestData:
    if manifest_file.name != "demo_manifest.json":
        return load_manifest(manifest_file)
    demo = manifest_file.parent
    result = read_validated_demo(demo, run=run_command)
    check_stop()
    if isinstance(result, list):
        raise SynthesisError("demo_incomplete", f"Invalid demonstration: {demo}", result)
    if task_class is not None:
        result["task_class"] = task_class
    return result


def _synthesize(
    *,
    manifest_file: Path | None,
    task_class: str | None,
    parts: KnownParts,
    ai_models: DeploymentSettings,
    drafts: Path,
    report: Callable[[str], None] | None = None,
    timeout: float | None = None,
    n_steps: int = 5,
    seed: int = 0,
    version: str | None = None,
    allow_fake: bool = False,
) -> tuple[DraftPlace, SynthesizedDraft, ModelSettings]:
    """Share model selection, synthesis, and draft saving across entry points."""
    place = None
    reservation = ExitStack()
    try:
        with synthesis_deadline(timeout):
            check_stop()
            check_synthesis_services(ai_models, allow_fake=allow_fake)
            workspace = None
            video = None
            manifest = None
            if manifest_file is None:
                assert task_class is not None
                demo_id, n_steps = synthetic_demo_id_and_steps(task_class, n_steps, seed)
            else:
                manifest = _read_demo(manifest_file, task_class)
                demo_id = manifest["demo_id"]
                manifest = fill_in_product_model(manifest, parts.motherboards)
                video, workspace = find_video(manifest, manifest_file.parent)
                require_ffmpeg()

            domain = domain_for(manifest.get("task_class") if manifest else task_class, parts)
            domain.action_words()  # Check the catalog before reserving a draft or contacting a model.
            place = reservation.enter_context(
                reserve_draft_place(drafts, skill_id_for_demo(demo_id), version)
            )
            synthetic = None
            if manifest is None:
                assert task_class is not None
                synthetic, manifest = make_synthetic_human_demo(
                    frames_dir=place.frames_dir, task_class=task_class, language=parts.language,
                    n_steps=n_steps, seed=seed,
                )
            check_stop()
            settings = select_for_run(ai_models)
            reader = None
            if video is not None:
                reader = read_mp4(
                    video, frames_dir=place.frames_dir, max_long_edge=settings.frames.max_long_edge,
                )
            reasoner = build_reasoner(
                settings, domain=domain,
                script=script_for_demo(synthetic) if synthetic is not None else None,
            )
            result = Orchestrator(
                settings, reasoner=reasoner, known_parts=parts, on_progress=report,
            ).synthesize(
                manifest=manifest, sync_settings=SyncSettings.from_manifest(manifest),
                reader=reader, video_source=video, synced_demo=synthetic, store_root=drafts, ws_root=workspace,
            )
        rewrite_path_fields(result.skillspec, store_root=drafts, ws_root=workspace)
        check_stop()
        place.save(result.skillspec, result.needs_attention)
        check_stop()
        return place, result, settings
    except BaseException:
        if place is not None:
            place.discard()
        raise
    finally:
        reservation.close()
