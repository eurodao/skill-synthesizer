from __future__ import annotations

from pathlib import Path
from threading import Event
from typing import Annotated

import typer
from skill_format.text_translations import LANGS
from yaml import YAMLError

from skill_synthesizer.product_version import version_output

from .ai_models.errors import BackendNotAvailable, ModelProviderError, SettingsError
from .ai_models.model_call_types import STAGE_ROLES
from .ai_models.model_settings import DeploymentSettings, ModelBackendSettings, ModelSettings, default_fake_settings
from .ai_models.selection import select_for_run
from .api import TranslationError, translate_skill_text
from .api.synthesize_skill_draft_from_demo import _synthesize
from .loader.ffmpeg_extractor import FfmpegUnavailableError
from .parts_catalog import known_parts
from .reasoner.choose_installed_reasoner import ReasonerLoadError
from .segmenter.clip_cutter import ClipCutError
from .segmenter.service_clients import build_demo_understanding_clients, service_kinds_from_clients
from .stopping import SynthesisStopped, check_stop, stop_on_signals
from .synthesis_error import SynthesisError
from .synthesize_skill_draft_from_demo import NoStepFound
from .task_domains.registry import DEFAULT_TASK_CLASS
from .timeout import SynthesisTimeout
from .translator.translate_skill_text import sidecar_path_for_spec, text_leg_is_fake, translate_spec_file

app = typer.Typer(
    name="skill synth",
    help="Generate skill drafts from demonstrations and translate skill text.",
    no_args_is_help=True,
    add_completion=False,
)

STOPPED_EXIT_CODE = 130


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the version as JSON with --version.")] = False,
) -> None:
    try:
        output = version_output(
            "skill synth", package="skill-synthesizer", show_version=version, as_json=as_json,
            subcommand=ctx.invoked_subcommand,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if output is not None:
        typer.echo(output)
        raise typer.Exit()


# --------------------------------------------------------------------------- #
# synthesize
# --------------------------------------------------------------------------- #
@app.command()
def synthesize(
    drafts: Annotated[
        Path,
        typer.Option(
            "--drafts",
            help=(
                "Write drafts to <skill_id>/<version>.json, alongside screenshots and translations. "
                "Automatic versions are based on drafts in this directory."
            ),
        ),
    ],
    catalog: Annotated[Path | None, typer.Option("--catalog")] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Run the pipeline with simulated backends and a synthetic demonstration."),
    ] = False,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", "-m", help="DemoManifest path (JSON or YAML). Required outside a dry run."),
    ] = None,
    model_settings: Annotated[
        Path | None,
        typer.Option(
            "--model-settings",
            "-c",
            help="Model settings YAML. Required for real synthesis.",
        ),
    ] = None,
    model_policy: Annotated[Path | None, typer.Option("--model-policy")] = None,
    allow_fake: Annotated[
        bool,
        typer.Option(
            "--allow-fake",
            help="Allow simulated models and services when processing a recording.",
        ),
    ] = False,
    version: Annotated[
        str | None,
        typer.Option("--version", help="Draft version in X.Y.Z format. An existing version is never overwritten."),
    ] = None,
    task_class: Annotated[
        str, typer.Option("--task-class", help="Task class for the synthetic demonstration.")
    ] = DEFAULT_TASK_CLASS,
    n_steps: Annotated[int, typer.Option("--n-steps", help="Number of steps in the synthetic demonstration.")] = 5,
    seed: Annotated[int, typer.Option("--seed", help="Random seed for reproducible synthetic demonstrations.")] = 0,
    timeout: Annotated[
        float | None,
        typer.Option(
            "--timeout", min=0.001, help="Time limit in seconds for the entire synthesis. Omit for unlimited time.",
        ),
    ] = None,
) -> None:
    """Generate a skill draft, screenshots, and translations."""
    if not dry_run and manifest is None:
        raise typer.BadParameter("Specify a DemoManifest with --manifest or use --dry-run.")
    place = None
    try:
        with stop_on_signals() as event:
            try:
                parts = known_parts(catalog)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                raise typer.BadParameter(str(exc)) from exc

            if dry_run:
                if model_settings is not None:
                    try:
                        ModelBackendSettings.from_yaml(model_settings)
                    except (SettingsError, OSError, ValueError, YAMLError) as exc:
                        raise typer.BadParameter(str(exc)) from exc
                models = dry_run_settings().as_deployment()
            else:
                models = (
                    DeploymentSettings.from_yaml(model_settings, model_policy)
                    if model_settings is not None else default_fake_settings().as_deployment()
                )

            place, result, settings = _synthesize(
                manifest_file=manifest.absolute() if manifest and not dry_run else None,
                task_class=task_class if dry_run else None, parts=parts,
                ai_models=models, drafts=drafts.absolute(),
                timeout=timeout, n_steps=n_steps, seed=seed, version=version, allow_fake=allow_fake or dry_run,
            )
            draft_file = place.draft_file
            if not dry_run and (fakes := _fake_backends(settings)):
                typer.echo(
                    f"Simulated backends: {', '.join(fakes)}. The draft is for testing only.", err=True,
                )
            typer.echo(draft_file.read_text(encoding="utf-8").rstrip("\n"))
            typer.echo(f"# Draft: {draft_file} ({len(result.needs_attention)} review notes)", err=True)
            ok = result.validation.ok
            typer.echo(
                f"# job_outcome={'DONE' if ok else 'NEEDS_REVIEW'} validate_ok={ok} "
                f"low_confidence={len(result.low_confidence_items)}", err=True,
            )
            for error in result.validation.errors:
                typer.echo(f"Format check failed at {error.pointer or '-'}: {error.message}", err=True)
            check_stop()
            _translate_draft(draft_file, settings, event)
            check_stop()
    except SynthesisStopped as exc:
        if place is not None:
            sidecar_path_for_spec(place.draft_file).unlink(missing_ok=True)
            place.discard()
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=STOPPED_EXIT_CODE) from exc
    except SynthesisTimeout as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=124) from exc
    except (SynthesisError, ReasonerLoadError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except (
        ModelProviderError, NoStepFound, TranslationError, FfmpegUnavailableError, ClipCutError,
        OSError, YAMLError,
    ) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    raise typer.Exit(code=0 if ok else 1)


def dry_run_settings() -> ModelSettings:
    base = default_fake_settings()
    return base.model_copy(update={"stage_overrides": {"reason": base.default}})


def _fake_backends(settings: ModelSettings) -> list[str]:
    """List the simulated models and services used for this run."""
    models = {
        "default": settings.resolve(),
        **{f"role:{role}": settings.resolve(role=role) for role in settings.roles},
        **{f"stage:{stage}": settings.resolve(stage=stage) for stage in settings.stage_overrides},
    }
    kinds: dict[str, str] = {name: backend.type for name, (_, backend) in models.items()}
    kinds.update(service_kinds_from_clients(build_demo_understanding_clients(settings)))
    _, perceive = settings.resolve(stage="perceive", role=STAGE_ROLES["perceive"])
    if perceive.type != "fake" and not perceive.video:
        kinds.pop("clip")
    return sorted(name for name, kind in kinds.items() if kind == "fake")


def _translate_draft(draft_file: Path, settings: ModelSettings, event: Event) -> None:
    if text_leg_is_fake(settings):
        typer.echo("# Translations skipped because the text model is simulated", err=True)
        return
    models = settings.as_deployment()
    try:
        for language in LANGS:
            check_stop()
            translation = translate_skill_text(
                draft_file, language, ai_models=models, stop_event=event,
            )
    except SynthesisError as exc:
        if exc.code == "stopped":
            raise SynthesisStopped(exc.message) from exc
        raise TranslationError(exc.message) from exc
    typer.echo(f"# Translations: {translation['translation_file']}", err=True)


@app.command("translate")
def translate_cmd(
    model_settings: Annotated[Path, typer.Option("--model-settings", help="Model settings YAML.")],
    spec: Annotated[Path, typer.Option("--spec", help="SkillSpec JSON file. Translations are saved alongside it.")],
    model_policy: Annotated[
        Path | None, typer.Option("--model-policy", help="Policy governing which backends may be used.")
    ] = None,
) -> None:
    """Translate SkillSpec text to en, fr, and zh-Hant and save it alongside the draft."""
    try:
        with stop_on_signals():
            settings = select_for_run(DeploymentSettings.from_yaml(model_settings, model_policy))
            written = translate_spec_file(spec, settings)
    except SynthesisStopped as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=STOPPED_EXIT_CODE) from exc
    except (
        TranslationError, BackendNotAvailable, SettingsError, OSError, ValueError, YAMLError,
    ) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(str(written))


if __name__ == "__main__":  # pragma: no cover - module entry point
    app()
