from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from skill_synthesizer.product_version import version_output

from . import doctor as doctor_mod
from .errors import BackendNotAvailable, SettingsError
from .model_settings import DeploymentSettings, default_fake_settings

app = typer.Typer(
    name="skill probe",
    help="Check the local environment and model connectivity.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the version as JSON with --version.")] = False,
) -> None:
    try:
        output = version_output(
            "skill probe", package="skill-synthesizer", show_version=version, as_json=as_json,
            subcommand=ctx.invoked_subcommand,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if output is not None:
        typer.echo(output)
        raise typer.Exit()


def _die(message: str, *, code: int = 2) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(code=code)


@app.command("doctor")
def doctor(
    model_settings: Annotated[
        Path | None,
        typer.Option(
            "--model-settings",
            "-c",
            help="Model settings YAML. Defaults to simulated backends.",
        ),
    ] = None,
    model_policy: Annotated[Path | None, typer.Option("--model-policy")] = None,
    offline: Annotated[
        bool,
        typer.Option(
            "--offline",
            help="Skip network checks. Local configuration errors still produce a nonzero exit.",
        ),
    ] = False,
) -> None:
    """Check FFmpeg, model settings, and service connectivity."""
    source = "default_fake" if model_settings is None else "flag"
    settings = _load_settings(model_settings, model_policy)
    try:
        report = doctor_mod.diagnose(settings, settings_source=source, offline=offline)
    except BackendNotAvailable as exc:
        _die(f"Error: {exc}", code=1)
    payload = doctor_mod.json_payload(report)
    try:
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    except ValueError as exc:
        _die(f"Error: doctor output contains a nonfinite value: {exc}")
    typer.echo(text)
    typer.echo(doctor_mod.format_human(report), err=True)
    raise typer.Exit(code=doctor_mod.exit_code(report))


def _load_settings(model_settings: Path | None, model_policy: Path | None) -> DeploymentSettings:
    if model_settings is None:
        return default_fake_settings().as_deployment()
    import yaml  # Only load YAML support when a configuration was supplied.

    try:
        return DeploymentSettings.from_yaml(model_settings, model_policy)
    except yaml.YAMLError as exc:
        _die(f"Error: invalid YAML in model settings {model_settings}: {exc}")
    except (OSError, SettingsError) as exc:
        _die(f"Error: could not read model settings {model_settings}: {exc}")


if __name__ == "__main__":  # pragma: no cover
    app()
