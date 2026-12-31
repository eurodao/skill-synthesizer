"""Read-only product identity shared by the public product CLIs (stdlib only)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tomllib
from importlib import metadata
from pathlib import Path


def package_version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "0.0.0+local"


def _source_root() -> Path | None:
    """Recognize only this package's fixed source layout, including worktrees."""
    try:
        parents = Path(__file__).resolve().parents
        if parents[0].name != "skill_synthesizer" or parents[1].name != "src":
            return None
        package = parents[2]
        with (package / "pyproject.toml").open("rb") as stream:
            project = tomllib.load(stream).get("project")
        if not isinstance(project, dict) or project.get("name") != "skill-synthesizer":
            return None
        return package
    except (IndexError, OSError, ValueError, RuntimeError):
        # Shallow/invalid paths, unreadable files and malformed TOML are not a checkout.
        pass
    return None


def _git_state() -> tuple[str | None, bool | None]:
    root = _source_root()
    if root is None:
        return None, None
    # A caller's repository overrides must not redirect git away from our source.
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    env.update(GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0")

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), "-c", "core.fsmonitor=false", *args],
            capture_output=True, text=True, check=True, timeout=5, env=env,
        ).stdout

    try:
        # A source tree can be nested in an unrelated checkout.
        git("ls-files", "--error-unmatch", "--", "pyproject.toml")
        head = git("rev-parse", "HEAD").strip()
        if re.fullmatch(r"[0-9a-fA-F]{40}", head) is None:
            return None, None
        status = git("status", "--porcelain", "--untracked-files=no", "--no-renames")
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        return None, None
    return head, bool(status.strip())


def version_info(package: str) -> dict[str, str | bool | None]:
    """Return the four-field product identity without requiring an installed package or git."""
    git_sha, dirty = _git_state()
    return {
        "product": "skill", "version": package_version(package),
        "git_sha": git_sha, "dirty": dirty,
    }


def version_output(
    cli_name: str, *, package: str, show_version: bool, as_json: bool, subcommand: str | None,
) -> str | None:
    """Validate top-level flags and format output; leave CLI exit/error handling to Typer."""
    if as_json and not show_version:
        raise ValueError("--json requires --version.")
    if show_version and subcommand is not None:
        raise ValueError("--version cannot be used with a subcommand.")
    if not show_version:
        return None
    if as_json:
        return json.dumps(version_info(package))
    return f"{cli_name} {package_version(package)}"
