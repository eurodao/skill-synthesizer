from __future__ import annotations

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def service_version() -> str:
    """Hash the service's Python files, launcher, project metadata and lockfile."""
    root = HERE
    paths = [path for path in root.iterdir() if path.suffix == ".py"]
    paths += [root / "run.sh", root / "pyproject.toml", root / "uv.lock"]
    lines = [
        f"{path.name}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n"
        for path in sorted(paths)
    ]
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()[:12]


if __name__ == "__main__":
    print(service_version())
