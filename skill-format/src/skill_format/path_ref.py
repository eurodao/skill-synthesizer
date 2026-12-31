"""Encode file locations as store://, ws://, or sha256: references."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlparse

from .terms import SHA256_HEX

PREFIX_STORE = "store://"
PREFIX_WS = "ws://"
PREFIX_SHA256 = "sha256:"

PATH_FIELD_KEYS: frozenset[str] = frozenset(
    {
        "uri",
        "bag_uri",
        "bag_path",
        "manifest_path",
        "out_path",
        "frames_dir",
    }
)
_NON_FS_SCHEMES: frozenset[str] = frozenset(
    {
        "bag",
        "frame",
        "clip",
        "http",
        "https",
        "data",
        "mailto",
        "s3",
        "redis",
        "ws",  # the websocket scheme, not our ws:// record prefix (handled first)
        "wss",
    }
)


class PathRefError(ValueError):
    """A path reference is malformed or escapes its root."""


def _posix_rel(rel: str, *, kind: str) -> str:
    text = rel.replace("\\", "/").strip()
    if not text or text.startswith("/"):
        raise PathRefError(f"{kind} ref must be a relative path, got {rel!r}")
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise PathRefError(f"{kind} ref must not contain '..': {rel!r}")
    if not parts:
        raise PathRefError(f"{kind} ref is empty")
    return "/".join(parts)


def encode_store(rel: str) -> str:
    return PREFIX_STORE + _posix_rel(rel, kind="store")


def encode_ws(rel: str) -> str:
    return PREFIX_WS + _posix_rel(rel, kind="ws")


def encode_sha256(digest: str) -> str:
    hex_d = digest.strip().lower()
    if not re.fullmatch(SHA256_HEX, hex_d):
        raise PathRefError(f"sha256 digest must be 64 lowercase hex chars, got {digest!r}")
    return PREFIX_SHA256 + hex_d


def is_store_ref(value: str) -> bool:
    return value.startswith(PREFIX_STORE)


def is_ws_ref(value: str) -> bool:
    return value.startswith(PREFIX_WS)


def is_sha256_ref(value: str) -> bool:
    return value.startswith(PREFIX_SHA256)


def is_prefixed_ref(value: str) -> bool:
    return is_store_ref(value) or is_ws_ref(value) or is_sha256_ref(value)


def _scheme_of(value: str) -> str:
    if "://" in value:
        return value.split("://", 1)[0].lower()
    if ":" in value and not value.startswith("/"):
        return value.split(":", 1)[0].lower()
    return ""


def is_non_file_scheme(value: str) -> bool:
    """True for virtual URIs that are not filesystem paths (bag://, frame://, …)."""
    if is_prefixed_ref(value) or value.startswith("file:"):
        return False
    scheme = _scheme_of(value)
    if not scheme:
        return False
    if scheme == "sha256":
        return False
    return scheme in _NON_FS_SCHEMES or scheme not in {"", "file", "store", "ws"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_under(path: Path, root: Path) -> str | None:
    """Return a ``..``-free posix rel if resolved ``path`` is inside resolved ``root``.

    Uses ``Path.is_relative_to`` on ``resolve()`` results only — no suffix guessing.
    """
    if root is None or path is None:
        return None
    try:
        resolved = Path(path).resolve(strict=False)
        base = Path(root).resolve(strict=False)
    except OSError:
        return None
    if not resolved.is_relative_to(base):
        return None
    rel = resolved.relative_to(base)
    if ".." in rel.parts or rel.as_posix() in (".", ""):
        return None
    return rel.as_posix()


def _file_uri_to_path(value: str) -> Path | None:
    parsed = urlparse(value)
    if parsed.scheme != "file":
        return None
    if parsed.netloc not in ("", "localhost", "127.0.0.1"):
        return None
    path = unquote(parsed.path or "")
    return Path(path) if path else None


# --------------------------------------------------------------------------- #
# encode
# --------------------------------------------------------------------------- #
def encode_record_path(
    path: str | Path,
    *,
    store_root: str | Path | None = None,
    ws_root: str | Path | None = None,
) -> str:
    """Turn a filesystem path into ``store://`` / ``ws://`` / ``sha256:``.

    Already-prefixed refs and non-file URI schemes are returned unchanged.
    Absolute paths whose file is gone (and that are not under store/ws) stay
    as the original string so we never invent a location.
    """
    if isinstance(path, Path):
        raw = str(path)
        p = path
    else:
        raw = str(path).strip()
        p = Path(raw)
    if not raw:
        return raw
    if is_prefixed_ref(raw):
        return raw
    if raw.startswith("file:"):
        converted = _file_uri_to_path(raw)
        if converted is None:
            return raw
        return encode_record_path(converted, store_root=store_root, ws_root=ws_root)
    if is_non_file_scheme(raw):
        return raw

    # Encode the file path while preserving the virtual frame fragment.
    if "#" in raw:
        base, frag = raw.split("#", 1)
        if base and not is_prefixed_ref(base) and not is_non_file_scheme(base):
            encoded = encode_record_path(base, store_root=store_root, ws_root=ws_root)
            return f"{encoded}#{frag}"

    store = Path(store_root) if store_root is not None else None
    ws = Path(ws_root) if ws_root is not None else None

    # Already-relative strings stay relative (or gain ws:// / store:// if they
    # exist under those roots). Never hash a relative path — it is already portable.
    if not p.is_absolute() and not raw.startswith("/"):
        if ".." in p.parts:
            return raw
        rel = p.as_posix()
        if store is not None and (store / p).exists():
            return encode_store(rel)
        if ws is not None and (ws / p).exists():
            return encode_ws(rel)
        return raw

    existing: Path | None = None
    try:
        if p.exists():
            existing = p
    except OSError:
        existing = None
    probe = existing if existing is not None else p

    if store is not None:
        store_path = relative_under(probe, store)
        if store_path is not None:
            return encode_store(store_path)

    if ws is not None:
        ws_path = relative_under(probe, ws)
        if ws_path is not None:
            return encode_ws(ws_path)

    if existing is not None and existing.is_file():
        return encode_sha256(sha256_file(existing))

    return raw


# --------------------------------------------------------------------------- #
# JSON field walk / rewrite
# --------------------------------------------------------------------------- #
ConvertStatus = Literal["converted", "unresolved", "already_relative", "unchanged"]


def iter_path_field_locs(obj: object) -> Iterator[tuple[dict[str, str], str]]:
    """Yield ``(container, key)`` for every path-valued field (mutatable in place)."""
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key in PATH_FIELD_KEYS and isinstance(val, str):
                yield obj, key
            else:
                yield from iter_path_field_locs(val)
    elif isinstance(obj, list):
        for item in obj:
            yield from iter_path_field_locs(item)


def convert_stored_value(
    value: str,
    *,
    store_root: Path | None,
    ws_root: Path | None,
) -> tuple[str, ConvertStatus]:
    """Convert one stored path string. Never drops data: unresolved keeps the original."""
    if not isinstance(value, str) or not value:
        return value, "already_relative"
    if is_prefixed_ref(value) or is_non_file_scheme(value):
        return value, "already_relative"

    encoded = encode_record_path(value, store_root=store_root, ws_root=ws_root)
    if is_prefixed_ref(encoded) and encoded != value:
        return encoded, "converted"
    p = Path(value) if not value.startswith("file:") else (
        _file_uri_to_path(value) or Path(value)
    )
    if p.is_absolute() or value.startswith("/") or value.startswith("file:"):
        return value, "unresolved"
    return value, "already_relative"


def rewrite_path_fields(
    obj: object,
    *,
    store_root: str | Path | None,
    ws_root: str | Path | None,
) -> dict[str, int]:
    """In-place rewrite of path fields. Returns counts by status."""
    counts = {"converted": 0, "unresolved": 0, "already_relative": 0}
    store = Path(store_root) if store_root is not None else None
    ws = Path(ws_root) if ws_root is not None else None
    for container, key in iter_path_field_locs(obj):
        prev = container[key]
        new, status = convert_stored_value(prev, store_root=store, ws_root=ws)
        container[key] = new
        counts[status] = counts.get(status, 0) + 1
    return counts
