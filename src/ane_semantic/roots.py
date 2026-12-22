"""Multi-root workspace registry and whole-home safety guardrails for macOS and Linux."""

from __future__ import annotations

import fnmatch
import json
import os
import re
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# macOS SF_DATALESS flag (0x40000000): identifies offloaded iCloud/CloudStorage stubs
# so scanning never triggers silent multi-GB cloud downloads.
SF_DATALESS: int = getattr(stat, "SF_DATALESS", 0x40000000)

# Hard-blocked credential/secret directories that are NEVER indexed or read, even in --home mode.
BLOCKED_CREDENTIAL_DIRS: frozenset[str] = frozenset(
    {
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
        ".docker",
        ".password-store",
        "Keychains",
        ".local/share/keyrings",
    }
)

# Directories skipped everywhere (dev artifacts, VCS internals, package caches).
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "target",
        "node_modules",
        "dist",
        "build",
        ".venv",
        "venv",
        "__pycache__",
        ".next",
        "DerivedData",
        ".build",
        "Pods",
        "vendor",
        "third_party",
        "private",
        "secrets",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".cache",
        ".cargo",
        ".rustup",
        ".npm",
        ".pnpm-store",
        ".Trash",
        ".Spotlight-V100",
        ".fseventsd",
        *BLOCKED_CREDENTIAL_DIRS,
    }
)

SKIP_DIR_SUFFIXES: tuple[str, ...] = (".egg-info",)


def is_skipped_dir(name: str) -> bool:
    """Return True for VCS/build/cache/dot/editable-install metadata directories."""
    return not name or name in SKIP_DIRS or name.startswith(".") or name.endswith(SKIP_DIR_SUFFIXES)

# Additional top-level user directories skipped automatically when indexing $HOME (~),
# preventing TCC permission storms, cache bloat, and accidental iCloud hydration.
HOME_SKIP_TOP_DIRS: frozenset[str] = frozenset(
    {
        "Library",
        "Applications",
        "Movies",
        "Music",
        "Pictures",
        "Public",
        "snap",
        "Videos",
        "Templates",
        "Parallels",
        "Virtual Machines.localized",
    }
)

SKIP_NAME_PATTERNS: tuple[str, ...] = (
    ".env",
    "secret",
    "credential",
    "token",
    "id_ed25519",
    "id_rsa",
    "id_ecdsa",
    "id_dsa",
    "private_key",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".kdbx",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".mobileprovision",
    "package-lock.json",
    "uv.lock",
    "cargo.lock",
    "yarn.lock",
    "pnpm-lock.yaml",
)


def config_dir() -> Path:
    override = os.getenv("ANE_SEMANTIC_CONFIG_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".config" / "ane-semantic"


def roots_file() -> Path:
    return config_dir() / "roots.json"


def is_dataless_stub(st: os.stat_result) -> bool:
    """Return True if a macOS file is an offloaded cloud placeholder (SF_DATALESS)."""
    flags = getattr(st, "st_flags", 0)
    return bool(flags & SF_DATALESS)


def is_blocked_path(rel_path: str) -> bool:
    """Return True if any path segment or filename matches hard-blocked credential rules."""
    norm = rel_path.replace("\\", "/")
    bounded = "/" + "/".join(p for p in norm.split("/") if p and p != ".") + "/"
    if any(f"/{directory}/" in bounded for directory in BLOCKED_CREDENTIAL_DIRS):
        return True
    low = norm.lower()
    if any(pat in low for pat in SKIP_NAME_PATTERNS):
        return True
    if norm.endswith(".icloud"):
        return True
    return False


def load_ignore_patterns(root: Path) -> list[str]:
    """Load optional glob ignore rules from <root>/.aneignore and ~/.aneignore."""
    patterns: list[str] = []
    for candidate in (Path.home() / ".aneignore", root / ".aneignore"):
        if candidate.is_file():
            try:
                for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
                    stripped = line.strip()
                    if stripped and not stripped.startswith("#"):
                        patterns.append(stripped)
            except OSError:
                continue
    return patterns


def matches_ignore(rel_path: str, patterns: list[str]) -> bool:
    if not patterns:
        return False
    norm = rel_path.replace("\\", "/")
    name = norm.rsplit("/", 1)[-1]
    for pat in patterns:
        clean = pat.rstrip("/")
        if fnmatch.fnmatch(norm, clean) or fnmatch.fnmatch(name, clean) or norm.startswith(clean + "/"):
            return True
    return False


@dataclass(frozen=True)
class RootEntry:
    name: str
    path: str
    is_home: bool = False
    include_logs: bool = False

    def resolved_path(self) -> Path:
        return Path(self.path).expanduser().resolve()


def _sanitize_alias(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw.strip()).strip("-")
    return cleaned or "workspace"


def _load_raw() -> list[dict[str, Any]]:
    rf = roots_file()
    if not rf.is_file():
        return []
    try:
        data = json.loads(rf.read_text(encoding="utf-8"))
    except ValueError:
        return []
    return data.get("roots", []) if isinstance(data, dict) else []


def _save_raw(entries: list[RootEntry]) -> None:
    rf = roots_file()
    rf.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "roots": [asdict(e) for e in entries]}
    tmp = rf.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, rf)


def list_roots() -> list[RootEntry]:
    entries: list[RootEntry] = []
    for row in _load_raw():
        if isinstance(row, dict) and row.get("name") and row.get("path"):
            entries.append(
                RootEntry(
                    name=str(row["name"]),
                    path=str(row["path"]),
                    is_home=bool(row.get("is_home", False)),
                    include_logs=bool(row.get("include_logs", False)),
                )
            )
    return entries


def add_root(
    path: str | Path,
    *,
    name: str | None = None,
    is_home: bool = False,
    include_logs: bool = False,
) -> RootEntry:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {resolved}")
    home_resolved = Path.home().resolve()
    home_flag = bool(is_home or resolved == home_resolved)

    entries = list_roots()
    for idx, existing in enumerate(entries):
        if existing.resolved_path() == resolved:
            if include_logs and not existing.include_logs:
                upgraded = RootEntry(
                    name=existing.name,
                    path=existing.path,
                    is_home=existing.is_home,
                    include_logs=True,
                )
                entries[idx] = upgraded
                _save_raw(entries)
                return upgraded
            return existing

    base_alias = _sanitize_alias(name or ("home" if home_flag else resolved.name))
    used = {e.name for e in entries}
    alias = base_alias
    suffix = 2
    while alias in used:
        alias = f"{base_alias}-{suffix}"
        suffix += 1

    entry = RootEntry(name=alias, path=str(resolved), is_home=home_flag, include_logs=bool(include_logs))
    entries.append(entry)
    _save_raw(entries)
    return entry


def add_home_root(name: str = "home", *, include_logs: bool = False) -> RootEntry:
    """Register the user's home directory with platform and credential exclusions."""
    return add_root(Path.home(), name=name, is_home=True, include_logs=include_logs)


def remove_root(name_or_path: str) -> bool:
    entries = list_roots()
    target_path: Path | None = None
    try:
        target_path = Path(name_or_path).expanduser().resolve()
    except OSError:
        target_path = None
    kept = [
        e
        for e in entries
        if e.name != name_or_path and (target_path is None or e.resolved_path() != target_path)
    ]
    if len(kept) == len(entries):
        return False
    _save_raw(kept)
    return True
