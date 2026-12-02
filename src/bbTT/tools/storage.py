"""
Shared helpers for the tools that look at ``$STORE_DIR``: sizes and dates of files, and the protected list
``$STORE_DIR/protected.json`` that bbtt-cache, bbtt-models and bbtt-monitoring keep their never-pruned entries in.
"""
from __future__ import annotations

import datetime
import json
import os
import pathlib

KINDS = ("cache", "model", "run")  # what the protected list holds, one tool per kind
PROTECTED_FILE = "protected.json"


def directory_size(path: pathlib.Path) -> int:
    """
    Args:
        path (pathlib.Path): Directory.

    Returns:
        int: Sum of the sizes of all files below it, in bytes.
    """
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def human_size(size: float) -> str:
    """
    Args:
        size (float): Size in bytes.

    Returns:
        str: With a fitting unit, e.g. ``"12.3 GB"`` or ``"4.0 KB"``.
    """
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} GB"  # unreachable, keeps type checkers calm


def modified(path: pathlib.Path) -> datetime.datetime:
    """
    Args:
        path (pathlib.Path): File or directory.

    Returns:
        datetime.datetime: Its modification time.
    """
    return datetime.datetime.fromtimestamp(path.stat().st_mtime)


def age_days(path: pathlib.Path) -> int:
    """
    Args:
        path (pathlib.Path): File or directory.

    Returns:
        int: Full days since its modification time.
    """
    return (datetime.datetime.now() - modified(path)).days


# --- protected list -----------------------------------------------------------------------------------------

def protected_path() -> pathlib.Path:
    """
    Returns:
        pathlib.Path: ``$STORE_DIR/protected.json``.
    """
    return pathlib.Path(os.environ["STORE_DIR"]) / PROTECTED_FILE


def load_protected() -> dict[str, dict[str, dict[str, str]]]:
    """
    Returns:
        dict[str, dict[str, dict[str, str]]]: ``{kind + "s": {key: {"reason": ..., "added": ...}}}``, every kind present.
    """
    path = protected_path()
    content = json.loads(path.read_text()) if path.exists() else {}
    return {f"{kind}s": content.get(f"{kind}s", {}) for kind in KINDS}


def save_protected(protected: dict[str, dict[str, dict[str, str]]]) -> None:
    """
    Args:
        protected (dict[str, dict[str, dict[str, str]]]): As returned by :func:`load_protected`.
    """
    path = protected_path()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(protected, indent=2, sort_keys=True))
    tmp.replace(path)


def protect(kind: str, key: str, reason: str) -> None:
    """
    Args:
        kind (str): cache, model or run.
        key (str): Hash, training name or run directory.
        reason (str): Why it is kept.
    """
    protected = load_protected()
    protected[f"{kind}s"][key] = {"reason": reason, "added": datetime.date.today().isoformat()}
    save_protected(protected)


def unprotect(kind: str, key: str) -> bool:
    """
    Args:
        kind (str): cache, model or run.
        key (str): Hash, training name or run directory.

    Returns:
        bool: Whether there was an entry to remove.
    """
    protected = load_protected()
    removed = protected[f"{kind}s"].pop(key, None) is not None
    if removed:
        save_protected(protected)
    return removed


def protected_entries(kind: str) -> dict[str, dict[str, str]]:
    """
    Args:
        kind (str): cache, model or run.

    Returns:
        dict[str, dict[str, str]]: Key -> ``{"reason", "added"}`` of that kind.
    """
    return load_protected()[f"{kind}s"]
