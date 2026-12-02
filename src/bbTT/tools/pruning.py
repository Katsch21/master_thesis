"""
The prune flow shared by bbtt-cache, bbtt-models and bbtt-monitoring: a status per entry that says whether it
is a candidate and, if not, why; then the candidates are only deleted with --delete after a confirmation.
The protected-list flags (--protect, --unprotect, --protected) and the checks of the prune flags live here as
well, so the three tools behave the same.
"""
from __future__ import annotations

import argparse
import fnmatch
import pathlib
import shutil
from collections.abc import Callable

import pandas as pd

from bbTT.tools import render, storage

# colors of the status words on a terminal, same palette as the logger
HIGHLIGHT = {"candidate": "red", "protected": "green", "current": "blue"}

STATUS_ORDER = {"current": 0, "protected": 1, "candidate": 2, "no criterion": 3, "too young": 4, "not listed": 5}


def check_prune_flags(parser: argparse.ArgumentParser, args: argparse.Namespace, listed: list[str] | None, listed_flag: str) -> None:
    """
    Stop when a flag of the prune view is given without --prune, instead of silently ignoring it.
    Call it before anything is changed.

    Args:
        parser (argparse.ArgumentParser): Parser of the tool, reports the error.
        args (argparse.Namespace): Parsed arguments with ``prune``, ``delete``, ``yes`` and ``older_than``.
        listed (list[str] | None): Value of the tool's selection flag (--hashes/--names).
        listed_flag (str): Name of that flag, "--hashes" or "--names".
    """
    used = {"--delete": args.delete, "--yes": args.yes, listed_flag: listed is not None, "--older-than": args.older_than is not None}
    given = [flag for flag, is_used in used.items() if is_used]
    if given and not args.prune:
        parser.error(f"{', '.join(given)}: only valid with --prune")


def check_listed(parser: argparse.ArgumentParser, table: pd.DataFrame, listed: list[str] | None, listed_flag: str) -> None:
    """
    Stop when the selection names an entry that does not exist (a typo), before anything is deleted.

    Args:
        parser (argparse.ArgumentParser): Parser of the tool, reports the error.
        table (pd.DataFrame): Status table, index = every existing key.
        listed (list[str] | None): Value of the tool's selection flag (--hashes/--names).
        listed_flag (str): Name of that flag, "--hashes" or "--names".
    """
    unknown = [pattern for pattern in listed or [] if not any(fnmatch.fnmatchcase(key, pattern) for key in table.index)]
    if unknown:
        parser.error(f"{listed_flag}: no such entry: {' '.join(unknown)} (nothing was deleted)")


def is_listed(key: str, listed: list[str]) -> bool:
    """
    Args:
        key (str): Hash, training name or run directory.
        listed (list[str]): Names or glob patterns (``lrscan-*``, ``*-v2``); a name without wildcard matches exactly.

    Returns:
        bool: Whether the key matches one of them.
    """
    return any(fnmatch.fnmatchcase(key, pattern) for pattern in listed)


def protected_list(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    kind: str,
    exists: Callable[[str], bool],
    index_name: str,
) -> dict[str, dict[str, str]]:
    """
    Handle --protect, --unprotect and --protected of one tool and return the resulting protected entries.

    Args:
        parser (argparse.ArgumentParser): Parser of the tool, reports the error.
        args (argparse.Namespace): Parsed arguments with ``protect``, ``unprotect`` and ``protected``.
        kind (str): cache, model or run, see ``storage.KINDS``.
        exists (Callable[[str], bool]): Whether the entry of a protected key is still on disk.
        index_name (str): Header of the key column in the --protected table, e.g. "hash".

    Returns:
        dict[str, dict[str, str]]: Protected entries of this kind after the changes, key -> entry with reason.
    """
    if args.protect is not None:
        key, *reason = args.protect
        storage.protect(kind, key, " ".join(reason))
        print(f"protected {kind} {key}")
    if args.unprotect is not None:
        if not storage.unprotect(kind, args.unprotect):
            parser.error(f"no protected {kind} '{args.unprotect}'")
        print(f"unprotected {kind} {args.unprotect}")
    protected = storage.protected_entries(kind)
    if args.protected:
        rows = {key: {**entry, "exists": "yes" if exists(key) else "no"} for key, entry in protected.items()}
        # the reason last: it is free text and can be long
        table = pd.DataFrame.from_dict(rows, orient="index", columns=["added", "exists", "reason"]).rename_axis(index_name)
        print(render.table(table, f"protected {kind}s in {storage.protected_path()}"))
    return protected


def used_protected_list(args: argparse.Namespace) -> bool:
    """
    Args:
        args (argparse.Namespace): Parsed arguments with ``protect``, ``unprotect`` and ``protected``.

    Returns:
        bool: Whether one of the protected-list flags was given, so a call without a mode is still valid.
    """
    return args.protect is not None or args.unprotect is not None or args.protected


def status(
    key: str,
    age: int,
    protected: dict[str, dict[str, str]],
    listed: list[str] | None,
    older_than: int | None,
    listed_flag: str,
) -> tuple[str, str]:
    """
    Decide whether an entry may be pruned. Nothing is pruned "by default": an entry is a candidate only
    with an explicit selection (*listed*) or a minimum age (*older_than*). This holds for every kind,
    a cache can be rebuilt but the rebuild costs time.

    Args:
        key (str): Hash, training name or run directory.
        age (int): Days since the last modification.
        protected (dict[str, dict[str, str]]): Protected entries of this kind, key -> entry with reason.
        listed (list[str] | None): Explicit selection (--hashes/--names), names or glob patterns; None for no selection.
        older_than (int | None): Minimum age in days; None for any age.
        listed_flag (str): Name of the tool's selection flag for the notes, "--hashes" or "--names".

    Returns:
        tuple[str, str]: Status and the note that explains a non-candidate.
    """
    if key in protected:
        return "protected", protected[key].get("reason", "")
    if listed is not None and not is_listed(key, listed):
        return "not listed", listed_flag
    if older_than is not None and age < older_than:
        return "too young", f"--older-than {older_than}"
    if listed is None and older_than is None:
        return "no criterion", f"give {listed_flag} or --older-than"
    return "candidate", ""


def order(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Args:
        frame (pd.DataFrame): With ``status`` and ``age_days`` columns.

    Returns:
        pd.DataFrame: Current and protected first, candidates oldest first, the excluded ones last.
    """
    return frame.assign(_order=frame["status"].map(STATUS_ORDER)).sort_values(["_order", "age_days"], ascending=[True, False]).drop(columns="_order")


def confirm(question: str) -> bool:
    """
    Args:
        question (str): Shown with ``[y/N]``.

    Returns:
        bool: True only on an explicit ``y``/``yes``.
    """
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def remove_path(path: pathlib.Path) -> None:
    """
    Args:
        path (pathlib.Path): File or directory to delete; a symlink is removed as a link, its target stays.
    """
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def prune(table: pd.DataFrame, what: str, delete: bool, yes: bool, paths_of: Callable[[str], list[pathlib.Path]]) -> int:
    """
    The tail of every prune mode: summarize the candidates, stop unless --delete, confirm, delete.

    There is no lock between this and running trainings: a candidate that a training rewrites between the
    table and the confirmation is deleted anyway; prune while nothing is being written, or use --older-than.

    Args:
        table (pd.DataFrame): Status table with ``status`` and ``bytes`` columns, index = key.
        what (str): Plural noun for the messages, e.g. "caches".
        delete (bool): The --delete flag.
        yes (bool): The --yes flag, skips the confirmation.
        paths_of (Callable[[str], list[pathlib.Path]]): The files or directories that make up one entry.

    Returns:
        int: Exit code, 0 on success, 1 when the deletion was declined.
    """
    candidates = table[table["status"] == "candidate"]
    total = int(candidates["bytes"].sum()) if len(candidates) else 0
    print(f"candidates: {len(candidates)}, {storage.human_size(total)}")
    if not len(candidates):
        return 0
    if not delete:
        print(render.note("nothing deleted, add --delete to remove the candidates"))
        return 0
    if not yes and not confirm(f"delete {len(candidates)} {what}, {storage.human_size(total)}?"):
        print(render.note("declined, nothing deleted"))
        return 1
    for key in candidates.index:
        for path in paths_of(key):
            remove_path(path)
            print(f"deleted {path}")
    print(f"freed {storage.human_size(total)}")
    return 0
