from __future__ import annotations

import argparse
import os
import pathlib

import pandas as pd

from bbTT.cli import ParserBuilder
from bbTT.data_handling.eras import ERAS, era_order
from bbTT.tools import pruning, render, storage

KIND = "cache"


def cached_eras(path: pathlib.Path) -> str:
    """
    Args:
        path (pathlib.Path): ``$CACHE_DIR/<hash>``.

    Returns:
        str: Eras with a ``<era>.pt`` file, chronological, unknown names last; ``-`` for none.
    """
    eras = sorted((file.stem for file in path.glob("*.pt")), key=lambda era: (era not in ERAS, era_order(era) if era in ERAS else 0, era))
    return " ".join(eras) or "-"


def overview(cache_root: pathlib.Path, current_hash: str) -> pd.DataFrame:
    """
    The quick look: one row per cache, newest first.

    Args:
        cache_root (pathlib.Path): ``$CACHE_DIR``.
        current_hash (str): Hash of the current config, marked with ``*``.

    Returns:
        pd.DataFrame: Index hash; columns ``current``, ``eras``, ``statistics``, ``size``, ``modified``.
    """
    rows = {}
    for path in sorted(cache_root.iterdir()):
        if not path.is_dir():
            continue
        rows[path.name] = {
            "current": "*" if path.name == current_hash else "",
            "eras": cached_eras(path),
            "statistics": len(list(path.glob("training_statistics_*.json"))),
            "size": storage.human_size(storage.directory_size(path)),
            "modified": storage.modified(path).strftime("%Y-%m-%d %H:%M"),
        }
    columns = ["current", "eras", "statistics", "size", "modified"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("hash").sort_values("modified", ascending=False)


def files(cache_dir: pathlib.Path) -> pd.DataFrame:
    """
    Args:
        cache_dir (pathlib.Path): ``$CACHE_DIR/<hash>``.

    Returns:
        pd.DataFrame: Index file name; columns ``size``, ``modified``.
    """
    rows = {
        file.name: {"size": storage.human_size(file.stat().st_size), "modified": storage.modified(file).strftime("%Y-%m-%d %H:%M")}
        for file in sorted(cache_dir.iterdir())
        if file.is_file()
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=["size", "modified"]).rename_axis("file")


def prune_table(
    cache_root: pathlib.Path,
    current_hash: str,
    protected: dict[str, dict[str, str]],
    hashes: list[str] | None,
    older_than: int | None,
) -> pd.DataFrame:
    """
    Every cache with a status that says whether it may be pruned and, if not, why.
    A cache is a candidate only with ``--hashes`` or ``--older-than``.

    Args:
        cache_root (pathlib.Path): ``$CACHE_DIR``.
        current_hash (str): Hash of the current DataConfig, implicitly protected.
        protected (dict[str, dict[str, str]]): Protected caches, hash -> entry with reason.
        hashes (list[str] | None): Restrict the candidates to these hashes; None for all.
        older_than (int | None): Candidates must be at least this many days unmodified; None for any age.

    Returns:
        pd.DataFrame: Index hash; columns ``status``, ``eras``, ``age_days``, ``bytes``, ``size``, ``modified``,
        ``note``; status one of current, protected, candidate, no criterion, too young (--older-than), not listed (--hashes).
    """
    rows = {}
    for path in sorted(cache_root.iterdir()):
        if not path.is_dir():
            continue
        name = path.name
        age = storage.age_days(path)
        if name == current_hash:
            status, note = "current", ""
        else:
            status, note = pruning.status(name, age, protected, hashes, older_than, listed_flag="--hashes")
        size = storage.directory_size(path)
        rows[name] = {
            "status": status,
            "eras": cached_eras(path),
            "age_days": age,
            "bytes": size,
            "size": storage.human_size(size),
            "modified": storage.modified(path).strftime("%Y-%m-%d %H:%M"),
            "note": note,
        }
    columns = ["status", "eras", "age_days", "bytes", "size", "modified", "note"]
    return pruning.order(pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("hash"))


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "cache_mode", "hashes", "older_than", "delete", "yes", "protect", "unprotect", "protected",
        prog="bbtt-cache",
        # the first line is what bbtt-help lists, keep it short
        description=(
            "List, inspect and prune the data caches under $CACHE_DIR.\n\n"
            "A quick overview (--ls), the files of one cache (--files), or the prune view (--prune) that gives every\n"
            "cache a status and deletes the candidates with --delete. The current config's cache and the protected\n"
            "ones are never candidates, the others only when named with --hashes or older than --older-than."
        ),
        epilog=(
            "examples:\n"
            "  bbtt-cache --ls\n"
            "  bbtt-cache --files current\n"
            "  bbtt-cache --prune                                # statuses only, nothing is a candidate without a criterion\n"
            "  bbtt-cache --prune --older-than 14 --delete       # asks before deleting\n"
            "  bbtt-cache --prune --hashes 7f3c0b19aa --delete --yes\n"
            "  bbtt-cache --protect 7f3c0b19aa baseline without regressor features\n"
            "  bbtt-cache --unprotect 7f3c0b19aa\n"
            "  bbtt-cache --protected\n"
            "notes:\n"
            "  there is no lock between prune and running trainings: a candidate that a training rebuilds while you\n"
            "  answer the confirmation is deleted anyway; prune while no cache is being built, or use --older-than.\n"
            "  a symlinked cache directory is not followed: only the link is removed, its target stays."
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-cache``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success, 1 when a deletion was declined.
    """
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)

    cache_root = pathlib.Path(os.environ["CACHE_DIR"])
    pruning.check_prune_flags(parser, args, listed=args.hashes, listed_flag="--hashes")

    protected = pruning.protected_list(parser, args, KIND, exists=lambda key: (cache_root / key).is_dir(), index_name="hash")
    if not (args.ls or args.prune or args.files):
        if not pruning.used_protected_list(args):
            parser.error("nothing to do: give --ls, --files or --prune, or --protect/--unprotect/--protected")
        return 0

    from bbTT.configs.io_config import DataConfig  # local import: only needed for the current hash

    current_hash = DataConfig().content_hash()
    with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
        if args.ls:
            print(render.table(overview(cache_root, current_hash), f"caches in {cache_root}"))
            return 0
        if args.files:
            cache_dir = cache_root / (current_hash if args.files == "current" else args.files)
            if not cache_dir.is_dir():
                parser.error(f"no cache at {cache_dir}")
            print(render.table(files(cache_dir), f"files in {cache_dir}"))
            return 0

        # --- prune ----------------------------------------------------------------------------------------
        table = prune_table(cache_root, current_hash, protected, args.hashes, args.older_than)
        print(render.table(table.drop(columns="bytes"), f"caches in {cache_root}", highlight=pruning.HIGHLIGHT))
    pruning.check_listed(parser, table, listed=args.hashes, listed_flag="--hashes")
    # see pruning.prune for the race with running trainings and pruning.remove_path for symlinks
    return pruning.prune(table, "caches", args.delete, args.yes, lambda name: [cache_root / name])
