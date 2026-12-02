from __future__ import annotations

import argparse
import os
import pathlib

import pandas as pd

from bbTT.cli import ParserBuilder
from bbTT.tools import pruning, render, storage

KIND = "run"


def describe(path: pathlib.Path) -> dict[str, object]:
    """
    Args:
        path (pathlib.Path): Run directory ``<prefix>-<run name>`` (see TensorboardLogger.logger_path).

    Returns:
        dict[str, object]: ``folds`` (sub-runs), ``age_days``, ``bytes``, ``size``, ``modified``.
    """
    size = storage.directory_size(path)
    return {
        "folds": render.fold_list(sub.name.replace("fold", "") for sub in path.glob("fold*") if sub.is_dir()),
        "age_days": storage.age_days(path),
        "bytes": size,
        "size": storage.human_size(size),
        "modified": storage.modified(path).strftime("%Y-%m-%d %H:%M"),
    }


def run_dirs(tensorboard_dir: pathlib.Path) -> list[pathlib.Path]:
    """
    Args:
        tensorboard_dir (pathlib.Path): ``$TENSORBOARD_DIR``.

    Returns:
        list[pathlib.Path]: Run directories, sorted by name.
    """
    return sorted(path for path in tensorboard_dir.iterdir() if path.is_dir())


def overview(tensorboard_dir: pathlib.Path) -> pd.DataFrame:
    """
    Args:
        tensorboard_dir (pathlib.Path): ``$TENSORBOARD_DIR``.

    Returns:
        pd.DataFrame: Index run directory; columns ``folds``, ``size``, ``modified``; newest first.
    """
    rows = {path.name: describe(path) for path in run_dirs(tensorboard_dir)}
    columns = ["folds", "size", "modified"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("run").sort_values("modified", ascending=False)


def prune_table(tensorboard_dir: pathlib.Path, protected: dict[str, dict[str, str]], names: list[str] | None, older_than: int | None) -> pd.DataFrame:
    """
    Every run with a status; a run is a candidate only with ``--names`` or ``--older-than`` (curves are not reproducible).

    Args:
        tensorboard_dir (pathlib.Path): ``$TENSORBOARD_DIR``.
        protected (dict[str, dict[str, str]]): Protected runs, directory name -> entry with reason.
        names (list[str] | None): Explicit selection; None for none.
        older_than (int | None): Minimum age in days; None for any.

    Returns:
        pd.DataFrame: Index run; columns ``status``, ``folds``, ``age_days``, ``bytes``, ``size``, ``modified``, ``note``.
    """
    rows = {}
    for path in run_dirs(tensorboard_dir):
        info = describe(path)
        state, note = pruning.status(path.name, info["age_days"], protected, names, older_than, listed_flag="--names")
        rows[path.name] = {"status": state, **info, "note": note}
    columns = ["status", "folds", "age_days", "bytes", "size", "modified", "note"]
    return pruning.order(pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("run"))


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "prune_mode", "names", "older_than", "delete", "yes", "protect", "unprotect", "protected",
        prog="bbtt-monitoring",
        # the first line is what bbtt-help lists, keep it short
        description=(
            "List and prune the tensorboard runs in $TENSORBOARD_DIR.\n\n"
            "A quick overview (--ls) or the prune view (--prune). A run is a candidate only when named with --names or\n"
            "older than --older-than; protected ones never. bbtt-tb starts the tensorboard server."
        ),
        epilog=(
            "examples:\n"
            "  bbtt-monitoring --ls\n"
            "  bbtt-monitoring --prune --older-than 90\n"
            "  bbtt-monitoring --prune --names 2026_10_01-12_00_00-3fa9c01b2e --delete\n"
            "  bbtt-monitoring --protect monitoring_v2-77aa00bb11 curves of the note\n"
            "  bbtt-monitoring --protected"
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-monitoring``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success, 1 when a deletion was declined.
    """
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)
    tensorboard_dir = pathlib.Path(os.environ["TENSORBOARD_DIR"])

    pruning.check_prune_flags(parser, args, listed=args.names, listed_flag="--names")

    protected = pruning.protected_list(parser, args, KIND, exists=lambda key: (tensorboard_dir / key).is_dir(), index_name="run")
    if not (args.ls or args.prune):
        if not pruning.used_protected_list(args):
            parser.error("nothing to do: give --ls or --prune, or --protect/--unprotect/--protected")
        return 0

    with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
        if args.ls:
            print(render.table(overview(tensorboard_dir), f"tensorboard runs in {tensorboard_dir}"))
            return 0
        table = prune_table(tensorboard_dir, protected, args.names, args.older_than)
        print(render.table(table.drop(columns="bytes"), f"tensorboard runs in {tensorboard_dir}", highlight=pruning.HIGHLIGHT))
    pruning.check_listed(parser, table, listed=args.names, listed_flag="--names")
    return pruning.prune(table, "runs", args.delete, args.yes, lambda run: [tensorboard_dir / run])
