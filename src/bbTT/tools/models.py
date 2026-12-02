from __future__ import annotations

import argparse
import fnmatch
import os
import pathlib

import pandas as pd

from bbTT.checkpoint.paths import CHECKPOINT_SUFFIX, EXPORT_SUFFIX, split_checkpoint_name
from bbTT.cli import ParserBuilder
from bbTT.tools import pruning, render, storage
from bbTT.tools.checkpoint_info import flatten, load_checkpoint, stringify_keys

KIND = "model"


def model_files(models_dir: pathlib.Path) -> dict[str, list[pathlib.Path]]:
    """
    Args:
        models_dir (pathlib.Path): ``$MODELS_DIR``.

    Returns:
        dict[str, list[pathlib.Path]]: Training name -> its checkpoint and export files, sorted by name.
    """
    files: dict[str, list[pathlib.Path]] = {}
    for path in sorted(models_dir.iterdir()):
        if path.suffix not in (CHECKPOINT_SUFFIX, EXPORT_SUFFIX) or not path.is_file():
            continue
        # checkpoints and exports share the naming scheme <name>_fold<k>
        name, _ = split_checkpoint_name(path)
        files.setdefault(name, []).append(path)
    return files


def folds_of(paths: list[pathlib.Path], suffix: str) -> str:
    """
    Args:
        paths (list[pathlib.Path]): Files of one training.
        suffix (str): ``.pt`` for checkpoints, ``.pt2`` for exports.

    Returns:
        str: Folds that have a file with this suffix, see ``render.fold_list``.
    """
    folds = (split_checkpoint_name(path)[1] for path in paths if path.suffix == suffix)
    return render.fold_list(str(fold) for fold in folds if fold is not None)


def describe(paths: list[pathlib.Path]) -> dict[str, object]:
    """
    Args:
        paths (list[pathlib.Path]): Files of one training.

    Returns:
        dict[str, object]: ``checkpoints`` and ``exports`` (fold lists), ``age_days``, ``bytes``, ``size``, ``modified``
        (of the newest file).
    """
    size = sum(path.stat().st_size for path in paths)
    newest = max(paths, key=lambda path: path.stat().st_mtime)
    return {
        "checkpoints": folds_of(paths, ".pt"),
        "exports": folds_of(paths, ".pt2"),
        "age_days": storage.age_days(newest),
        "bytes": size,
        "size": storage.human_size(size),
        "modified": storage.modified(newest).strftime("%Y-%m-%d %H:%M"),
    }


def overview(models_dir: pathlib.Path) -> pd.DataFrame:
    """
    Args:
        models_dir (pathlib.Path): ``$MODELS_DIR``.

    Returns:
        pd.DataFrame: Index training name; columns ``checkpoints``, ``exports``, ``size``, ``modified``; newest first.
    """
    rows = {name: describe(paths) for name, paths in model_files(models_dir).items()}
    columns = ["checkpoints", "exports", "size", "modified"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("name").sort_values("modified", ascending=False)


def prune_table(models_dir: pathlib.Path, protected: dict[str, dict[str, str]], names: list[str] | None, older_than: int | None) -> pd.DataFrame:
    """
    Every training with a status; a training is a candidate only with ``--names`` or ``--older-than``.

    Args:
        models_dir (pathlib.Path): ``$MODELS_DIR``.
        protected (dict[str, dict[str, str]]): Protected models, name -> entry with reason.
        names (list[str] | None): Explicit selection; None for none.
        older_than (int | None): Minimum age of the newest file in days; None for any.

    Returns:
        pd.DataFrame: Index name; columns ``status``, ``checkpoints``, ``exports``, ``age_days``, ``bytes``, ``size``, ``modified``, ``note``.
    """
    rows = {}
    for name, paths in model_files(models_dir).items():
        info = describe(paths)
        state, note = pruning.status(name, info["age_days"], protected, names, older_than, listed_flag="--names")
        rows[name] = {"status": state, **info, "note": note}
    columns = ["status", "checkpoints", "exports", "age_days", "bytes", "size", "modified", "note"]
    return pruning.order(pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("name"))


def results_table(models_dir: pathlib.Path, pattern: str) -> pd.DataFrame:
    """
    The outcome of a scan: every checkpoint of the trainings matching *pattern*, best first, next to the
    config fields in which the checkpoints differ (the scanned values), so the table explains the ranking.

    Args:
        models_dir (pathlib.Path): ``$MODELS_DIR``.
        pattern (str): Glob pattern on the training name, e.g. ``lrscan-*``; a bare name matches exactly.

    Returns:
        pd.DataFrame: Index (name, fold); columns ``iteration``, ``best_loss``, then one per differing config field.
    """
    rows: dict[tuple[str, int], dict[str, object]] = {}
    configs: dict[tuple[str, int], dict[str, object]] = {}
    for name, paths in model_files(models_dir).items():
        if not fnmatch.fnmatchcase(name, pattern):
            continue
        for path in paths:
            if path.suffix != CHECKPOINT_SUFFIX:
                continue
            checkpoint = load_checkpoint(path)
            _, fold = split_checkpoint_name(path)
            key = (name, checkpoint.get("fold", fold))
            state = checkpoint.get("checkpoint_state_dict", {})
            rows[key] = {"iteration": checkpoint["iteration"], "best_loss": state.get("best_loss", checkpoint["loss"])}
            configs[key] = flatten(stringify_keys(checkpoint["full_config"]))
    if not rows:
        return pd.DataFrame(columns=["iteration", "best_loss"], index=pd.MultiIndex.from_tuples([], names=["name", "fold"]))

    # a field belongs to the table when at least two checkpoints disagree on it
    fields = sorted({field for config in configs.values() for field in config})
    differing = [field for field in fields if len({str(config.get(field, "-")) for config in configs.values()}) > 1]
    for key, config in configs.items():
        rows[key].update({field: config.get(field, "-") for field in differing})
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index = pd.MultiIndex.from_tuples(list(rows), names=["name", "fold"])
    return frame.sort_values("best_loss")


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "models_mode", "names", "older_than", "delete", "yes", "protect", "unprotect", "protected",
        prog="bbtt-models",
        # the first line is what bbtt-help lists, keep it short
        description=(
            "List and prune the trainings in $MODELS_DIR, checkpoints and exports grouped by training name.\n\n"
            "Checkpoints are <name>_fold<k>.pt, exports <name>_fold<k>.pt2. A quick overview (--ls), the prune view\n"
            "(--prune), or the results of a scan (--results PATTERN): best loss per checkpoint next to the config fields\n"
            "that differ. A training is a candidate only when named with --names or older than --older-than; protected\n"
            "ones never. Deletion removes all folds and exports of the name."
        ),
        epilog=(
            "examples:\n"
            "  bbtt-models --ls\n"
            "  bbtt-models --prune                                # statuses only, nothing is a candidate without a criterion\n"
            "  bbtt-models --prune --older-than 60\n"
            "  bbtt-models --prune --names lrscan-lr1e-3 lrscan-lr3e-3 --delete\n"
            "  bbtt-models --results 'lrscan-*'                   # loads the checkpoints (torch), best loss first\n"
            "  bbtt-models --protect monitoring_v2 best model for the note\n"
            "  bbtt-models --protected"
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-models``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success, 1 when a deletion was declined.
    """
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)
    models_dir = pathlib.Path(os.environ["MODELS_DIR"])

    pruning.check_prune_flags(parser, args, listed=args.names, listed_flag="--names")

    files = model_files(models_dir)
    protected = pruning.protected_list(parser, args, KIND, exists=lambda key: key in files, index_name="name")
    if not (args.ls or args.prune or args.results):
        if not pruning.used_protected_list(args):
            parser.error("nothing to do: give --ls, --prune or --results, or --protect/--unprotect/--protected")
        return 0

    with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
        if args.ls:
            print(render.table(overview(models_dir), f"trainings in {models_dir}"))
            return 0
        if args.results:
            table = results_table(models_dir, args.results)
            print(render.table(table, f"scan results of {args.results} in {models_dir}", formatters={"iteration": "{:_}".format, "best_loss": "{:.5f}".format}))
            return 0
        table = prune_table(models_dir, protected, args.names, args.older_than)
        print(render.table(table.drop(columns="bytes"), f"trainings in {models_dir}", highlight=pruning.HIGHLIGHT))
    pruning.check_listed(parser, table, listed=args.names, listed_flag="--names")
    return pruning.prune(table, "trainings", args.delete, args.yes, lambda name: files[name])
