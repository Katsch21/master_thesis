from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
from typing import Any

import pandas as pd

from bbTT.checkpoint.paths import CheckpointNotFoundError, CheckpointSource, checkpoint_fold, resolve_checkpoints
from bbTT.cli import ParserBuilder
from bbTT.tools import render

MISSING = "-"  # shown for a config field one side does not have


def load_checkpoint(path: pathlib.Path) -> dict[str, Any]:
    """
    Load a checkpoint dict, data only (``weights_only=True``).

    Args:
        path (pathlib.Path): Checkpoint file, see ``paths.resolve_checkpoints``.

    Returns:
        dict[str, Any]: The checkpoint as written by ``CheckPoint._write``.
    """
    import torch  # local import: keeps the bare call (help) fast

    return torch.load(path, map_location="cpu", weights_only=True)


def stringify_keys(tree: Any) -> Any:
    """
    Recursively turn every dict key into a string, so the config can be json-dumped and flattened.
    Configs hold tuple keys, e.g. ``sub_process_ratios`` groups several process ids under one key.

    Args:
        tree (Any): Nested dicts/sequences as produced by ``dataclasses.asdict``.

    Returns:
        Any: Same structure with string keys; tensors and arrays become plain lists/scalars, other leaves unchanged.
    """
    if isinstance(tree, dict):
        return {str(key): stringify_keys(value) for key, value in tree.items()}
    if isinstance(tree, (list, tuple)):
        return [stringify_keys(value) for value in tree]
    if hasattr(tree, "tolist"):  # torch.Tensor / numpy array: comparable and printable as python values
        return tree.tolist()
    return tree


def flatten(tree: Any, prefix: str = "") -> dict[str, Any]:
    """
    Flatten nested dicts to ``a.b.c`` keys; sequences become json strings so tuples and lists compare equal.

    Args:
        tree (Any): Nested dict as produced by ``dataclasses.asdict``, keys already strings (see ``stringify_keys``).
        prefix (str): Key prefix of the current level.

    Returns:
        dict[str, Any]: Flat key -> leaf value.
    """
    if isinstance(tree, dict) and tree:  # an empty dict is a leaf, otherwise it would vanish
        flat = {}
        for key, value in tree.items():
            flat.update(flatten(value, f"{prefix}{key}."))
        return flat
    leaf = json.dumps(tree, default=str) if isinstance(tree, (list, dict)) else tree
    return {prefix.rstrip("."): leaf}


def config_diff(left: dict[str, Any], right: dict[str, Any]) -> pd.DataFrame:
    """
    Fields whose values differ between two configs, missing fields shown as ``MISSING`` instead of failing.

    Args:
        left (dict[str, Any]): Config dict, e.g. a checkpoint's ``full_config``.
        right (dict[str, Any]): Config dict to compare with.

    Returns:
        pd.DataFrame: Index field path; columns ``left``, ``right``; empty if the configs agree.
    """
    flat_left, flat_right = flatten(stringify_keys(left)), flatten(stringify_keys(right))
    rows = {
        key: {"left": flat_left.get(key, MISSING), "right": flat_right.get(key, MISSING)}
        for key in sorted(set(flat_left) | set(flat_right))
        if flat_left.get(key, MISSING) != flat_right.get(key, MISSING)
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=["left", "right"]).rename_axis("field")


def format_config(config: dict[str, Any]) -> str:
    """
    Render a full config as one block per sub config, one ``field  value`` line per setting.

    Args:
        config (dict[str, Any]): ``full_config`` as stored in the checkpoint (``dataclasses.asdict``).

    Returns:
        str: The blocks, nested settings as ``a.b`` paths, values aligned per block.
    """
    blocks = []
    for name, sub_config in stringify_keys(config).items():
        settings = flatten(sub_config) if sub_config else {}
        width = max((len(key) for key in settings), default=0)
        lines = [f"{key:<{width}}  {value}" for key, value in settings.items()] or ["(empty)"]
        blocks.append(render.block(name, lines))
    return "\n\n".join(blocks)


def training_summary(path: pathlib.Path, checkpoint: dict[str, Any]) -> dict[str, Any]:
    """
    The head lines: which training state this is and which tensorboard run belongs to it.

    Args:
        path (pathlib.Path): Checkpoint file.
        checkpoint (dict[str, Any]): Loaded checkpoint.

    Returns:
        dict[str, Any]: Label -> value, in display order.
    """
    from bbTT.data_handling.utils import hash_dictionary

    config = checkpoint["full_config"]
    state = checkpoint.get("checkpoint_state_dict", {})
    return {
        "file": path,
        "fold": checkpoint["fold"],
        "iteration": checkpoint["iteration"],
        "loss (written)": checkpoint["loss"],
        "best loss (confirmed)": state.get("best_loss", MISSING),
        "no improvement count": state.get("no_improvement_count", MISSING),
        "loss_fn": config["loss_config"]["loss_fn"],
        "model": config["training_config"]["model_choice"],
        "eras": " ".join(config["dataset_config"]["eras"]),
        "k_fold": config["training_config"]["k_fold"],
        # same derivation as train.py: the run directory is "<tensorboard name>-<this hash>"
        "tensorboard run hash": hash_dictionary(config["training_config"]),
    }


def optimizer_summary(checkpoint: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Learning rate and weight decay per parameter group, and the scheduler state of both phases.

    Args:
        checkpoint (dict[str, Any]): Loaded checkpoint.

    Returns:
        tuple[pd.DataFrame, dict[str, Any]]: Param-group table (index group; lr, weight_decay, params)
        and the flattened scheduler state (tensor-free entries only).
    """
    groups = checkpoint["optimizer_state_dict"]["param_groups"]
    table = pd.DataFrame(
        {
            "lr": [group["lr"] for group in groups],
            "weight_decay": [group.get("weight_decay", MISSING) for group in groups],
            "params": [len(group["params"]) for group in groups],
        },
        index=pd.Index(range(len(groups)), name="group"),
    )
    scheduler = checkpoint.get("scheduler_state_dict") or {}
    flat = {key: value for key, value in flatten(scheduler).items() if not hasattr(value, "shape")}
    return table, flat


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "ls", "load_checkpoint", "optimizer", "config", "diff",
        prog="bbtt-checkpoint-info",
        description="Show what a checkpoint holds: training state, optimizer and scheduler state, and its config, optionally diffed.",
        epilog=(
            "examples:\n"
            "  bbtt-checkpoint-info --ls                         # the trainings that can be named with -c_src\n"
            "  bbtt-checkpoint-info -c_src my_run --fold 0\n"
            "  bbtt-checkpoint-info -c_src my_run --fold 0,1 --optimizer\n"
            "  bbtt-checkpoint-info -c_src my_run --fold 0 --diff current\n"
            "  bbtt-checkpoint-info -c_src my_run --fold 0 --diff other_run:1\n"
            "  bbtt-checkpoint-info -c_src /abs/dir/my_run_fold0.pt"
        ),
    ).parser


def report(source: CheckpointSource, args: argparse.Namespace) -> None:
    """
    Print the report of one checkpoint.

    Args:
        source (CheckpointSource): Checkpoint file, see ``paths.resolve_checkpoints``.
        args (argparse.Namespace): Parsed arguments (``optimizer``, ``config``, ``diff``).

    Raises:
        CheckpointNotFoundError: If the checkpoint named by ``--diff`` does not exist.
    """
    path, checkpoint = source.path, load_checkpoint(source.path)
    # reports a --fold that disagrees with the checkpoint, the summary below shows the checkpoint's fold
    fold = checkpoint_fold(checkpoint, source)
    summary = training_summary(path, checkpoint)
    print(render.block(f"checkpoint {path.name}", [f"{label:<22} {value}" for label, value in summary.items()]))

    with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
        if args.optimizer:
            groups, scheduler = optimizer_summary(checkpoint)
            print()
            print(render.table(groups, "optimizer param groups"))
            print()
            print(render.block("scheduler state", [f"{key:<30} {value}" for key, value in scheduler.items()]))

        if args.config:
            print()
            print(format_config(checkpoint["full_config"]))

        if args.diff is not None:
            if args.diff == "current":
                from bbTT.configs.full_config import FullConfig

                other, other_label = dataclasses.asdict(FullConfig()), "current config"
            else:
                # "name[:fold]", without a fold the one of the reported checkpoint; only its config is read
                other_name, _, other_fold = args.diff.partition(":")
                (other_source,) = resolve_checkpoints(other_name, [int(other_fold) if other_fold else fold])
                other, other_label = load_checkpoint(other_source.path)["full_config"], str(other_source.path)
            diff = config_diff(checkpoint["full_config"], other).rename(columns={"left": path.name, "right": other_label})
            print()
            print(render.table(diff, "config diff, fields that differ"))


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-checkpoint-info``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success.
    """
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)
    if args.ls:
        # the overview of bbtt-models, to see what can be named with -c_src
        from bbTT.tools.models import overview

        models_dir = pathlib.Path(os.environ["MODELS_DIR"])
        with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
            print(render.table(overview(models_dir), f"trainings in {models_dir}"))
        return 0
    if args.path is None:
        parser.error("--checkpoint_src/-c_src is required (or --ls to list the trainings)")
    # the checkpoint is named like for export/evaluate: a training name with one file per fold, or a file
    try:
        for index, source in enumerate(resolve_checkpoints(args.path, args.fold)):
            if index:
                print()
            report(source, args)
    except CheckpointNotFoundError as error:
        parser.error(str(error))
    return 0
