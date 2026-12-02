from __future__ import annotations

import argparse

from bbTT.cli import ParserBuilder


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser; ``bbTT.train.train.main`` parses with it.
    """
    return ParserBuilder(
        "tensorboard_name", "checkpoint_naming", "cache", "resume", "fold", "list_overrides", "override",
        prog="bbtt-train",
        description="Train the DNN with the configuration in bbTT/configs, optionally resuming a checkpoint with overrides.",
        epilog=(
            "examples:\n"
            "  bbtt-train -tn my_first_run -sn my_first_run -rc\n"
            "  bbtt-train -tn my_first_run -r my_first_run --fold 0 -o training_config.max_train_iteration -cs longer\n"
            "  bbtt-train -tn my_first_run -r my_first_run_fold0.pt   # the same checkpoint, given as file\n"
            "  bbtt-train -tn scan_lr3e-3 -sn scan_lr3e-3 -o optimizer_config.lr=3e-3 scheduler_config.half_cosine.T_max=19900\n"
            "to see all overrides add --list-overrides"
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-train``; the training logic stays in ``bbTT.train.train``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success.
    """
    # parse first: the help and argument errors must not wait for the torch import
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)
    # --fold only says which fold of a training name is resumed
    if args.fold is not None and args.resume is None:
        parser.error("--fold only works with --resume: a fresh training trains the folds of its config")
    if args.fold is not None and len(args.fold) != 1:
        parser.error("--resume continues exactly one fold, give a single --fold")

    from bbTT.checkpoint.paths import CheckpointNotFoundError
    from bbTT.train.train import run  # local import: torch, only needed to run

    try:
        return run(args)
    except CheckpointNotFoundError as error:
        parser.error(str(error))
