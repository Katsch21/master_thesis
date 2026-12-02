from __future__ import annotations

import argparse

from bbTT.cli import ParserBuilder


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser; ``bbTT.evaluation.evaluate.main`` parses with it.
    """
    return ParserBuilder(
        "load_checkpoint", "add_activation", "head", "save_dst", "evaluate_on", "batch_size", "num_threads",
        prog="bbtt-evaluate",
        description="Run a trained checkpoint over its test, training or validation data and save the scores for the plots.",
        epilog=(
            "every fold is evaluated by its own checkpoint; the scores are saved as\n"
            "<save_dst>/<data hash>_<name>_fold<k>_<split>.pt, one file per fold and split\n"
            "examples:\n"
            "  bbtt-evaluate -c_src my_first_run --fold 0,1,2 -bs 4096                 # training name, into ${EVALUATION_DIR}\n"
            "  bbtt-evaluate -c_src my_first_run_fold0.pt -bs 4096 -s_dst lr_scan      # one file, into ${EVALUATION_DIR}/lr_scan\n"
            "  bbtt-evaluate -c_src /abs/dir/my_first_run_fold0.pt -bs 4096 -s_dst /abs/dir -e test,validation"
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-evaluate``; the evaluation logic stays in ``bbTT.evaluation.evaluate``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success.
    """
    # parse first: the help and argument errors must not wait for the torch import
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)
    if args.path is None:
        parser.error("--checkpoint_src/-c_src is required")

    from bbTT.checkpoint.paths import CheckpointNotFoundError
    from bbTT.evaluation.evaluate import run  # local import: torch, only needed to run

    try:
        return run(args)
    except CheckpointNotFoundError as error:
        parser.error(str(error))
