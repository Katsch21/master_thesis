from __future__ import annotations

import argparse
import os
import pathlib

from bbTT.cli import ParserBuilder


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "tb_selection", "port", "bind_all",
        prog="bbtt-tb",
        description="Start tensorboard on $TENSORBOARD_DIR, optionally only for the runs whose name contains a filter.",
        epilog="examples:\n  bbtt-tb --all\n  bbtt-tb --filter monitoring_v2 --port 6007",
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-tb``; replaces the process with tensorboard (``os.execvp``), so it never returns on success.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, only reached on an error before tensorboard starts.
    """
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)

    tensorboard_dir = pathlib.Path(os.environ["TENSORBOARD_DIR"])
    command = ["tensorboard", "--port", str(args.port)]
    if args.bind_all:
        command.append("--bind_all")

    if args.all:
        command += ["--logdir", str(tensorboard_dir)]
    else:
        runs = sorted(path for path in tensorboard_dir.iterdir() if path.is_dir() and args.filter in path.name)
        if not runs:
            parser.error(f"no run in {tensorboard_dir} contains '{args.filter}'")
        # logdir_spec keeps the run names as tensorboard would show them with --logdir
        command += ["--logdir_spec", ",".join(f"{path.name}:{path}" for path in runs)]

    print(" ".join(command))
    os.execvp(command[0], command)
    return 1  # unreachable, execvp raises on failure
