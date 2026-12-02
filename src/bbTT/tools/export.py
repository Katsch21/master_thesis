from __future__ import annotations

import argparse
import os
import pathlib
import sys

from bbTT.cli import ParserBuilder

EXPORT_MODULE = "bbTT.evaluation.export.pt2"
REEXEC_MARKER = "BBTT_EXPORT_REEXEC"  # set in the child so it never re-execs again


def exec_under_export_python(argv: list[str], python: str, setup: str | None) -> None:
    """
    Replace this process by ``python -m bbTT.evaluation.export.pt2 argv`` under another interpreter.

    ``$DNN_ROOT/src`` is put on ``PYTHONPATH`` so ``bbTT`` is importable there without an install
    (the package is a namespace package); the interpreter only has to provide torch and numpy.

    Args:
        argv (list[str]): Export arguments without the program name.
        python (str): Interpreter to run the export with (``EXPORT_PYTHON``).
        setup (str | None): Script sourced in a bash before the interpreter starts (``EXPORT_SETUP``), None for none.
    """
    env = dict(os.environ)
    source_dir = str(pathlib.Path(env["DNN_ROOT"]) / "src")
    env["PYTHONPATH"] = source_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env[REEXEC_MARKER] = "1"

    print(f"bbtt-export: running under {python}" + (f" after sourcing {setup}" if setup else ""))
    if setup:
        # $0 = setup script, $1 = interpreter, the rest are the export arguments
        script = 'source "$0" && exec "$1" -m ' + EXPORT_MODULE + ' "${@:2}"'
        os.execve("/bin/bash", ["bash", "-c", script, setup, python, *argv], env)
    else:
        os.execve(python, [python, "-m", EXPORT_MODULE, *argv], env)


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser; ``bbTT.evaluation.export.pt2.main`` parses with it.
    """
    return ParserBuilder(
        "load_checkpoint", "head", "add_activation",
        prog="bbtt-export",
        description=(
            "Export a trained checkpoint to torch-export (.pt2) with a dynamic batch dimension, one file per fold.\n\n"
            "With EXPORT_PYTHON set in config.sh the export runs under that interpreter (after sourcing EXPORT_SETUP if set), so the graph is written by the torch version of the framework that will load it."
        ),
        epilog=(
            "the export is named like its checkpoint: ${MODELS_DIR}/<name>_fold<k>.pt2\n"
            "examples:\n"
            "  bbtt-export -c_src my_first_run --fold 0,1      # training name, one export per fold\n"
            "  bbtt-export -c_src my_first_run_fold0.pt        # one checkpoint file"
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-export``; the export logic stays in ``bbTT.evaluation.export.pt2``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success.
    """
    if argv is None:
        argv = sys.argv[1:]

    # parse first, in this interpreter: the help and argument errors need neither torch nor the switch
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)
    if args.path is None:
        parser.error("--checkpoint_src/-c_src is required")

    export_python = os.environ.get("EXPORT_PYTHON", "")
    is_other_interpreter = bool(export_python) and pathlib.Path(export_python).resolve() != pathlib.Path(sys.executable).resolve()
    if is_other_interpreter and not os.environ.get(REEXEC_MARKER):
        # the other interpreter runs pt2.main, which comes back here with the marker set
        exec_under_export_python(argv, python=export_python, setup=os.environ.get("EXPORT_SETUP") or None)

    from bbTT.checkpoint.paths import CheckpointNotFoundError
    from bbTT.evaluation.export.pt2 import run  # local import: torch, only needed to run

    try:
        return run(args)
    except CheckpointNotFoundError as error:
        parser.error(str(error))
