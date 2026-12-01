"""
Export a trained checkpoint to torch-export (.pt2) with a dynamic batch dimension, one file per fold.

With ``EXPORT_PYTHON`` set in config.sh the export runs under that interpreter (after sourcing ``EXPORT_SETUP``
if set), so the graph is written by the torch version of the framework that will load it.

Usage: ``bbtt-export --checkpoint_src my_run --fold 0,1,2`` (options: ``--head``, ``--add_activation``).
"""
from __future__ import annotations

import os
import pathlib
import sys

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

    export_python = os.environ.get("EXPORT_PYTHON", "")
    is_other_interpreter = bool(export_python) and pathlib.Path(export_python).resolve() != pathlib.Path(sys.executable).resolve()
    if argv and is_other_interpreter and not os.environ.get(REEXEC_MARKER):
        # a bare call shows the help in this interpreter, the real export switches
        exec_under_export_python(argv, python=export_python, setup=os.environ.get("EXPORT_SETUP") or None)

    from bbTT.evaluation.export.pt2 import main as export_main  # local import: torch, only needed to run

    return export_main(argv)
