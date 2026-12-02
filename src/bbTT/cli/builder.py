"""
ParserBuilder: a tool names the groups it takes and gets an argparse parser; ``parse`` reads the arguments
and shows the help on a bare call, so every bbtt-* tool behaves the same.
"""
from __future__ import annotations

import argparse
import inspect
import sys
from typing import Callable

from bbTT.cli import flags, groups


def _public_functions(module) -> dict[str, Callable]:
    """
    Args:
        module: ``flags`` or ``groups``.

    Returns:
        dict[str, Callable]: Name -> function for every public function defined in the module.
    """
    return {
        name: function
        for name, function in inspect.getmembers(module, inspect.isfunction)
        if not name.startswith("_") and function.__module__ == module.__name__
    }


GROUPS: dict[str, Callable] = _public_functions(groups)
FLAGS: dict[str, Callable] = _public_functions(flags)

# a name must mean one thing: either a group or a flag, never both
_CLASHES = sorted(set(GROUPS) & set(FLAGS))
if _CLASHES:
    raise ImportError(f"cli.groups and cli.flags both define {_CLASHES}, rename the group(s)")


class ParserBuilder:
    """
    Composes an argparse parser from named groups (``cli.groups``) and single flags (``cli.flags``).

    Example:
        builder = ParserBuilder("load_checkpoint", "head", "add_activation", prog="bbtt-export", description=__doc__)
        args = builder.parse(argv)
    """

    def __init__(self, *names: str, prog: str | None = None, description: str = "", epilog: str = "") -> None:
        """
        Args:
            *names (str): Groups (``cli.groups``) or flags (``cli.flags``) to add, in this order.
            prog (str | None, optional): Program name in the usage line, e.g. "bbtt-train". Defaults to argparse's choice.
            description (str, optional): Shown at the top of --help, usually the tool's module docstring. Defaults to "".
            epilog (str, optional): Shown at the bottom of --help, line breaks are kept; use it for examples. Defaults to "".

        Raises:
            ValueError: If a name is neither a group nor a flag.
        """
        self.parser = argparse.ArgumentParser(
            prog=prog,
            description=description,
            epilog=epilog,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        for name in names:
            adder = GROUPS.get(name) or FLAGS.get(name)
            if adder is None:
                raise ValueError(f"'{name}' is neither a group {sorted(GROUPS)} nor a flag {sorted(FLAGS)}")
            adder(self.parser)

    @staticmethod
    def parse(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> argparse.Namespace:
        """
        Parse the arguments; without any argument the help is printed and the program exits with 0.

        Args:
            parser (argparse.ArgumentParser): Parser to use, e.g. a tool's ``build_parser()``.
            argv (list[str] | None, optional): Arguments without the program name. Defaults to ``sys.argv[1:]``.

        Returns:
            argparse.Namespace: The parsed arguments.
        """
        if argv is None:
            argv = sys.argv[1:]
        if not argv:
            parser.print_help()
            raise SystemExit(0)
        return parser.parse_args(argv)
