from __future__ import annotations

import argparse
import importlib
import pathlib
import textwrap

from bbTT.cli import ParserBuilder

TOOLS_DIR = pathlib.Path(__file__).parent


def tool_parsers() -> dict[str, argparse.ArgumentParser]:
    """
    Import every tool module of this package and collect its parser.

    A tool is a module that defines ``build_parser``; the tool modules keep torch out of their imports,
    so this is cheap. The command name follows the module name (``sum_sizes`` -> ``bbtt-sum-sizes``).

    Returns:
        dict[str, argparse.ArgumentParser]: Command name -> parser, sorted by name.
    """
    parsers = {}
    for path in sorted(TOOLS_DIR.glob("[!_]*.py")):
        module = importlib.import_module(f"bbTT.tools.{path.stem}")
        if hasattr(module, "build_parser"):
            parsers["bbtt-" + path.stem.replace("_", "-")] = module.build_parser()
    return parsers


def description_line(parser: argparse.ArgumentParser) -> str:
    """
    Args:
        parser (argparse.ArgumentParser): A tool's parser.

    Returns:
        str: First line of its description.
    """
    first = (parser.description or "").strip().splitlines()
    return first[0] if first else ""


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser.
    """
    return ParserBuilder(
        "tool",
        prog="bbtt-help",
        description="List the bbtt-* command line tools with a short description and their usage, or show the full help of one tool.",
        epilog="examples:\n  bbtt-help\n  bbtt-help sum-sizes",
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-help``; unlike the other tools a bare call is the listing, not the help.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success, 2 for an unknown tool.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    parsers = tool_parsers()

    if args.tool is not None:
        command = args.tool if args.tool.startswith("bbtt-") else f"bbtt-{args.tool}"
        if command not in parsers:
            parser.error(f"unknown tool '{command}', known: {', '.join(parsers)}")
        print(parsers[command].format_help())
        return 0

    width = max(len(command) for command in parsers)
    for command, tool_parser in parsers.items():
        print(f"{command.ljust(width)}  {description_line(tool_parser)}")
        usage = tool_parser.format_usage().replace("usage: ", "", 1).strip()
        print(textwrap.indent(usage, " " * (width + 2)))
    return 0
