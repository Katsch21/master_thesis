from __future__ import annotations

import argparse
import inspect
import textwrap

import pandas as pd

from bbTT.cli import ParserBuilder, types
from bbTT.cli.builder import FLAGS, GROUPS
from bbTT.tools import render


def shown_default(default: object) -> object:
    """
    Args:
        default (object): Default of an argparse action.

    Returns:
        object: The default, or ``""`` when there is nothing to show (None, False of a switch, an empty
        string or list). A 0 is a value and is shown.
    """
    # identity checks for None/False: with "in (None, False)" a 0 would be hidden as well, since 0 == False
    nothing_to_show = default is None or default is False or default is argparse.SUPPRESS or default == "" or default == []
    return "" if nothing_to_show else default


def flag_table() -> pd.DataFrame:
    """
    Describe every flag by applying it to a scratch parser and reading the argument it added.

    Returns:
        pd.DataFrame: Index flag name; columns ``option``, ``dest``, ``default``, ``help``.
    """
    rows = {}
    for name, flag in FLAGS.items():
        scratch = argparse.ArgumentParser(add_help=False)
        flag(scratch)
        action = scratch._actions[-1]
        rows[name] = {
            "option": " ".join(action.option_strings) or action.dest,
            "dest": action.dest,
            "default": shown_default(action.default),
            "help": action.help or "",
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("flag")


def group_table() -> pd.DataFrame:
    """
    Describe every group by the flags it adds and whether it adds them as a mutually exclusive choice.

    Returns:
        pd.DataFrame: Index group name; columns ``kind``, ``flags``, ``doc``.
    """
    option_to_flag = {row.option: name for name, row in flag_table().iterrows()}
    rows = {}
    for name, group in GROUPS.items():
        scratch = argparse.ArgumentParser(add_help=False)
        group(scratch)
        members = [option_to_flag.get(" ".join(action.option_strings) or action.dest, "?") for action in scratch._actions]
        exclusive = scratch._mutually_exclusive_groups
        kind = ("selection, exactly one" if exclusive[0].required else "selection, at most one") if exclusive else "dependent"
        rows[name] = {"kind": kind, "flags": " ".join(members), "doc": (group.__doc__ or "").strip().replace("``", "")}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("group")


def type_table() -> pd.DataFrame:
    """
    Returns:
        pd.DataFrame: Index validator name; column ``doc`` (first line of its docstring).
    """
    rows = {
        name: {"doc": (function.__doc__ or "").strip().splitlines()[0]}
        for name, function in inspect.getmembers(types, inspect.isfunction)
        if function.__module__ == types.__name__
    }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("type")


def tool_table() -> pd.DataFrame:
    """
    Which flags every tool takes, read back from its parser.

    Returns:
        pd.DataFrame: Index command; column ``flags`` (names in parser order).
    """
    from bbTT.tools.help import tool_parsers

    option_to_flag = {row.option: name for name, row in flag_table().iterrows()}
    rows = {}
    for command, parser in tool_parsers().items():
        names = [option_to_flag.get(" ".join(action.option_strings) or action.dest) for action in parser._actions]
        rows[command] = {"flags": " ".join(name for name in names if name)}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("tool")


def format_flags(table: pd.DataFrame, width: int = 100) -> str:
    """
    One block per flag: name, option strings and default on the first line, the help text wrapped below,
    the blocks separated by dotted lines.

    Args:
        table (pd.DataFrame): As returned by :func:`flag_table`.
        width (int): Line width of the listing.

    Returns:
        str: The listing.
    """
    blocks = []
    for name, row in table.iterrows():
        default = f"  (default: {row.default})" if row.default != "" else ""
        head = f"  {name:<18} {row.option}{default}"
        body = textwrap.fill(row.help, width=width, initial_indent=" " * 21, subsequent_indent=" " * 21)
        blocks.append(f"{head}\n{body}")
    return f"\n{render.rule(width, dotted=True)}\n".join(blocks)


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "flags_", "groups_", "types_", "tools", "all_",
        prog="bbtt-arguments",
        description="Overview of the command line definitions in bbTT.cli: flags, groups, validators and which tool takes what.",
        epilog="examples:\n  bbtt-arguments --all\n  bbtt-arguments --groups --tools",
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-arguments``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success.
    """
    args = ParserBuilder.parse(build_parser(), argv)
    sections = [
        ("flags", args.flags, flag_table),
        ("groups", args.groups, group_table),
        ("types", args.types, type_table),
        ("tools", args.tools, tool_table),
    ]
    with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
        for title, wanted, table in sections:
            if wanted or args.all:
                frame = table()
                print(render.block(f"{title} ({len(frame)})", format_flags(frame).splitlines()) if title == "flags" else render.table(frame, title))
                print()
    return 0
