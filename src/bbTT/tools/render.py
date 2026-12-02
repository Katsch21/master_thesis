"""
Text rendering shared by the tools: every table gets a title with its row count, a rule above and below, and
a lighter rule wherever the first index level changes (the categories of sum-sizes, the sub configs of a
checkpoint). Plain ``-`` so the output reads the same in a terminal, a batch log and through grep.
"""
from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from typing import Any

import pandas as pd

from bbTT.monitoring.logger.log_level import FOREGROUND, RESET

RULE = "-"
INNER_RULE = "- "
DOTTED_RULE = "."


def colorize(text: str, highlight: dict[str, str]) -> str:
    """
    Color whole words of an already formatted text, only when stdout is a terminal (logs stay plain).

    The color codes are added after the layout is done, so column widths and rules keep their alignment.

    Args:
        text (str): Rendered text.
        highlight (dict[str, str]): Word -> color name of ``log_level.FOREGROUND``.

    Returns:
        str: The text with the words wrapped in color codes, unchanged without a terminal.
    """
    if not highlight or not sys.stdout.isatty():
        return text
    for word, color in highlight.items():
        text = re.sub(rf"(?<![\w-]){re.escape(word)}(?![\w-])", f"{FOREGROUND[color]}{word}{RESET}", text)
    return text


def note(text: str, color: str = "yellow") -> str:
    """
    Args:
        text (str): A line that should catch the eye, e.g. "nothing deleted".
        color (str): Color name of ``log_level.FOREGROUND``.

    Returns:
        str: The line colored for a terminal, plain otherwise.
    """
    return f"{FOREGROUND[color]}{text}{RESET}" if sys.stdout.isatty() else text


def rule(width: int, inner: bool = False, dotted: bool = False) -> str:
    """
    Args:
        width (int): Length of the line.
        inner (bool): Lighter dashed rule for a change inside a table instead of its frame.
        dotted (bool): Dotted separator between entries of a listing (the frame stays ``-``).

    Returns:
        str: The rule.
    """
    if dotted:
        return DOTTED_RULE * width
    return (INNER_RULE * width)[:width].rstrip() if inner else RULE * width


def fold_list(folds: Iterable[str]) -> str:
    """
    Args:
        folds (Iterable[str]): Fold labels as found in file or directory names, e.g. "0", "10".

    Returns:
        str: The folds space separated in numeric order (non-numeric labels last), ``-`` for none.
    """
    # numeric sort: as text "10" would come before "2"
    ordered = sorted(folds, key=lambda fold: (not fold.isdigit(), int(fold) if fold.isdigit() else 0, fold))
    return " ".join(ordered) or "-"


def table(frame: pd.DataFrame, title: str, highlight: dict[str, str] | None = None, **to_string: Any) -> str:
    """
    Render a DataFrame framed by rules, with an inner rule at every change of the first index level.

    Args:
        frame (pd.DataFrame): Table to render; a MultiIndex marks the groups by its first level.
        title (str): Shown above the frame with the row count.
        highlight (dict[str, str] | None): Words to color on a terminal, see :func:`colorize`.
        **to_string (Any): Passed to ``DataFrame.to_string`` (e.g. formatters).

    Returns:
        str: Title, rule, table with inner rules, rule.
    """
    lines = frame.to_string(**to_string).splitlines() if len(frame) else ["(empty)"]
    width = max(len(line) for line in lines)
    rows = f"{len(frame)} row" + ("" if len(frame) == 1 else "s")
    body_start = len(lines) - len(frame)  # header lines: column names and index names
    if isinstance(frame.index, pd.MultiIndex) and len(frame):
        groups = frame.index.get_level_values(0)
        rendered = lines[:body_start]
        for position, line in enumerate(lines[body_start:]):
            if position and groups[position] != groups[position - 1]:
                rendered.append(rule(width, inner=True))
            rendered.append(line)
        lines = rendered
    return colorize("\n".join([f"{title} ({rows})", rule(width), *lines, rule(width)]), highlight or {})


def block(title: str, lines: list[str]) -> str:
    """
    Render plain lines (not a table) under a title, framed the same way.

    Args:
        title (str): Shown above the frame.
        lines (list[str]): Content lines.

    Returns:
        str: Title, rule, lines, rule.
    """
    width = max([len(title), *(len(line) for line in lines)])
    return "\n".join([title, rule(width), *lines, rule(width)])
