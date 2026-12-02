"""
Argument groups: bundles of flags that depend on each other, so a tool cannot take one and forget the other.
A plain group adds its flags to the parser; a selection adds them as a mutually exclusive choice. Independent
flags are no group, a tool names them one by one. Groups that only one tool uses live here as well, so the
whole command line of the project is in cli/.
"""
from __future__ import annotations

import argparse
from typing import Callable

from bbTT.cli import flags

Flag = Callable[[flags.Target], None]


def _selection(parser: argparse.ArgumentParser, *members: Flag, required: bool) -> None:
    """
    Add *members* as a mutually exclusive choice.

    Args:
        parser (argparse.ArgumentParser): Parser of the tool.
        *members (Flag): Flags of the choice.
        required (bool): Whether exactly one (True) or at most one (False) must be given.
    """
    exclusive = parser.add_mutually_exclusive_group(required=required)
    for member in members:
        member(exclusive)


# --- dependent flags --------------------------------------------------------------------------------------

def load_checkpoint(parser: argparse.ArgumentParser) -> None:
    """``-c_src`` and ``--fold``: a fold names one file of the checkpoint."""
    flags.checkpoint_src(parser)
    flags.fold(parser)


def checkpoint_naming(parser: argparse.ArgumentParser) -> None:
    """``-sn`` and ``-cs``: the suffix is appended to the name."""
    flags.save_model_name(parser)
    flags.checkpoint_suffix(parser)


def cache(parser: argparse.ArgumentParser) -> None:
    """``-rc`` and ``-ns``: how a rebuilt cache is handled."""
    flags.rebuild_cache(parser)
    flags.save_cache(parser)


def scan_sources(parser: argparse.ArgumentParser) -> None:
    """``--scan``, ``--point`` and ``--file``: the three sources of scan points, at least one is needed."""
    flags.scan(parser)
    flags.point(parser)
    flags.file_(parser)


# --- selections (exactly one, or at most one) -------------------------------------------------------------

def cache_selection(parser: argparse.ArgumentParser) -> None:
    """``--current | --hash``, neither means current."""
    _selection(parser, flags.current, flags.hash_, required=False)


def features_selection(parser: argparse.ArgumentParser) -> None:
    """``--current | --all | --statistics | --show``, one of them."""
    _selection(parser, flags.current, flags.all_, flags.statistics, flags.show, required=True)


def cache_mode(parser: argparse.ArgumentParser) -> None:
    """``--ls | --files | --prune``, at most one (the protected-list flags work without a mode)."""
    _selection(parser, flags.ls, flags.files, flags.prune, required=False)


def models_mode(parser: argparse.ArgumentParser) -> None:
    """``--ls | --prune | --results``, at most one (the protected-list flags work without a mode)."""
    _selection(parser, flags.ls, flags.prune, flags.results, required=False)


def prune_mode(parser: argparse.ArgumentParser) -> None:
    """``--ls | --prune``, at most one (the protected-list flags work without a mode)."""
    _selection(parser, flags.ls, flags.prune, required=False)


def tb_selection(parser: argparse.ArgumentParser) -> None:
    """``--all | --filter``, one of them."""
    _selection(parser, flags.all_, flags.filter_, required=True)
