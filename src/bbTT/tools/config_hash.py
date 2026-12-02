from __future__ import annotations

import argparse
import json
import os
import pathlib

from bbTT.cli import ParserBuilder


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "current", "entries",
        prog="bbtt-config-hash",
        description="Show the cache hash of the current DataConfig and the entries it is computed from.",
        epilog="examples:\n  bbtt-config-hash --current\n  bbtt-config-hash --entries   # why the hash is what it is",
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-config-hash``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success.
    """
    args = ParserBuilder.parse(build_parser(), argv)

    from bbTT.configs.io_config import DataConfig  # local import: keeps the bare call (help) fast

    config = DataConfig()
    cache_dir = pathlib.Path(os.environ["CACHE_DIR"]) / config.content_hash()
    state = "exists" if cache_dir.exists() else "not built"
    print(f"{config.content_hash()}  {cache_dir} ({state})")

    if args.entries:
        # cache_entries holds tuples and dicts of plain data; sort_keys matches the hashing order
        print(json.dumps(config.cache_entries(), indent=2, sort_keys=True, default=list))
    return 0
