from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
from typing import Any

import pandas as pd

from bbTT.cli import ParserBuilder
from bbTT.tools import render

MISSING = "-"  # shown for a statistics file whose fingerprint does not say which statistic it holds (older files)


def feature_table(names: list[str], prefix: str, used: set[str]) -> pd.DataFrame:
    """
    One row per feature of the registry.

    Args:
        names (list[str]): Feature names to list, in this order.
        prefix (str): Column prefix of the current production, see ``eras.column_prefix``.
        used (set[str]): Features the current config trains on, marked in the ``used`` column.

    Returns:
        pd.DataFrame: Index name; columns ``used``, ``kind``, ``dummy``, ``column``, ``unavailable_in``, ``values``.
    """
    from bbTT.data_handling.features import FEATURES

    rows = {}
    for name in names:
        spec = FEATURES[name]
        rows[name] = {
            "used": "*" if name in used else "",
            "kind": spec.kind,
            "dummy": "" if spec.dummy is None else spec.dummy,
            "column": spec.column_name(prefix) + (f"  <- {spec.jagged[0]}[{spec.jagged[1]}]" if spec.jagged else ""),
            "unavailable_in": " ".join(sorted(spec.unavailable_in)),
            "values": " ".join(map(str, spec.values)),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("feature")


def statistics_files(cache_dir: pathlib.Path) -> list[pathlib.Path]:
    """
    Args:
        cache_dir (pathlib.Path): ``$CACHE_DIR/<hash>``.

    Returns:
        list[pathlib.Path]: ``training_statistics_<fingerprint>.json`` files, newest first.
    """
    return sorted(cache_dir.glob("training_statistics_*.json"), key=lambda path: path.stat().st_mtime, reverse=True)


def fingerprint_of(path: pathlib.Path) -> str:
    """
    Args:
        path (pathlib.Path): Statistics file.

    Returns:
        str: The fingerprint hash in the file name.
    """
    return path.stem.replace("training_statistics_", "")


def statistic_label(fingerprint: dict[str, Any]) -> tuple[str, str]:
    """
    Which statistic a file holds, read from its fingerprint (see ``FeatureStatisticCache.build_fingerprint``).

    Args:
        fingerprint (dict[str, Any]): The ``fingerprint`` entry of a statistics file.

    Returns:
        tuple[str, str]: Name of the statistic ("mean_std", "quantile") and its settings as ``key=value``
        pairs; ``MISSING`` for the name when the file was written before the statistic was stored.
    """
    settings = " ".join(f"{key}={value}" for key, value in fingerprint.get("active_config", {}).items())
    return fingerprint.get("active_statistic", MISSING), settings


def overview(files: list[pathlib.Path]) -> pd.DataFrame:
    """
    One row per statistics file with what its fingerprint says.

    Args:
        files (list[pathlib.Path]): Statistics files.

    Returns:
        pd.DataFrame: Index fingerprint; columns ``statistic``, ``settings``, ``eras``, ``split``, ``features``,
        ``dummy``, ``modified``.
    """
    rows = {}
    for path in files:
        content = json.loads(path.read_text())
        fingerprint = content["fingerprint"]
        statistic, settings = statistic_label(fingerprint)
        rows[fingerprint_of(path)] = {
            # first columns: two files of the same eras and split differ only in the statistic
            "statistic": statistic,
            "settings": settings,
            "eras": " ".join(fingerprint["eras"]),
            "split": " ".join(f"{key}={value}" for key, value in fingerprint["split"].items()),
            "features": len(content["features"]),
            "dummy": fingerprint["return_dummy"],
            "modified": datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("fingerprint")


def statistics_table(path: pathlib.Path) -> pd.DataFrame:
    """
    The per-feature numbers of one statistics file.

    Args:
        path (pathlib.Path): Statistics file.

    Returns:
        pd.DataFrame: Index feature (tensor column order); columns ``mean``, ``std``, ``padding``. The columns are
        named after what the standardization layer does with them (subtract, divide); what they measure depends
        on the statistic of the file, see :func:`statistic_label`.
    """
    content = json.loads(path.read_text())
    return pd.DataFrame(
        {"mean": content["mean"], "std": content["std"], "padding": content["padding"]},
        index=pd.Index(content["features"], name="feature"),
    )


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "features_selection", "hash_",
        prog="bbtt-features",
        description=(
            "The input features: the registry (--all), the features of the current config (--current), and the cached "
            "standardization statistics of a cache (--statistics lists the files, --show one file's mean, std, padding)."
        ),
        epilog=(
            "examples:\n"
            "  bbtt-features --current               # configured features in tensor column order\n"
            "  bbtt-features --all                   # whole registry, configured ones marked with *\n"
            "  bbtt-features --statistics            # statistics files of the current cache\n"
            "  bbtt-features --show latest           # mean, std, padding per feature\n"
            "  bbtt-features --show <fingerprint> --hash d20a14e52e"
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-features``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success.
    """
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)
    if args.hash is not None and not (args.statistics or args.show):
        parser.error("--hash: only valid with --statistics or --show")

    from bbTT.configs.io_config import DataConfig  # local import: keeps the bare call (help) fast

    config = DataConfig()
    with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None, "display.float_format", "{:.6g}".format):
        if args.current or args.all:
            from bbTT.data_handling.features import FEATURES

            used = [*config.continuous_features, *config.categorical_features]
            names = list(FEATURES) if args.all else used
            title = (
                f"{'configured features' if args.current else 'feature registry'}: eras {' '.join(config.eras)}, production {config.production}, "
                f"configured {len(config.continuous_features)} continuous + {len(config.categorical_features)} categorical"
            )
            table = feature_table(names, prefix=config.data_prefix, used=set(used))
            if args.current:
                table = table.drop(columns="used")  # every listed feature is used
            print(render.table(table, title))
            return 0

        # --- statistics ---------------------------------------------------------------------------------------
        cache_hash = config.content_hash() if args.hash in (None, "current") else args.hash
        cache_dir = pathlib.Path(os.environ["CACHE_DIR"]) / cache_hash
        files = statistics_files(cache_dir)
        if not files:
            parser.error(f"no training_statistics_*.json in {cache_dir}")
        if args.statistics:
            print(render.table(overview(files), f"statistics files in {cache_dir}"))
            return 0
        matches = files[:1] if args.show == "latest" else [path for path in files if fingerprint_of(path) == args.show]
        if not matches:
            parser.error(f"no statistics file with fingerprint '{args.show}', known: {', '.join(map(fingerprint_of, files))}")
        statistic, settings = statistic_label(json.loads(matches[0].read_text())["fingerprint"])
        title = f"{matches[0].name} in {cache_dir}, statistic: {statistic}" + (f" ({settings})" if settings else "")
        print(render.table(statistics_table(matches[0]), title))
        if statistic == "quantile":
            # the column names follow the layer, for this statistic they hold other quantities
            print("quantile: 'mean' is the median, 'std' the mean distance of the median to the left and right quantile")
    return 0
