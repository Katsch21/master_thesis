from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import pathlib
import re
import shlex
from collections.abc import Sequence
from typing import Any

from bbTT.checkpoint.paths import sanitize_name
from bbTT.cli import ParserBuilder

Point = dict[str, str]  # override path -> value, both as typed on the command line

BRACKETS: dict[str, str] = {"(": ")", "[": "]", "{": "}"}


@dataclasses.dataclass
class Run:
    """
    One training of the scan.

    Args:
        point (Point): Scanned overrides of the run.
        tensorboard_name (str): Tensorboard name, ``<base>-<tag>``.
        save_model_name (str): Checkpoint name handed to the training, ``<base>-<tag>`` without dots
            (see ``sanitize_name``), so it is the name that ends up on disk.
        overrides (list[str]): Shared overrides followed by the ones of the point, ``PATH=VALUE``.
        rebuild_cache (bool): Whether this run rebuilds the event cache, see :func:`resolve_cache_hashes`.
    """

    point: Point
    tensorboard_name: str
    save_model_name: str
    overrides: list[str]
    rebuild_cache: bool = False


def split_values(values: str) -> list[str]:
    """
    Split at the commas outside of brackets, so a value may be a tuple, list or dict: ``(1,2),(3,4)`` are two values.

    Args:
        values (str): Comma separated values.

    Returns:
        list[str]: Stripped values, empty ones are dropped.

    Raises:
        ValueError: If the brackets are not balanced.
    """
    parts: list[str] = []
    expected_closing: list[str] = []
    start = 0
    for index, character in enumerate(values):
        if character in BRACKETS:
            expected_closing.append(BRACKETS[character])
        elif character in BRACKETS.values():
            if not expected_closing or expected_closing.pop() != character:
                raise ValueError(f"unbalanced '{character}' in '{values}'")
        elif character == "," and not expected_closing:
            parts.append(values[start:index])
            start = index + 1
    if expected_closing:
        raise ValueError(f"missing '{expected_closing[-1]}' in '{values}'")
    parts.append(values[start:])
    return [part.strip() for part in parts if part.strip()]


def parse_scan(spec: str) -> tuple[str, list[str]]:
    """
    Split one ``--scan PATH=V1,V2,...`` argument.

    Args:
        spec (str): E.g. ``optimizer_config.lr=1e-3,3e-3`` or ``optimizer_config.adamw.betas=(0.9,0.98),(0.9,0.999)``.

    Returns:
        tuple[str, list[str]]: Path and its values.

    Raises:
        ValueError: If no ``=`` or no value is given, or the brackets of a value are not balanced.
    """
    path, separator, raw_values = spec.partition("=")
    try:
        values = split_values(raw_values)
    except ValueError as error:
        raise ValueError(f"--scan '{spec}': {error}") from error
    if not separator or not path.strip() or not values:
        raise ValueError(f"--scan '{spec}': expected PATH=VALUE[,VALUE...]")
    return path.strip(), values


def parse_grid(specs: Sequence[str]) -> dict[str, list[str]]:
    """
    Collect all ``--scan`` arguments into one grid.

    Args:
        specs (Sequence[str]): Raw ``--scan`` arguments.

    Returns:
        dict[str, list[str]]: Path -> values, in the order given.

    Raises:
        ValueError: If an argument is malformed or a path is scanned twice.
    """
    grid: dict[str, list[str]] = {}
    for spec in specs:
        path, values = parse_scan(spec)
        if path in grid:
            raise ValueError(f"--scan '{path}' is given twice, put all its values into one --scan")
        grid[path] = values
    return grid


def parse_point(specs: Sequence[str]) -> Point:
    """
    Build one explicit point from the entries of a ``--point``.

    Args:
        specs (Sequence[str]): ``PATH=VALUE`` entries of one ``--point``.

    Returns:
        Point: Path -> value.

    Raises:
        ValueError: If an entry has no ``=``, no path or no value.
    """
    point: Point = {}
    for spec in specs:
        path, separator, value = spec.partition("=")
        if not separator or not path.strip() or not value.strip():
            raise ValueError(f"--point entry '{spec}': expected PATH=VALUE")
        point[path.strip()] = value.strip()
    return point


def grid_points(grid: dict[str, list[str]]) -> list[Point]:
    """
    Cartesian product of the scanned values, in the order the paths were given.

    Args:
        grid (dict[str, list[str]]): Path -> values.

    Returns:
        list[Point]: One point per combination; empty for an empty grid.
    """
    if not grid:
        return []
    return [dict(zip(grid, combination)) for combination in itertools.product(*grid.values())]


def load_scan_file(path: pathlib.Path) -> tuple[list[Point], list[str]]:
    """
    Read a scan file: ``{"grid": {PATH: [values]}, "points": [{PATH: value}], "overrides": {PATH: value}}``,
    every key optional, values may be numbers or lists (converted to the string the command line would carry).

    Args:
        path (pathlib.Path): JSON file.

    Returns:
        tuple[list[Point], list[str]]: Points (grid product plus explicit points) and fixed overrides as ``PATH=VALUE``.

    Raises:
        ValueError: If the file is no JSON object of the layout above.
    """
    try:
        content: Any = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"scan file '{path}' is no valid json: {error}") from error
    if not isinstance(content, dict):
        raise ValueError(f"scan file '{path}': expected an object with 'grid', 'points' and/or 'overrides'")
    unknown = set(content) - {"grid", "points", "overrides"}
    if unknown:
        raise ValueError(f"scan file '{path}': unknown keys {sorted(unknown)}, expected 'grid', 'points', 'overrides'")

    # the layout is checked up front: a wrong type would otherwise surface as an AttributeError below
    raw_points = content.get("points", [])
    for key in ("grid", "overrides"):
        if not isinstance(content.get(key, {}), dict):
            raise ValueError(f"scan file '{path}': '{key}' must be an object of PATH: value(s)")
    if not isinstance(raw_points, list) or not all(isinstance(point, dict) for point in raw_points):
        raise ValueError(f"scan file '{path}': 'points' must be a list of objects with PATH: value")

    grid: dict[str, list[str]] = {}
    for key, values in content.get("grid", {}).items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"scan file '{path}': grid entry '{key}' must be a non-empty list of values")
        grid[key] = [str(value) for value in values]
    points = grid_points(grid) + [{key: str(value) for key, value in point.items()} for point in raw_points]
    overrides = [f"{key}={value}" for key, value in content.get("overrides", {}).items()]
    return points, overrides


def point_tag(point: Point) -> str:
    """
    Readable run suffix from the scanned fields only: last path segment plus value, e.g. ``lr1e-3-weight_decay0.1``.

    Args:
        point (Point): Path -> value.

    Returns:
        str: Tag, characters outside ``[A-Za-z0-9.+-]`` replaced by ``_``.
    """
    parts = [f"{path.rsplit('.', 1)[-1]}{value}" for path, value in point.items()]
    return re.sub(r"[^A-Za-z0-9.+-]", "_", "-".join(parts))


def build_runs(points: Sequence[Point], save_model_base: str, tensorboard_base: str, fixed: Sequence[str]) -> list[Run]:
    """
    Name every point and make sure no two runs write to the same checkpoint.

    The tag is built from the last path segment only, so different points can end up with the same name
    (``optimizer_config.lr=1e-3`` and ``scheduler_config.lr=1e-3``). The later run would overwrite the earlier
    one, therefore this is an error and such points belong into scans with different base names.

    Args:
        points (Sequence[Point]): Points of the scan.
        save_model_base (str): Base of the checkpoint names.
        tensorboard_base (str): Base of the tensorboard names.
        fixed (Sequence[str]): Overrides shared by all points, ``PATH=VALUE``.

    Returns:
        list[Run]: One run per point, in the order of the points.

    Raises:
        ValueError: If a point has no overrides or two points get the same name.
    """
    runs: list[Run] = []
    points_by_name: dict[str, list[Point]] = {}
    for point in points:
        if not point:
            raise ValueError("a point without overrides was given, every point needs at least one PATH=VALUE")
        tag = point_tag(point)
        # sanitized here already: the collision check below must compare the names as they end up on disk
        save_model_name = sanitize_name(f"{save_model_base}-{tag}")
        points_by_name.setdefault(save_model_name, []).append(point)
        runs.append(
            Run(
                point=point,
                tensorboard_name=f"{tensorboard_base}-{tag}",
                save_model_name=save_model_name,
                overrides=[*fixed, *(f"{path}={value}" for path, value in point.items())],
            )
        )

    collisions = {name: same for name, same in points_by_name.items() if len(same) > 1}
    if collisions:
        lines = ["points with the same run name would overwrite each other's checkpoints:"]
        for name, same in collisions.items():
            lines.append(f"  {name}")
            lines.extend(f"    {' '.join(f'{path}={value}' for path, value in point.items())}" for point in same)
        lines.append("remove duplicates, or split points that share the last path segment into scans with different -sn")
        raise ValueError("\n".join(lines))
    return runs


def resolve_cache_hashes(runs: Sequence[Run]) -> list[str]:
    """
    Build the config of every run exactly as the training does and return the hash of its event cache.

    This is the validation of the scan: a wrong path or value is found here for all points, before the first
    training starts, instead of when its point is reached. The hashes tell which runs share an event cache.

    Args:
        runs (Sequence[Run]): Runs of the scan.

    Returns:
        list[str]: ``DataConfig.content_hash()`` per run, in the order of the runs.

    Raises:
        ValueError: If the overrides of at least one run are invalid, the message lists every failing run.
    """
    # local imports: the configs pull in torch, which the bare call (help) does not need
    from bbTT.checkpoint.resume import apply_overrides, parse_override
    from bbTT.configs.full_config import FullConfig

    hashes: list[str] = []
    errors: list[str] = []
    for run in runs:
        config = FullConfig()
        try:
            apply_overrides(config, [parse_override(spec) for spec in run.overrides], log=False)
        except (ValueError, AttributeError) as error:
            errors.append(f"  {run.save_model_name}: {error}")
            continue
        hashes.append(config.dataset_config.content_hash())
    if errors:
        raise ValueError("\n".join(["invalid overrides, nothing was trained:", *errors]))
    return hashes


def mark_cache_rebuilds(runs: Sequence[Run], cache_hashes: Sequence[str]) -> None:
    """
    Set ``rebuild_cache`` on the first run of every event cache, so a scan rebuilds each cache once instead of per point.

    Args:
        runs (Sequence[Run]): Runs of the scan, changed in place.
        cache_hashes (Sequence[str]): Cache hash per run, see :func:`resolve_cache_hashes`.
    """
    seen: set[str] = set()
    for run, cache_hash in zip(runs, cache_hashes):
        run.rebuild_cache = cache_hash not in seen
        seen.add(cache_hash)


def train_command(run: Run, extra: Sequence[str]) -> list[str]:
    """
    The equivalent ``bbtt-train`` call of one run, e.g. to hand it to a batch system.

    Args:
        run (Run): Run of the scan.
        extra (Sequence[str]): Further bbtt-train arguments passed through to every run (checkpoint suffix, -ns).

    Returns:
        list[str]: Command as argv.
    """
    rebuild = ["-rc"] if run.rebuild_cache else []
    return ["bbtt-train", "-tn", run.tensorboard_name, "-sn", run.save_model_name, *extra, *rebuild, "-o", *run.overrides]


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "tensorboard_name", "checkpoint_naming", "cache", "override", "scan_sources", "dry_run", "print_commands",
        prog="bbtt-train-scan",
        description="Run a series of trainings that differ in config overrides: a grid, explicit points or a scan file, one after another.",
        epilog=(
            "scan semantics:\n"
            "  -sn/-tn are base names, every point gets '<base>-<tag>' with the tag built from its scanned values;\n"
            "  two points with the same name are an error. -o overrides are shared by all points, applied first.\n"
            "  -rc rebuilds the event cache once per data config (the first point of each), the others read it;\n"
            "  with --print-commands run that first command before the others.\n"
            "examples:\n"
            "  bbtt-train-scan -sn lrscan --scan optimizer_config.lr=1e-3,3e-3 --dry-run\n"
            "  bbtt-train-scan -sn lrscan --point optimizer_config.lr=1e-3 scheduler_config.half_cosine.T_max=5000 -o training_config.seed=1\n"
            "  bbtt-train-scan -sn lrscan --file scan.json --print-commands"
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-train-scan``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success; the first failing point aborts the scan with its exception.
    """
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)
    if args.save_model_name is None:
        parser.error("--save_model_name/-sn is required: the base name of the scan")

    # every input problem is reported by the parser before anything is trained
    try:
        points = grid_points(parse_grid(args.scan)) + [parse_point(specs) for specs in args.point]
        fixed = list(args.overrides)
        if args.file is not None:
            file_points, file_overrides = load_scan_file(args.file)
            points += file_points
            fixed = file_overrides + fixed  # command line overrides win over the file
        if not points:
            raise ValueError("no points: give --scan, --point or --file")
        runs = build_runs(points, save_model_base=args.save_model_name, tensorboard_base=args.tensorboard_name or args.save_model_name, fixed=fixed)
        cache_hashes = resolve_cache_hashes(runs)
    except ValueError as error:
        parser.error(str(error))
    if args.rebuild_cache:
        mark_cache_rebuilds(runs, cache_hashes)

    if args.print_commands:
        extra = (["-cs", args.checkpoint_suffix] if args.checkpoint_suffix else []) + ([] if args.save_cache else ["-ns"])
        for run in runs:
            print(shlex.join(train_command(run, extra)))
        return 0

    # the names as they end up on disk: the training appends the suffix to the checkpoint name
    suffix = sanitize_name(f"-{args.checkpoint_suffix}") if args.checkpoint_suffix else ""
    width = max(len(run.save_model_name) for run in runs) + len(suffix)
    print(f"{len(runs)} points, shared overrides: {' '.join(fixed) or 'none'}")
    for index, run in enumerate(runs, start=1):
        note = "  [rebuilds cache]" if run.rebuild_cache else ""
        print(f"  {index:>3}  {run.save_model_name + suffix:<{width}}  {' '.join(f'{path}={value}' for path, value in run.point.items())}{note}")
    if args.dry_run:
        return 0

    from bbTT.train.train import train  # local import: torch, only needed to run

    for index, run in enumerate(runs, start=1):
        print(f"\n=== point {index}/{len(runs)}: {run.save_model_name}{suffix} ===")
        # an exception aborts the whole scan, the remaining points are listed above for a restart
        train(
            tensorboard_name=run.tensorboard_name,
            save_model_name=run.save_model_name,
            checkpoint_suffix=args.checkpoint_suffix,
            rebuild_cache=run.rebuild_cache,
            save_cache=args.save_cache,
            overrides=run.overrides,
        )
    return 0
