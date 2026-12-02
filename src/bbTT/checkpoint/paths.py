"""
The one place that knows how checkpoints are named and found: ``<name>_fold<k>.pt`` in ``MODELS_DIR``.
Building a file name, splitting it again and turning a command line value (``-c_src``, ``--resume``) into
checkpoint files all happen here, so every tool reads a value the same way. Free of torch on purpose.
"""
from __future__ import annotations

import dataclasses
import os
import pathlib
import re
from collections.abc import Sequence
from typing import Any

from bbTT.monitoring.logger.logger import get_logger

logger_inst = get_logger(__name__)

CHECKPOINT_SUFFIX = ".pt"
EXPORT_SUFFIX = ".pt2"
DEFAULT_FOLDS: tuple[int, ...] = (0,)  # folds of a training name when --fold is not given

# "<name>_fold<k>": the part of a checkpoint or export file name in front of the suffix
_FOLD_PATTERN = re.compile(r"^(?P<name>.+)_fold(?P<fold>\d+)$")
# how many trainings the "not found" message lists before it points to bbtt-models
_MAX_LISTED_TRAININGS = 30


class CheckpointNotFoundError(FileNotFoundError):
    """A command line value names a checkpoint that does not exist; the tools report it as an argument error."""


@dataclasses.dataclass(frozen=True)
class CheckpointSource:
    """
    One checkpoint file a tool works on, as resolved from the command line.

    Args:
        path (pathlib.Path): The checkpoint file, it exists.
        name (str): Training name without ``_fold<k>``, used to name what is derived from the checkpoint.
        requested_folds (tuple[int, ...] | None): Folds asked for on the command line. For a training name
            this is the one fold of the file. For a checkpoint file it is the --fold value, None if not given;
            the fold of a file is decided by the checkpoint itself, see :func:`checkpoint_fold`.
    """

    path: pathlib.Path
    name: str
    requested_folds: tuple[int, ...] | None


def models_dir() -> pathlib.Path:
    """
    Returns:
        pathlib.Path: Directory where checkpoints live, from the ``MODELS_DIR`` environment variable.
    """
    return pathlib.Path(os.environ["MODELS_DIR"])


def sanitize_name(name: str) -> str:
    """
    Make a training name safe as part of a file name: every "." becomes "p" (``weight_decay0.1`` ->
    ``weight_decay0p1``). pathlib reads everything after the last dot as the file suffix, so a dot in the
    name let ``<name>_fold<k>`` lose its tail and several trainings wrote to the same file.

    Call it once where a name is created (``train.train``, the scan), everything after that only sees
    names without a dot.

    Args:
        name (str): Training name as given by the user or built by a scan.

    Returns:
        str: The name without dots; unchanged if it had none.
    """
    return name.replace(".", "p")


def checkpoint_file_name(name: str, fold: int | str) -> str:
    """
    Args:
        name (str): Name of the training.
        fold (int | str): Fold the checkpoint belongs to.

    Returns:
        str: ``<name>_fold<fold>.pt``
    """
    # built as text, not with with_suffix(): that would replace everything after a dot in the name.
    # Names are sanitized where they are created, this is the safety net for a name that slipped through.
    return f"{name}_fold{fold}{CHECKPOINT_SUFFIX}"


def export_file_name(name: str, fold: int | str) -> str:
    """
    Args:
        name (str): Name of the training.
        fold (int | str): Fold the exported model belongs to.

    Returns:
        str: ``<name>_fold<fold>.pt2``, the same scheme as the checkpoint it was exported from.
    """
    return f"{name}_fold{fold}{EXPORT_SUFFIX}"


def checkpoint_path(name: str, fold: int | str) -> pathlib.Path:
    """
    The one place that defines where a checkpoint of a training is stored.
    Multiple places in the codebase consume a checkpoint path. This function centralizes the logic of how to construct a checkpoint path.

    Args:
        name (str): Name of the training, the command line --save_model_name.
        fold (int | str): Fold the checkpoint belongs to.

    Returns:
        pathlib.Path: ``<MODELS_DIR>/<name>_fold<fold>.pt``
    """
    return models_dir() / checkpoint_file_name(name, fold)


def split_checkpoint_name(path: pathlib.Path) -> tuple[str, int | None]:
    """
    The reverse of :func:`checkpoint_file_name` and :func:`export_file_name`.

    Args:
        path (pathlib.Path): Checkpoint (``.pt``) or export (``.pt2``) file.

    Returns:
        tuple[str, int | None]: Training name and fold. A file that does not follow ``<name>_fold<k>`` gives its
        file name without the suffix and None.
    """
    stem = path.name
    # exactly the known suffix is removed, not "everything after the last dot" as path.stem would do
    for suffix in (EXPORT_SUFFIX, CHECKPOINT_SUFFIX):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    match = _FOLD_PATTERN.match(stem)
    if match is None:
        return stem, None
    return match["name"], int(match["fold"])


def available_trainings(directory: pathlib.Path) -> dict[str, list[int]]:
    """
    Args:
        directory (pathlib.Path): Directory with checkpoint files.

    Returns:
        dict[str, list[int]]: Training name -> sorted folds that have a ``<name>_fold<k>.pt`` file, sorted by name.
    """
    trainings: dict[str, list[int]] = {}
    if directory.is_dir():
        for path in sorted(directory.glob(f"*{CHECKPOINT_SUFFIX}")):
            name, fold = split_checkpoint_name(path)
            if fold is not None:
                trainings.setdefault(name, []).append(fold)
    return {name: sorted(folds) for name, folds in trainings.items()}


def _not_found_message(given: str, missing: Sequence[pathlib.Path]) -> str:
    """
    Args:
        given (str): The command line value.
        missing (Sequence[pathlib.Path]): Files it was resolved to that do not exist, all in one directory.

    Returns:
        str: What was looked for, a hint for the common mix-up of name and file, and what exists instead.
    """
    directory = missing[0].parent
    lines = [f"no checkpoint for '{given}': missing {', '.join(path.name for path in missing)} in {directory}"]

    # a training name was given, but a file of exactly that name exists: the ".pt" was left out
    as_file = directory / f"{pathlib.Path(given).name}{CHECKPOINT_SUFFIX}"
    if not given.endswith(CHECKPOINT_SUFFIX) and as_file.is_file():
        name, fold = split_checkpoint_name(as_file)
        by_name = f", or the training name '{name}' with --fold {fold}" if fold is not None else ""
        lines.append(f"'{as_file.name}' exists: give the file with its '{CHECKPOINT_SUFFIX}' ending{by_name}")

    trainings = available_trainings(directory)
    listed = [f"  {name}  (folds {' '.join(map(str, folds))})" for name, folds in trainings.items()]
    if listed:
        lines.append("available trainings:")
        lines.extend(listed[:_MAX_LISTED_TRAININGS])
        if len(listed) > _MAX_LISTED_TRAININGS:
            lines.append(f"  ... and {len(listed) - _MAX_LISTED_TRAININGS} more, see 'bbtt-models --ls'")
    return "\n".join(lines)


def resolve_checkpoints(source: str | pathlib.Path, folds: Sequence[int] | None) -> list[CheckpointSource]:
    """
    Turn a command line value into checkpoint files, the same way for every tool:

    - a value ending in ``.pt`` is one checkpoint file; *folds* does not select anything, the fold of the
      file is read from the checkpoint (see :func:`checkpoint_fold`)
    - anything else is a training name and stands for ``<name>_fold<k>.pt``, one file per fold of *folds*

    A relative value is looked up in ``MODELS_DIR``, an absolute one is used as is; this holds for files and
    names alike. Dots in a training name are read as "p", like the training wrote it (:func:`sanitize_name`).

    Args:
        source (str | pathlib.Path): Value of ``-c_src`` or ``--resume``.
        folds (Sequence[int] | None): Value of ``--fold``, None if it was not given (a name then means
            ``DEFAULT_FOLDS``).

    Returns:
        list[CheckpointSource]: One entry per checkpoint file, in the order of *folds*.

    Raises:
        CheckpointNotFoundError: If a resolved file does not exist; the message lists what exists instead.
    """
    given = pathlib.Path(source)
    # pathlib keeps an absolute right hand side, so "relative below MODELS_DIR, absolute as is" is one expression
    directory = models_dir() / given.parent

    if given.name.endswith(CHECKPOINT_SUFFIX):
        path = directory / given.name
        name, _ = split_checkpoint_name(path)
        sources = [CheckpointSource(path=path, name=name, requested_folds=None if folds is None else tuple(folds))]
    else:
        name = sanitize_name(given.name)
        sources = [
            CheckpointSource(path=directory / checkpoint_file_name(name, fold), name=name, requested_folds=(fold,))
            for fold in (DEFAULT_FOLDS if folds is None else folds)
        ]

    missing = [checkpoint.path for checkpoint in sources if not checkpoint.path.is_file()]
    if missing:
        raise CheckpointNotFoundError(_not_found_message(str(source), missing))
    return sources


def checkpoint_fold(checkpoint: dict[str, Any], source: CheckpointSource) -> int:
    """
    The fold a loaded checkpoint belongs to. The checkpoint itself decides; when the command line asked for
    another fold the checkpoint's fold is used anyway and the mismatch is reported loudly, it is no error.

    Args:
        checkpoint (dict[str, Any]): Loaded checkpoint.
        source (CheckpointSource): Where it was loaded from, see :func:`resolve_checkpoints`.

    Returns:
        int: Fold from the checkpoint, or parsed from the file name ``<name>_fold<k>.pt`` for older checkpoints
        without a "fold" entry.

    Raises:
        ValueError: If neither the checkpoint nor the file name yields a fold.
    """
    if "fold" in checkpoint:
        fold = int(checkpoint["fold"])
    else:
        _, fold_in_name = split_checkpoint_name(source.path)
        if fold_in_name is None:
            raise ValueError(f"cannot determine fold of checkpoint {source.path}: no 'fold' entry and no '_fold<k>' in the name")
        fold = fold_in_name

    if source.requested_folds is not None and source.requested_folds != (fold,):
        requested = ",".join(map(str, source.requested_folds))
        logger_inst.i_info(
            f"FOLD MISMATCH: checkpoint {source.path.name} was trained on fold {fold}, but fold {requested} was "
            f"requested. The checkpoint decides: continuing with fold {fold}."
        )
    return fold
