from __future__ import annotations

# standard imports
import argparse
import sys
from typing import Callable, Iterable, Literal

# package imports
import numpy as np
import torch

from bbTT.checkpoint.loading import rebuild_checkpoint_information
from bbTT.checkpoint.paths import resolve_checkpoints

# personal imports
from bbTT.data_handling import io
from bbTT.data_handling.preprocessing import k_fold
from bbTT.models.utils.append_layers import HEAD_CHOICE
from bbTT.monitoring.logger.logger import get_logger

logger_inst = get_logger(__name__)


def last_fn_picker(last_fn: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Pick the activation function that is appended on the network output.

    Args:
        last_fn (str): One of "sigmoid", "softmax" or "identity".

    Returns:
        Callable[[torch.Tensor], torch.Tensor]: The activation function.

    Raises:
        KeyError: If ``last_fn`` is not a known activation name.
    """
    def sigmoid(x):
        return torch.sigmoid(x)

    def softmax(x):
        return torch.softmax(x, dim=-1)

    def identity(x):
        return x

    choices = {"sigmoid": sigmoid, "softmax": softmax, "identity": identity}
    return choices[last_fn]


def evaluate_model_on_fold(
    events: dict[torch.Tensor],
    model_inst: torch.nn.Module,
    full_config: Literal["DataClass"],
    folds: Iterable[int],
    evaluate_on: str,
    head: HEAD_CHOICE = "probabilities",
    last_activation_fn: Literal["sigmoid", "softmax", "identity"] = "identity",
    batch_size=1,
) -> torch.tensor:
    """
    Function to evaluate *folds* with given *model_inst*.
    The configuration if handled by *full_config* and describes the network when it was trained.
    By default only the test set it evaluated, but *evaluate_on* can be extended to also evaluate training and validation set again.

    Args:
        model_inst (torch.nn.Module): Loaded model instance, that is used to evaluate the data.
        full_config (Literal[&quot;DataClass&quot;]): Dataclass containing all other configs, is also located in the checkpoint and describes the network when it was trained.
        folds (Iterable[int]): Iterable of folds to evaluate on. Careful: Network should match the fold it was trained on, no check is performed.
        evaluate_on (Iterable[str]): Iterable containing: "test", "training" or "validation", defines which indices are used of the input data used for training.
        head (HEAD_CHOICE, optional): Head of the model that is evaluated, see BaseModel.HEADS. Defaults to "probabilities".
        last_activation_fn (Literal["sigmoid", "softmax", "identity"], optional): Extra activation on top of the
            selected head, only allowed on the "logits" head. Defaults to "identity".
        batch_size (int, optional): Events per model call. Defaults to 1.

    Raises:
        ValueError: When wrong value in evaluate_on is used, the model has no such head, or an extra activation
            is requested on an already activated head.

    Returns:
        torch.Tensor: Tensor with output scores of the network.
    """
    with torch.no_grad():
        model_inst.eval()

        # --- load data and split by indices ---
        columns_to_split = (
            "event_id",
            "normalization_weights",
            "product_of_weights",
            "evaluation_mask",
        )

        num_targets = len(full_config.dataset_config.target_map.values())
        last_fn = last_fn_picker(last_activation_fn)
        if head not in model_inst.HEADS:
            raise ValueError(f"Model {type(model_inst).__name__} has no head {head!r}, available: {model_inst.HEADS}")
        # an activation on top of an already activated head would silently produce wrong scores
        if head != "logits" and last_activation_fn != "identity":
            raise ValueError(
                f"Head {head!r} is already activated, but last_activation_fn='{last_activation_fn}' was requested. "
                "Use 'identity' or the 'logits' head to avoid a double activation."
            )

        dnn_scores = {}
        for fold in folds:
            fold_split_coordinator = k_fold.FoldAndSplitCoordinator(
                events=events,
                c_fold=fold,
                k_fold=full_config.training_config.k_fold,
                seed=full_config.training_config.seed,
                training_percentage=full_config.training_config.train_ratio,
                randomize=full_config.training_config.randomize
            )
            # --- run model on specific splits ---
            dnn_scores[fold] = {}
            logger_inst.info(f"Evaluate {evaluate_on} data of fold {fold}")

            for uid in events.keys():
                idx = fold_split_coordinator.indices[uid][evaluate_on]

                # when no events left after split move on
                total_n = len(idx)
                if total_n == 0:
                    continue

                # the binned head carries a leading bin axis, so the output shape is fixed after the first batch
                uid_scores = None

                for start_idx in range(0, total_n, batch_size):
                    end_idx = min(start_idx + batch_size, total_n)
                    batch_idx = idx[start_idx:end_idx]

                    continuous_inputs = events[uid]["continuous"][batch_idx]
                    categorical_inputs = events[uid]["categorical"][batch_idx]

                    logits = model_inst(categorical_inputs=categorical_inputs, continuous_inputs=continuous_inputs)
                    scores = last_fn(model_inst.head(head, logits))

                    if uid_scores is None:
                        # event axis is always the second last one: [event, node] or [bin, event, node]
                        out_shape = (*scores.shape[:-2], total_n, num_targets)
                        uid_scores = torch.empty(out_shape, dtype=torch.float32)
                    uid_scores[..., start_idx:end_idx, :] = scores.detach().cpu()

                dnn_scores[fold][uid] = {
                    "scores": uid_scores,
                    "fold_index": idx,
                }

                # add splitted content on top
                for column in columns_to_split:
                    dnn_scores[fold][uid][column] = events[uid][column][idx]

            del uid_scores
        return dnn_scores


def run(args: argparse.Namespace) -> int:
    """
    Run ``bbtt-evaluate`` with already parsed arguments: run a checkpoint over its test/training/validation
    data and save the scores. The tool parses before it imports this module, so the help and argument
    errors do not wait for torch.

    Args:
        args (argparse.Namespace): Arguments of ``bbTT.tools.evaluate.build_parser``.

    Returns:
        int: Exit code, 0 on success.
    """
    # one checkpoint file per fold of a training name, or the one given file
    sources = resolve_checkpoints(args.path, args.fold)

    # created before anything is loaded: a bad destination must not cost the whole evaluation
    save_dir = args.save_dst
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    logger_inst.info(f"DEVICE: {DEVICE}")

    # the data is loaded once, with the config of the first checkpoint; the folds of one training share it
    events = None
    loaded_data_hash = None
    for source in sources:
        # every fold is evaluated by its own checkpoint, the fold is the one the checkpoint was trained on
        model_inst, full_config, fold = rebuild_checkpoint_information(source)
        # is part of the name so everybody nows which data was used to train the network
        used_data_hash = full_config.dataset_config.content_hash()
        torch.manual_seed(full_config.training_config.seed)
        np.random.seed(full_config.training_config.seed)

        if events is None:
            events = io.get_data(full_config.dataset_config, rebuild_cache=False, save_cache=False)
            loaded_data_hash = used_data_hash
        elif used_data_hash != loaded_data_hash:
            raise ValueError(
                f"checkpoint {source.path.name} was trained on data {used_data_hash}, the checkpoints before on "
                f"{loaded_data_hash}; evaluate checkpoints of different data in separate calls"
            )

        # same name for a training name and for its file: <name>_fold<k>
        model_name = f"{source.name}_fold{fold}"
        # evaluate data on each part separate and then flush scores
        for evaluate_on in args.evaluate_on:
            # the name says: on which data, which model, evaluated on which split; -s_dst only chooses the directory
            path = save_dir / f"{used_data_hash}_{model_name}_{evaluate_on}.pt"

            evaluated_data = evaluate_model_on_fold(
                model_inst=model_inst,
                full_config=full_config,
                folds=[fold],
                head=args.head,
                evaluate_on=evaluate_on,
                last_activation_fn=args.add_activation,
                events=events,
                batch_size=args.batch_size,
            )

            torch.save(evaluated_data, path)
            logger_inst.info(f"Saved {evaluate_on} scores of fold {fold} to {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``python -m bbTT.evaluation.evaluate``: parse the arguments and call :func:`run`.

    Args:
        argv (list[str] | None): Arguments without the program name, ``None`` reads ``sys.argv``;
            an empty list prints the help and does nothing (convention of the bbtt-* tools).

    Returns:
        int: Exit code, 0 on success.
    """
    from bbTT.tools.evaluate import main as tool_main  # the tool parses, checks and reports argument errors

    return tool_main(argv)


if __name__ == "__main__":
    sys.exit(main())
