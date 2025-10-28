import math
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any, Literal

import delu
import numpy as np
import rtdl_num_embeddings
import scipy
import torch
import torch.nn as nn
import torch.utils.tensorboard
from loguru import logger
from torch import Tensor
from tqdm import tqdm
from typing_extensions import NotRequired, TypedDict

if __name__ == "__main__":
    _cwd = Path.cwd()
    assert _cwd.joinpath(
        "pixi.toml"
    ).exists(), "The script must be run from the `paper/` directory"
    sys.path.append(str(_cwd))
    del _cwd

import lib
import lib.data
import lib.deep
import lib.env
from lib import KWArgs, PartKey
from lib.feature_selection import FeatureSelectionPipeline


def _get_first_ensemble_layer(
    backbone: lib.deep.MLP,
) -> lib.deep.LinearEfficientEnsemble:
    if isinstance(backbone, lib.deep.MLP):
        return backbone.blocks[0][0]  # type: ignore[code]
    else:
        raise RuntimeError(f"Unsupported backbone: {backbone}")


@torch.inference_mode()
def _init_first_adapter(
    weight: Tensor,
    distribution: Literal["normal", "random-signs"],
    init_sections: list[int],
) -> None:
    """Initialize the first adapter.

    NOTE
    The `init_sections` argument is a historical artifact that accidentally leaked
    from irrelevant experiments to the final models. Perhaps, the code related
    to `init_sections` can be simply removed, but this was not tested.
    """
    assert weight.ndim == 2
    assert weight.shape[1] == sum(init_sections)

    if distribution == "normal":
        init_fn_ = nn.init.normal_
    elif distribution == "random-signs":
        init_fn_ = lib.deep.init_random_signs_
    else:
        raise ValueError(f"Unknown distribution: {distribution}")

    section_bounds = [0, *torch.tensor(init_sections).cumsum(0).tolist()]
    for i in range(len(init_sections)):
        # NOTE
        # As noted above, this section-based initialization is an arbitrary historical
        # artifact. Consider the first adapter of one ensemble member.
        # This adapter vector is implicitly split into "sections",
        # where one section corresponds to one feature. The code below ensures that
        # the adapter weights in one section are initialized with the same random value
        # from the given distribution.
        w = torch.empty((len(weight), 1), dtype=weight.dtype, device=weight.device)
        init_fn_(w)
        weight[:, section_bounds[i] : section_bounds[i + 1]] = w


DEFAULT_SHARE_TRAINING_BATCHES = True


class Model(nn.Module):
    """MLP & TabM."""

    def __init__(
        self,
        *,
        n_num_features: int,
        cat_cardinalities: list[int],
        n_classes: None | int,
        backbone: dict,
        bins: None | list[Tensor],  # For piecewise-linear encoding/embeddings.
        num_embeddings: None | dict = None,
        arch_type: Literal[
            # Plain feed-forward network without any kind of ensembling.
            "plain",
            #
            # TabM
            "tabm",
            #
            # TabM-mini
            "tabm-mini",
            #
            # TabM-packed
            "tabm-packed",
            #
            # TabM. The first adapter is initialized from the normal distribution.
            # This variant was not used in the paper, but it may be useful in practice.
            "tabm-normal",
            #
            # TabM-mini. The adapter is initialized from the normal distribution.
            # This variant was not used in the paper.
            "tabm-mini-normal",
        ],
        k: None | int = None,
        share_training_batches: bool = DEFAULT_SHARE_TRAINING_BATCHES,
    ) -> None:
        # >>> Validate arguments.
        assert n_num_features >= 0
        assert n_num_features or cat_cardinalities
        if arch_type == "plain":
            assert k is None
            assert (
                share_training_batches
            ), 'If `arch_type` is set to "plain", then `simple` must remain True'
        else:
            assert k is not None
            assert k > 0

        super().__init__()

        # Store these for feature selection
        self.n_num_features = n_num_features
        self.cat_cardinalities = cat_cardinalities

        # >>> Continuous (numerical) features
        first_adapter_sections = []  # See the comment in `_init_first_adapter`.

        if n_num_features == 0:
            assert bins is None
            self.num_module = None
            d_num = 0

        elif num_embeddings is None:
            assert bins is None
            self.num_module = None
            d_num = n_num_features
            first_adapter_sections.extend(1 for _ in range(n_num_features))

        else:
            if bins is None:
                self.num_module = lib.deep.make_module(
                    **num_embeddings, n_features=n_num_features
                )
            else:
                assert num_embeddings["type"].startswith("PiecewiseLinearEmbeddings")
                self.num_module = lib.deep.make_module(**num_embeddings, bins=bins)
            d_num = n_num_features * num_embeddings["d_embedding"]
            first_adapter_sections.extend(
                num_embeddings["d_embedding"] for _ in range(n_num_features)
            )

        # >>> Categorical features
        self.cat_module = (
            lib.deep.OneHotEncoding0d(cat_cardinalities) if cat_cardinalities else None
        )
        first_adapter_sections.extend(cat_cardinalities)
        d_cat = sum(cat_cardinalities)

        # >>> Backbone
        d_flat = d_num + d_cat
        self.minimal_ensemble_adapter = None
        self.backbone = lib.deep.make_module(d_in=d_flat, **backbone)

        if arch_type != "plain":
            assert k is not None
            first_adapter_init = (
                None
                if arch_type == "tabm-packed"
                else (
                    "normal"
                    if arch_type in ("tabm-mini-normal", "tabm-normal")
                    # For other arch_types, the initialization depends
                    # on the presense of num_embeddings.
                    else "random-signs" if num_embeddings is None else "normal"
                )
            )

            if arch_type in ("tabm", "tabm-normal"):
                # Like BatchEnsemble, but all multiplicative adapters,
                # except for the very first one, are initialized with ones.
                assert first_adapter_init is not None
                lib.deep.make_efficient_ensemble(
                    self.backbone,
                    lib.deep.LinearEfficientEnsemble,
                    k=k,
                    ensemble_scaling_in=True,
                    ensemble_scaling_out=True,
                    ensemble_bias=True,
                    scaling_init="ones",
                )
                _init_first_adapter(
                    _get_first_ensemble_layer(self.backbone).r,  # type: ignore[code]
                    first_adapter_init,
                    first_adapter_sections,
                )

            elif arch_type in ("tabm-mini", "tabm-mini-normal"):
                # MiniEnsemble
                assert first_adapter_init is not None
                self.minimal_ensemble_adapter = lib.deep.ScaleEnsemble(
                    k,
                    d_flat,
                    init="random-signs" if num_embeddings is None else "normal",
                )
                _init_first_adapter(
                    self.minimal_ensemble_adapter.weight,  # type: ignore[code]
                    first_adapter_init,
                    first_adapter_sections,
                )

            elif arch_type == "tabm-packed":
                # Packed ensemble.
                # In terms of the Packed Ensembles paper by Laurent et al.,
                # TabM-packed is PackedEnsemble(alpha=k, M=k, gamma=1).
                assert first_adapter_init is None
                lib.deep.make_efficient_ensemble(self.backbone, lib.deep.NLinear, n=k)

            else:
                raise ValueError(f"Unknown arch_type: {arch_type}")

        # >>> Output
        d_block = backbone["d_block"]
        d_out = 1 if n_classes is None else n_classes
        self.output = (
            nn.Linear(d_block, d_out)
            if arch_type == "plain"
            else lib.deep.NLinear(k, d_block, d_out)  # type: ignore[code]
        )

        # >>>
        self.arch_type = arch_type
        self.k = k
        self.share_training_batches = share_training_batches

    def forward(
        self, x_num: None | Tensor = None, x_cat: None | Tensor = None
    ) -> Tensor:
        x = []
        if x_num is not None:
            x.append(x_num if self.num_module is None else self.num_module(x_num))
        if x_cat is None:
            assert self.cat_module is None
        else:
            assert self.cat_module is not None
            x.append(self.cat_module(x_cat).float())
        x = torch.column_stack([x_.flatten(1, -1) for x_ in x])

        if self.k is not None:
            if self.share_training_batches or not self.training:
                # (B, D) -> (B, K, D)
                x = x[:, None].expand(-1, self.k, -1)
            else:
                # (B * K, D) -> (B, K, D)
                x = x.reshape(len(x) // self.k, self.k, *x.shape[1:])
            if self.minimal_ensemble_adapter is not None:
                x = self.minimal_ensemble_adapter(x)
        else:
            assert self.minimal_ensemble_adapter is None

        x = self.backbone(x)
        x = self.output(x)
        if self.k is None:
            # Adjust the output shape for plain networks to make them compatible
            # with the rest of the script (loss, metrics, predictions, ...).
            # (B, D_OUT) -> (B, 1, D_OUT)
            x = x[:, None]
        return x


class Config(TypedDict):
    seed: int
    data: KWArgs
    bins: NotRequired[KWArgs]
    model: KWArgs
    head_selection: NotRequired[bool]
    optimizer: KWArgs
    n_lr_warmup_epochs: NotRequired[int]
    batch_size: int
    eval_batch_size: NotRequired[int]
    patience: int
    n_epochs: int
    gradient_clipping_norm: NotRequired[float]
    parameter_statistics: NotRequired[bool]
    # NOTE
    # Please, read these notes before using AMP and/or `torch.compile`.
    #
    # The usage of the following efficiency-related settings depends on the model.
    # To learn if a given model can run with AMP and torch.compile on a given task,
    # try activating these settings and check if the task metrics are satisfactory.
    # The following notes can be helpful.
    #
    # - For simple architectures, such as MLP or TabM, these settings often
    #   make models significantly faster without any negative side-effects.
    #   For a real world task, it is worth to doublecheck that by comparing runs
    #   with and without AMP and/or torch.compile.
    #
    # - For more complex architectures, these settings should be used
    #   with extra caution. For example, some baselines used in this project showed
    #   worse performance when trained with AMP. For some models, AMP with BF16 hurts
    #   the performance, but AMP with FP16 works fine. Sometimes, it is the opposite.
    #   Sometimes, it depends on a dataset. Because of that, all baselines were run
    #   without AMP and torch.compile to ensure that results are representative.
    #
    # - AMP usually provides significantly larger speedups than `torch.compile`.
    #   So, if there are any issues with `torch.compile`, using only AMP will still
    #   lead to substantially faster models.
    #
    # - If a training run is already fast (e.g. on small datasets),
    #   `torch.compile` can make it *slower*, because the compilation itself
    #   takes some time (in particular, at the beginning of the first epoch,
    #   and at the beginning of the first evaluation).
    #
    # - Generally, compared to AMP, `torch.compile` is a younger technology, and a
    #   model must meet certain requirements to be compatible with `torch.compile`.
    #   In case of any issues, try updating PyTorch.
    amp: NotRequired[bool]  # torch.autocast
    compile: NotRequired[bool]  # torch.compile


def main(
    config: Config | str | Path,
    output: None | str | Path = None,
    *,
    force: bool = False,
    use_feature_selection: bool = True,
    sampler_type: str = "diversity",
    sample_ratio: float = None,
    importance_threshold: float = 0.0,
    top_k_percent: float = None,
    explainer_type: str = "permutation",
    generate_collaborators: bool = False,
    metric_fn: str = "default",
    use_cis: bool = False,
    graph_density: float = None,
    max_collaborator_subset: int = 10,
    sampling_iterations: int = None,
) -> None | lib.JSONDict:
    # >>> Start
    config, output = lib.check(config, output, config_type=Config)
    if not lib.start(output, force=force):
        return None

    lib.print_config(config)  # type: ignore[code]
    delu.random.seed(config["seed"])
    device = lib.get_device()
    report = lib.create_report(main, config)

    # >>> Data
    dataset = lib.data.build_dataset(**config["data"])
    if dataset.task.is_regression:
        dataset.data["y"], regression_label_stats = lib.data.standardize_labels(
            dataset.data["y"]
        )
    else:
        regression_label_stats = None

    # Convert binary features to categorical features.
    n_original_cat_features = dataset.n_cat_features
    n_original_bin_features = 0

    if dataset.n_bin_features > 0:
        x_bin = dataset.data.pop("x_bin")
        # Remove binary features with just one unique value in the training set.
        # This must be done, otherwise, the script will fail on one specific dataset
        # from the "why" benchmark.
        n_bin_features = x_bin["train"].shape[1]
        good_bin_idx = [
            i for i in range(n_bin_features) if len(np.unique(x_bin["train"][:, i])) > 1
        ]
        if len(good_bin_idx) < n_bin_features:
            x_bin = {k: v[:, good_bin_idx] for k, v in x_bin.items()}

        n_original_bin_features = len(good_bin_idx)

        if dataset.n_cat_features == 0:
            dataset.data["x_cat"] = {
                part: np.zeros((dataset.size(part), 0), dtype=np.int64)
                for part in x_bin
            }
        for part in x_bin:
            dataset.data["x_cat"][part] = np.column_stack(
                [dataset.data["x_cat"][part], x_bin[part].astype(np.int64)]
            )
        del x_bin

    # Store original data before converting to torch
    X_train_np = (
        dataset.data["x_num"]["train"].copy() if "x_num" in dataset.data else None
    )
    y_train_np = dataset.data["y"]["train"].copy()

    dataset = dataset.to_torch(device)
    Y_train = dataset.data["y"]["train"].to(
        torch.long if dataset.task.is_classification else torch.float
    )
    Y_val = dataset.data["y"]["val"].to(
        torch.long if dataset.task.is_classification else torch.float
    )

    # Prepare validation data for feature selection
    X_val_np = None
    if "x_num" in dataset.data and dataset.data["x_num"]["val"].numel() > 0:
        X_val_np = dataset.data["x_num"]["val"].cpu().numpy()

    # >>> Feature Selection (if enabled)
    if use_feature_selection and X_train_np is not None:
        logger.info("Starting feature selection pipeline...")

        # First train a model on all features for importance evaluation
        logger.info(
            "Training initial model on all features for importance evaluation..."
        )

        # Create initial model
        if "bins" in config:
            compute_bins_kwargs = (
                {
                    "y": Y_train.to(
                        torch.long if dataset.task.is_classification else torch.float
                    ),
                    "regression": dataset.task.is_regression,
                    "verbose": False,
                }
                if "tree_kwargs" in config["bins"]
                else {}
            )
            bin_edges = rtdl_num_embeddings.compute_bins(
                dataset.data["x_num"]["train"], **config["bins"], **compute_bins_kwargs
            )
        else:
            bin_edges = None

        initial_model = Model(
            n_num_features=dataset.n_num_features,
            cat_cardinalities=dataset.compute_cat_cardinalities(),
            n_classes=dataset.task.try_compute_n_classes(),
            **config["model"],
            bins=bin_edges,
        )
        initial_model.to(device)

        # Quick training for feature importance (fewer epochs)
        quick_epochs = (
            10 if config.get("n_epochs", -1) == -1 else min(10, config["n_epochs"])
        )
        optimizer = lib.deep.make_optimizer(
            **config["optimizer"], params=lib.deep.make_parameter_groups(initial_model)
        )

        batch_size = config["batch_size"]
        batch_generator = torch.Generator(device).manual_seed(config["seed"])
        share_training_batches = config["model"].get(
            "share_training_batches", DEFAULT_SHARE_TRAINING_BATCHES
        )

        logger.info(f"Quick training for {quick_epochs} epochs...")
        initial_model.train()

        _loss_fn = (
            nn.functional.mse_loss
            if dataset.task.is_regression
            else nn.functional.cross_entropy
        )

        def loss_fn(y_pred: Tensor, y_true: Tensor) -> Tensor:
            # For regression with single output, squeeze the last dimension
            if (
                dataset.task.is_regression
                and y_pred.dim() == 3
                and y_pred.shape[2] == 1
            ):
                y_pred = y_pred.squeeze(-1)  # Shape: [batch_size, k]

            return _loss_fn(
                y_pred.flatten(0, 1),
                (
                    y_true.repeat_interleave(y_pred.shape[1])
                    if share_training_batches
                    else y_true
                ),
            )

        for epoch in tqdm(range(quick_epochs), desc="Initial training"):
            batches = (
                torch.randperm(
                    dataset.size("train"),
                    generator=batch_generator,
                    device=device,
                ).split(batch_size)
                if share_training_batches
                else [
                    x.transpose(0, 1).flatten()
                    for x in torch.rand(
                        (config["model"]["k"], dataset.size("train")),
                        generator=batch_generator,
                        device=device,
                    )
                    .argsort(dim=1)
                    .split(batch_size, dim=1)
                ]
            )
            for batch_idx in batches:
                optimizer.zero_grad()

                y_pred = initial_model(
                    (
                        dataset.data["x_num"]["train"][batch_idx]
                        if "x_num" in dataset.data
                        else None
                    ),
                    (
                        dataset.data["x_cat"]["train"][batch_idx]
                        if "x_cat" in dataset.data
                        else None
                    ),
                )

                loss = loss_fn(y_pred, Y_train[batch_idx])
                loss.backward()
                optimizer.step()

        # Handle collaborator map for sampler explainer
        collaborator_map = None
        graph_construction_method = None
        if explainer_type == "sampler":
            if generate_collaborators:
                logger.info(
                    "Will generate collaborator map using graph construction..."
                )
                # Use the new graph construction method
                graph_construction_method = "rank_deletion"
                # collaborator_map will be generated during pipeline initialization
            elif False:  # Placeholder for old method
                # Merge features for collaborator generation
                # Prepare feature arrays for merging
                X_cat_np = None
                if (
                    "x_cat" in dataset.data
                    and dataset.data["x_cat"]["train"].numel() > 0
                ):
                    X_cat_np = dataset.data["x_cat"]["train"].cpu().numpy()

                # Merge features - note that x_cat now contains both original cat and converted bin features
                X_merged, feature_names_auto, feature_ranges_auto = (
                    FeatureSelectionPipeline.merge_features(
                        X_num=X_train_np,
                        X_cat=X_cat_np,
                        X_bin=None,  # Binary features are already in x_cat
                    )
                )

                # Update feature names to distinguish original cat from converted bin
                if X_cat_np is not None and n_original_bin_features > 0:
                    # Update the feature names for categorical features
                    updated_names = []
                    for i, name in enumerate(feature_names_auto):
                        if name.startswith("cat_"):
                            cat_idx = int(name.split("_")[1])
                            if cat_idx < n_original_cat_features:
                                updated_names.append(f"cat_{cat_idx}")
                            else:
                                # This was originally a binary feature
                                bin_idx = cat_idx - n_original_cat_features
                                updated_names.append(f"bin_{bin_idx}")
                        else:
                            updated_names.append(name)
                    feature_names = updated_names
                    feature_ranges = feature_ranges_auto
                else:
                    feature_names = feature_names_auto
                    feature_ranges = feature_ranges_auto

                # Import and use generate_feature_collaborators (old method)
                from tools.feature_analysis import generate_feature_collaborators

                collaborator_map = generate_feature_collaborators(
                    X_merged,
                    method="minimal_graph",
                    graph_version="v3",
                    use_absolute_value=True,
                    verbose=True,
                )
                logger.info(f"Collaborator map generated: {collaborator_map}")
            elif not generate_collaborators:
                raise ValueError(
                    "Sampler explainer requires either --generate-collaborators or a pre-defined collaborator map"
                )

        # Prepare metric function
        if metric_fn == "default":
            metric_func = None  # Will use default based on task
        elif metric_fn == "model_output":
            # Use model output directly
            metric_func = "model_output"
        elif metric_fn == "r2":
            from sklearn.metrics import r2_score

            def r2_metric(y_true, y_pred):
                # Global R² metric - returns single scalar
                if y_true.ndim == 1:
                    y_true = y_true.reshape(-1, 1)
                if y_pred.ndim == 1:
                    y_pred = y_pred.reshape(-1, 1)
                return r2_score(y_true, y_pred)

            metric_func = r2_metric
        elif metric_fn == "accuracy":
            from sklearn.metrics import accuracy_score

            def accuracy_metric(y_true, y_pred):
                # Global accuracy metric - returns single scalar
                if y_true.ndim == 1:
                    y_true = y_true.reshape(-1, 1)
                if y_pred.ndim == 1:
                    y_pred = y_pred.reshape(-1, 1)
                # Convert predictions to class labels if needed
                if y_pred.shape[1] > 1:  # Multi-class probabilities
                    y_pred = np.argmax(y_pred, axis=1).reshape(-1, 1)
                return accuracy_score(y_true, y_pred)

            metric_func = accuracy_metric
        elif metric_fn == "f1":
            from sklearn.metrics import f1_score

            def f1_metric(y_true, y_pred):
                # Global F1 metric - returns single scalar
                if y_true.ndim == 1:
                    y_true = y_true.reshape(-1)
                else:
                    y_true = y_true.ravel()
                if y_pred.ndim == 1:
                    y_pred = y_pred.reshape(-1, 1)
                # Convert predictions to class labels if needed
                if y_pred.shape[1] > 1:  # Multi-class probabilities
                    y_pred = np.argmax(y_pred, axis=1)
                    # Use macro average for multi-class
                    return f1_score(y_true, y_pred, average="macro")
                else:
                    y_pred = (y_pred > 0.5).astype(int).ravel()
                    return f1_score(y_true, y_pred)

            metric_func = f1_metric

        # Create feature selection pipeline
        fs_pipeline = FeatureSelectionPipeline(
            sampler_type=sampler_type,
            sample_ratio=sample_ratio,
            importance_threshold=importance_threshold,
            top_k_percent=top_k_percent,
            metric_fn=metric_func,
            seed=config["seed"],
            explainer_type=explainer_type,
            collaborator_map=collaborator_map,
            use_cis=use_cis,
            graph_construction_method=graph_construction_method,
            graph_density_ratio=graph_density,
            output_dir=str(output) if output else None,
            max_collaborator_subset=max_collaborator_subset,
            sampling_iterations=sampling_iterations,
        )

        # Perform feature selection
        # Merge all feature types for the explainers
        X_cat_train = None
        if "x_cat" in dataset.data and dataset.data["x_cat"]["train"].numel() > 0:
            X_cat_train = dataset.data["x_cat"]["train"]

        X_train_merged, feature_names_auto, feature_ranges_auto = (
            FeatureSelectionPipeline.merge_features(
                X_num=(
                    dataset.data["x_num"]["train"] if "x_num" in dataset.data else None
                ),
                X_cat=X_cat_train,
                X_bin=None,  # Binary features are already in x_cat
            )
        )

        # Update feature names to distinguish original cat from converted bin
        if X_cat_train is not None and n_original_bin_features > 0:
            # Update the feature names for categorical features
            updated_names = []
            for i, name in enumerate(feature_names_auto):
                if name.startswith("cat_"):
                    cat_idx = int(name.split("_")[1])
                    if cat_idx < n_original_cat_features:
                        updated_names.append(f"cat_{cat_idx}")
                    else:
                        # This was originally a binary feature
                        bin_idx = cat_idx - n_original_cat_features
                        updated_names.append(f"bin_{bin_idx}")
                else:
                    updated_names.append(name)
            feature_names = updated_names

            # Also update feature ranges to include 'bin' range
            if "cat" in feature_ranges_auto:
                cat_start, cat_end = feature_ranges_auto["cat"]
                if n_original_cat_features > 0:
                    feature_ranges = {
                        "num": feature_ranges_auto.get("num"),
                        "cat": (cat_start, cat_start + n_original_cat_features),
                        "bin": (cat_start + n_original_cat_features, cat_end),
                    }
                else:
                    # All cat features are actually bin
                    feature_ranges = {
                        "num": feature_ranges_auto.get("num"),
                        "bin": feature_ranges_auto["cat"],
                    }
                # Remove None entries
                feature_ranges = {
                    k: v for k, v in feature_ranges.items() if v is not None
                }
            else:
                feature_ranges = feature_ranges_auto
        else:
            feature_names = feature_names_auto
            feature_ranges = feature_ranges_auto
        y_train_torch = Y_train
        # Prepare validation data for feature importance calculation
        # This prevents overfitting in feature selection
        logger.info("Using validation data for feature importance calculation")

        # Prepare validation categorical features
        X_cat_val = None
        if "x_cat" in dataset.data and dataset.data["x_cat"]["val"].numel() > 0:
            X_cat_val = dataset.data["x_cat"]["val"].cpu().numpy()

        # Merge validation features
        X_val_merged, _, _ = FeatureSelectionPipeline.merge_features(
            X_num=X_val_np,
            X_cat=X_cat_val,
            X_bin=None,  # Binary features are already in X_cat
        )

        # Convert y_val to CPU for feature selection pipeline
        y_val_torch = Y_val.cpu()

        # Use validation data for feature importance, but pass training data info for reference
        # Get task type from dataset
        if dataset.task.is_classification:
            if dataset.task.try_compute_n_classes() == 2:
                task_type = "binclass"
            else:
                task_type = "multiclass"
        else:
            task_type = "regression"

        feature_mask, selection_info = fs_pipeline.fit_transform(
            X_val_merged,
            y_val_torch,
            initial_model,
            feature_names=feature_names,
            feature_ranges=feature_ranges,
            task_type=task_type,
        )

        # Log feature selection results
        logger.info(f"Feature selection complete:")
        logger.info(f"  Original features: {selection_info['n_features_original']}")
        logger.info(f"  Selected features: {selection_info['n_features_selected']}")
        logger.info(f"  Excluded features: {selection_info['n_features_excluded']}")

        # Apply feature mask to the dataset
        if selection_info["n_features_excluded"] > 0:
            logger.info(
                f"Applying feature mask to reduce features from {selection_info['n_features_original']} to {selection_info['n_features_selected']}"
            )

            # Split the combined mask into separate masks for each feature type
            separate_masks = fs_pipeline.create_separate_feature_masks(
                feature_mask, feature_ranges
            )

            # Apply masks to each feature type
            for part in ["train", "val", "test"]:
                # Handle numerical features
                if "num" in separate_masks and "x_num" in dataset.data:
                    num_mask = separate_masks["num"]
                    if np.any(num_mask):
                        dataset.data["x_num"][part] = dataset.data["x_num"][part][
                            :, num_mask
                        ]
                    else:
                        # No numerical features selected
                        dataset.data["x_num"][part] = torch.zeros(
                            (dataset.size(part), 0),
                            dtype=dataset.data["x_num"][part].dtype,
                            device=dataset.data["x_num"][part].device,
                        )

                # Handle categorical features
                # Note: x_cat contains both original categorical and converted binary features
                if "x_cat" in dataset.data:
                    cat_mask_parts = []

                    # Original categorical features
                    if "cat" in separate_masks:
                        cat_mask_parts.extend(separate_masks["cat"])

                    # Binary features (converted to categorical)
                    if "bin" in separate_masks:
                        cat_mask_parts.extend(separate_masks["bin"])

                    if cat_mask_parts and np.any(cat_mask_parts):
                        combined_cat_mask = np.array(cat_mask_parts)
                        dataset.data["x_cat"][part] = dataset.data["x_cat"][part][
                            :, combined_cat_mask
                        ]
                    else:
                        # No categorical features selected
                        dataset.data["x_cat"][part] = torch.zeros(
                            (dataset.size(part), 0),
                            dtype=torch.long,
                            device=dataset.data["x_cat"][part].device,
                        )

            # Count selected features
            num_selected = int(np.sum(separate_masks.get("num", [])))
            cat_selected = int(np.sum(separate_masks.get("cat", [])))
            bin_selected = int(np.sum(separate_masks.get("bin", [])))

            # Remove empty feature types - but ensure at least one type remains
            if num_selected == 0 and "x_num" in dataset.data:
                # Check if we have any categorical features selected
                if cat_selected > 0 or bin_selected > 0:
                    del dataset.data["x_num"]
                else:
                    # Keep at least one numerical feature if no categorical features selected
                    logger.warning(
                        "No features selected - keeping first numerical feature"
                    )
                    dataset.data["x_num"]["train"] = dataset.data["x_num"]["train"][
                        :, :1
                    ]
                    dataset.data["x_num"]["val"] = dataset.data["x_num"]["val"][:, :1]
                    dataset.data["x_num"]["test"] = dataset.data["x_num"]["test"][:, :1]
                    num_selected = 1

            # For categorical, we need to check both original cat and bin features
            if cat_selected == 0 and bin_selected == 0 and "x_cat" in dataset.data:
                # Check if we have numerical features
                if num_selected > 0:
                    del dataset.data["x_cat"]
                else:
                    # Keep at least one categorical feature if no numerical features
                    logger.warning(
                        "No features selected - keeping first categorical feature"
                    )
                    dataset.data["x_cat"]["train"] = dataset.data["x_cat"]["train"][
                        :, :1
                    ]
                    dataset.data["x_cat"]["val"] = dataset.data["x_cat"]["val"][:, :1]
                    dataset.data["x_cat"]["test"] = dataset.data["x_cat"]["test"][:, :1]
                    cat_selected = 1

            logger.info(
                f"Dataset now has {num_selected} numerical, {cat_selected + bin_selected} categorical features (including {bin_selected} converted binary)"
            )
        else:
            logger.info("Using all features (no reduction needed)")
            feature_mask = None

        # Add selection info to report
        report["feature_selection_info"] = selection_info

        del initial_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # >>> Model
    if "bins" in config:
        # Compute the bins for PiecewiseLinearEncoding and PiecewiseLinearEmbeddings.
        compute_bins_kwargs = (
            {
                "y": Y_train.to(
                    torch.long if dataset.task.is_classification else torch.float
                ),
                "regression": dataset.task.is_regression,
                "verbose": True,
            }
            if "tree_kwargs" in config["bins"]
            else {}
        )
        bin_edges = rtdl_num_embeddings.compute_bins(
            dataset.data["x_num"]["train"], **config["bins"], **compute_bins_kwargs
        )
        logger.info(f"Bin counts: {[len(x) - 1 for x in bin_edges]}")
    else:
        bin_edges = None
    model = Model(
        n_num_features=dataset.n_num_features,
        cat_cardinalities=dataset.compute_cat_cardinalities(),
        n_classes=dataset.task.try_compute_n_classes(),
        **config["model"],
        bins=bin_edges,
    )
    report["n_parameters"] = lib.deep.get_n_parameters(model)
    logger.info(f'n_parameters = {report["n_parameters"]}')
    report["prediction_type"] = "labels" if dataset.task.is_regression else "probs"
    model.to(device)
    if lib.is_dataparallel_available():
        model = nn.DataParallel(model)

    # >>> Training
    step = 0
    batch_size = config["batch_size"]
    report["epoch_size"] = epoch_size = math.ceil(dataset.size("train") / batch_size)
    eval_batch_size = config.get(
        "eval_batch_size",
        # With torch.compile,
        # the largest possible evaluation batch size is noticeably smaller.
        2048 if config.get("compile", False) else 32768,
    )
    chunk_size = None  # Currently, not used.
    share_training_batches = config["model"].get(
        "share_training_batches", DEFAULT_SHARE_TRAINING_BATCHES
    )

    optimizer = lib.deep.make_optimizer(
        **config["optimizer"], params=lib.deep.make_parameter_groups(model)
    )
    gradient_clipping_norm = config.get("gradient_clipping_norm")
    _loss_fn = (
        nn.functional.mse_loss
        if dataset.task.is_regression
        else nn.functional.cross_entropy
    )

    def loss_fn(y_pred: Tensor, y_true: Tensor) -> Tensor:
        return _loss_fn(
            y_pred.flatten(0, 1),
            (
                y_true.repeat_interleave(y_pred.shape[1])
                if share_training_batches
                else y_true
            ),
        )

    # The following generator is used only for creating training batches,
    # so the random seed fully determines the sequence of training objects.
    batch_generator = torch.Generator(device).manual_seed(config["seed"])
    timer = delu.tools.Timer()
    early_stopping = delu.tools.EarlyStopping(config["patience"], mode="max")
    parameter_statistics = config.get("parameter_statistics", config["seed"] == 1)
    training_log = []
    writer = torch.utils.tensorboard.SummaryWriter(output)  # type: ignore[code]

    # Only bfloat16 was tested as amp_dtype.
    # However, float16 is supported as a fallback.
    # To enable float16, uncomment the two lines below.
    amp_dtype = (
        torch.bfloat16
        if config.get("amp", False)
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        # else torch.float16
        # if config.get('amp', False) and and torch.cuda.is_available()
        else None
    )
    amp_enabled = amp_dtype is not None
    # For FP16, the gradient scaler must be used.
    grad_scaler = torch.cuda.amp.GradScaler() if amp_dtype is torch.float16 else None  # type: ignore[code]
    logger.info(f"AMP enabled: {amp_enabled}")

    if config.get("compile", False):
        # NOTE
        # `torch.compile` is intentionally called without the `mode` argument,
        # because it caused issues with training.
        model = torch.compile(model)
        evaluation_mode = torch.no_grad
    else:
        evaluation_mode = torch.inference_mode

    @torch.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype)  # type: ignore[code]
    def apply_model(part: PartKey, idx: Tensor) -> Tensor:
        return (
            model(
                dataset.data["x_num"][part][idx] if "x_num" in dataset.data else None,
                dataset.data["x_cat"][part][idx] if "x_cat" in dataset.data else None,
            )
            .squeeze(-1)  # Remove the last dimension for regression predictions.
            .float()
        )

    @evaluation_mode()
    def evaluate(
        parts: list[PartKey], eval_batch_size: int
    ) -> tuple[
        dict[PartKey, Any], dict[PartKey, np.ndarray], dict[PartKey, np.ndarray], int
    ]:
        model.eval()
        head_predictions: dict[PartKey, np.ndarray] = {}
        for part in parts:
            while eval_batch_size:
                try:
                    head_predictions[part] = (
                        torch.cat(
                            [
                                apply_model(part, idx)
                                for idx in torch.arange(
                                    dataset.size(part), device=device
                                ).split(eval_batch_size)
                            ]
                        )
                        .cpu()
                        .numpy()
                    )
                except RuntimeError as err:
                    if not lib.is_oom_exception(err):
                        raise
                    eval_batch_size //= 2
                    logger.warning(f"eval_batch_size = {eval_batch_size}")
                else:
                    break
            if not eval_batch_size:
                RuntimeError("Not enough memory even for eval_batch_size=1")
        if dataset.task.is_regression:
            assert regression_label_stats is not None
            head_predictions = {
                k: v * regression_label_stats.std + regression_label_stats.mean
                for k, v in head_predictions.items()
            }
        else:
            head_predictions = {
                k: scipy.special.softmax(v, axis=-1)
                for k, v in head_predictions.items()
            }
            if dataset.task.is_binclass:
                head_predictions = {k: v[..., 1] for k, v in head_predictions.items()}

        predictions = {k: v.mean(1) for k, v in head_predictions.items()}
        metrics = (
            dataset.task.calculate_metrics(predictions, report["prediction_type"])
            if lib.are_valid_predictions(predictions)
            else {x: {"score": lib.WORST_SCORE} for x in predictions}
        )
        return metrics, predictions, head_predictions, eval_batch_size

    def save_checkpoint() -> None:
        lib.dump_checkpoint(
            output,
            {
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "batch_generator": batch_generator.get_state(),
                "random_state": delu.random.get_state(),
                "early_stopping": early_stopping,
                "report": report,
                "timer": timer,
                "training_log": training_log,
            }
            | (
                {} if grad_scaler is None else {"grad_scaler": grad_scaler.state_dict()}
            ),
        )
        lib.dump_report(output, report)
        lib.backup_output(output)

    print()
    timer.run()
    while config["n_epochs"] == -1 or step // epoch_size < config["n_epochs"]:
        print(f"[...] {lib.try_get_relative_path(output)} | {timer}")

        model.train()
        epoch_losses = []
        batches = (
            torch.randperm(
                dataset.size("train"),
                generator=batch_generator,
                device=device,
            ).split(batch_size)
            if share_training_batches
            else [
                x.transpose(0, 1).flatten()
                for x in torch.rand(
                    (config["model"]["k"], dataset.size("train")),
                    generator=batch_generator,
                    device=device,
                )
                .argsort(dim=1)
                .split(batch_size, dim=1)
            ]
        )
        for batch_idx in tqdm(batches, desc=f"Epoch {step // epoch_size} Step {step}"):
            optimizer.zero_grad()
            loss = loss_fn(apply_model("train", batch_idx), Y_train[batch_idx])
            if grad_scaler is None:
                loss.backward()
            else:
                grad_scaler.scale(loss).backward()

            if parameter_statistics and (
                step % epoch_size == 0  # The first batch of the epoch.
                or step // epoch_size == 0  # The first epoch.
            ):
                for k, v in lib.deep.compute_parameter_stats(model).items():
                    writer.add_scalars(k, v, step, timer.elapsed())
                    del k, v

            if gradient_clipping_norm is not None:
                if grad_scaler is not None:
                    grad_scaler.unscale_(optimizer)
                nn.utils.clip_grad.clip_grad_norm_(
                    model.parameters(), gradient_clipping_norm
                )
            if grad_scaler is None:
                optimizer.step()
            else:
                grad_scaler.step(optimizer)
                grad_scaler.update()

            step += 1
            epoch_losses.append(loss.detach())

        epoch_losses = torch.stack(epoch_losses).tolist()
        mean_loss = statistics.mean(epoch_losses)
        metrics, predictions, _, eval_batch_size = evaluate(
            ["val", "test"], eval_batch_size
        )

        training_log.append(
            {"epoch-losses": epoch_losses, "metrics": metrics, "time": timer.elapsed()}
        )
        lib.print_metrics(mean_loss, metrics)
        writer.add_scalars("loss", {"train": mean_loss}, step, timer.elapsed())
        for part in metrics:
            writer.add_scalars(
                "score", {part: metrics[part]["score"]}, step, timer.elapsed()
            )

        if (
            "metrics" not in report
            or metrics["val"]["score"] > report["metrics"]["val"]["score"]
        ):
            print("🌸 New best epoch! 🌸")
            report["best_step"] = step
            report["metrics"] = metrics
            save_checkpoint()
            lib.dump_predictions(output, predictions)

        early_stopping.update(metrics["val"]["score"])
        if early_stopping.should_stop() or not lib.are_valid_predictions(predictions):
            break

        print()
    report["time"] = str(timer)

    # >>>
    if lib.get_checkpoint_path(output).exists():
        model.load_state_dict(lib.load_checkpoint(output, weights_only=False)["model"])
    report["metrics"], predictions, head_predictions, _ = evaluate(
        ["train", "val", "test"], eval_batch_size
    )
    report["chunk_size"] = chunk_size
    report["eval_batch_size"] = eval_batch_size
    lib.dump_predictions(output, predictions)
    lib.dump_summary(output, lib.summarize(report))
    save_checkpoint()

    # >>> Submodel selection (TabM[B] & TabM[G]).
    if (
        config.get("head_selection", True)
        and head_predictions["train"].shape[1] > 1
        # The following conditions is a hack preventing the head selection during
        # the hyperparameter tuning, because bin/tune.py runs training
        # outside of the project directory.
        and lib.env.get_project_dir() in output.parents
        and output.parent.name != "trials"
    ):
        if output.parent.name.endswith("-evaluation"):
            best_head_output = (
                output.parent.with_name(
                    output.parent.name.removesuffix("-evaluation")
                    + "-best-head-evaluation"
                )
                / output.name
            )
            greedy_heads_output = (
                output.parent.with_name(
                    output.parent.name.removesuffix("-evaluation")
                    + "-greedy-heads-evaluation"
                )
                / output.name
            )
        else:
            best_head_output = output.with_name(output.name + "-best-head")
            greedy_heads_output = output.with_name(output.name + "-greedy-heads")
        for dir_ in [best_head_output, greedy_heads_output]:
            if dir_.exists():
                logger.warning(f"Removing the existing output: {dir_}")
                shutil.rmtree(dir_)

        prediction_type = (
            lib.PredictionType.PROBS
            if dataset.task.is_classification
            else lib.PredictionType.LABELS
        )
        head_selection_timer = delu.tools.Timer()
        head_selection_timer.run()

        # >>> TabM[B]: select the Best submodel.
        n_heads = head_predictions["val"].shape[1]
        head_val_scores = np.array(
            [
                dataset.task.calculate_metrics(
                    {"val": head_predictions["val"][:, i]}, prediction_type
                )["val"]["score"]
                for i in range(n_heads)
            ]
        )
        best_head_idx = int(np.argmax(head_val_scores))
        best_head_output.mkdir(parents=True)
        lib.finish(
            best_head_output,
            report
            | {
                "heads": [best_head_idx],
                "head_selection_time": str(head_selection_timer),
                "metrics": dataset.task.calculate_metrics(
                    {k: v[:, best_head_idx] for k, v in head_predictions.items()},
                    prediction_type,
                ),
            },
        )

        # >>> TabM[G]: Greedily select a powerful subset of submodels.

        # Start with the best head.
        greedy_idx = [best_head_idx]
        greedy_score = head_val_scores[best_head_idx]

        greedy_mask = [False] * n_heads
        greedy_mask[best_head_idx] = True

        while len(greedy_idx) < n_heads:
            new_idx = None
            new_score = None

            # Iterating through all heads.
            for head_idx in range(n_heads):
                # If the head is already in greedy_idx, skip it.
                if greedy_mask[head_idx]:
                    continue

                candidate_idx = [*greedy_idx, head_idx]
                candidate_score = dataset.task.calculate_metrics(
                    {"val": head_predictions["val"][:, candidate_idx].mean(1)},
                    prediction_type,
                )["val"]["score"]
                if candidate_score > greedy_score and (
                    new_score is None or candidate_score > new_score
                ):
                    new_idx = candidate_idx
                    new_score = candidate_score

            # If no head improves the current greedy score,
            # the head selection process is stopped.
            if new_idx is None:
                break
            else:
                assert new_score is not None
                greedy_score = new_score
                greedy_idx = new_idx

        greedy_heads_output.mkdir(parents=True)
        lib.finish(
            greedy_heads_output,
            report
            | {
                "heads": greedy_idx,
                "head_selection_time": str(head_selection_timer),
                "metrics": dataset.task.calculate_metrics(
                    {k: v[:, greedy_idx].mean(1) for k, v in head_predictions.items()},
                    prediction_type,
                ),
            },
        )

    lib.finish(output, report)
    return report


if __name__ == "__main__":
    import argparse
    import shutil
    import subprocess
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path, help="Config file (.toml)")
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=None,
        help="Output path (optional, auto-generated if not provided)",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--no-feature-selection", action="store_true", help="Disable feature selection"
    )
    parser.add_argument(
        "--sampler",
        type=str,
        default="diversity",
        choices=["diversity", "random"],
        help="Sampler type for feature selection",
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=0.1,
        help="Ratio of samples to use for feature importance",
    )
    parser.add_argument(
        "--importance-threshold",
        type=float,
        default=0.0,
        help="Threshold for feature exclusion",
    )
    parser.add_argument(
        "--explainer",
        type=str,
        default="permutation",
        choices=["permutation", "shapley", "sampler"],
        help="Explainer type for feature importance",
    )
    parser.add_argument(
        "--generate-collaborators",
        action="store_true",
        help="Auto-generate collaborator map for sampler explainer",
    )
    parser.add_argument(
        "--metric-fn",
        type=str,
        default="default",
        choices=["default", "model_output", "r2", "accuracy", "f1"],
        help="Metric function for feature importance calculation",
    )

    args = parser.parse_args()

    # Auto-generate output path if not provided
    if args.output is None:
        # Extract model and dataset from config path
        # Expected format: exp/{model}/{dataset}/0-evaluation/0.toml
        config_parts = args.config.parts

        # Find model and dataset from path
        model = None
        dataset = None
        eval_dir = None

        for i, part in enumerate(config_parts):
            if part == "exp" and i + 2 < len(config_parts):
                model = config_parts[i + 1]
                dataset = config_parts[i + 2]
                if i + 3 < len(config_parts):
                    eval_dir = config_parts[i + 3]
                break

        if model and dataset:
            # Generate output path based on feature selection settings
            if args.no_feature_selection:
                output_base = Path("exp/reproduce") / model / dataset
            else:
                output_base = (
                    Path("exp") / args.explainer / args.metric_fn / model / dataset
                )

            # Copy evaluation directory structure
            if eval_dir and "-evaluation" in eval_dir:
                # Extract the config index from filename (e.g., "0" from "0.toml")
                config_index = args.config.stem
                # Create subdirectory for this specific config
                output_path = output_base / eval_dir / config_index
            else:
                # Default to 0-evaluation/0
                output_path = output_base / "0-evaluation" / "0"

            # Create directory and copy config
            output_path.mkdir(parents=True, exist_ok=True)
            config_dest = output_path / args.config.name
            if not config_dest.exists() or args.force:
                shutil.copy2(args.config, config_dest)

            args.output = output_path
            logger.info(f"Auto-generated output path: {args.output}")
        else:
            raise ValueError(
                f"Could not extract model and dataset from config path: {args.config}"
            )

    lib.configure_libraries()
    main(
        args.config,
        args.output,
        force=args.force,
        use_feature_selection=not args.no_feature_selection,
        sampler_type=args.sampler,
        sample_ratio=args.sample_ratio,
        importance_threshold=args.importance_threshold,
        explainer_type=args.explainer,
        generate_collaborators=args.generate_collaborators,
        metric_fn=args.metric_fn,
    )
