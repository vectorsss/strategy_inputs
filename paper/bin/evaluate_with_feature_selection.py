#!/usr/bin/env python3
"""
Evaluate models with feature selection across multiple seeds.

Usage:
    python bin/evaluate_with_feature_selection.py exp/mlp/adult/0-evaluation --no-feature-selection
    python bin/evaluate_with_feature_selection.py exp/mlp/adult/0-evaluation --explainer permutation --metric-fn default
"""

import argparse
import shutil
import sys
from copy import deepcopy
from pathlib import Path

from loguru import logger

if __name__ == "__main__":
    _cwd = Path.cwd()
    assert _cwd.joinpath(
        "pixi.toml"
    ).exists(), "The script must be run from the `paper/` directory"
    sys.path.append(str(_cwd))
    del _cwd

import lib
from bin.model_with_feature_selection import main as model_main

DEFAULT_N_SEEDS = 15


def main(
    path: str | Path,
    n_seeds: int = DEFAULT_N_SEEDS,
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
):
    path = Path(path).resolve()
    assert path.is_dir()
    assert path.name.endswith(
        "-evaluation"
    ), f"Expected evaluation directory, got: {path}"

    evaluation_dir = path
    template_config_path = evaluation_dir / "0.toml"
    if not template_config_path.exists():
        raise FileNotFoundError(f"Template config not found: {template_config_path}")

    template_config = lib.load_config(template_config_path)

    # Determine output base path
    config_parts = evaluation_dir.parts
    model = None
    dataset = None
    eval_dir = evaluation_dir.name

    for i, part in enumerate(config_parts):
        if part == "exp" and i + 2 < len(config_parts):
            model = config_parts[i + 1]
            dataset = config_parts[i + 2]
            break

    if not model or not dataset:
        raise ValueError(
            f"Could not extract model and dataset from path: {evaluation_dir}"
        )

    # Create output base name based on selection method
    if top_k_percent is not None:
        explainer_base = f"{explainer_type}_{metric_fn}_top{int(top_k_percent)}"
    else:
        threshold_val = (
            importance_threshold if importance_threshold is not None else 0.0
        )
        explainer_base = f"{explainer_type}_{metric_fn}_{threshold_val}"

    # Generate output base path
    if not use_feature_selection:
        output_base = Path("exp/reproduce") / model / dataset / eval_dir
    else:
        output_base = Path("exp") / explainer_base / model / dataset / eval_dir

    logger.info(f"Running evaluation for {n_seeds} seeds")
    logger.info(f"Output directory: {output_base}")

    # Copy all .toml files to output directory
    output_base.mkdir(parents=True, exist_ok=True)
    for toml_file in evaluation_dir.glob("*.toml"):
        shutil.copy2(toml_file, output_base / toml_file.name)

    successful = 0
    failed = 0

    for seed in range(n_seeds):
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing seed {seed}")
        logger.info("=" * 60)

        # Prepare config for this seed
        config = deepcopy(template_config)
        config["seed"] = seed

        # Create config file for this seed if it doesn't exist
        config_path = evaluation_dir / f"{seed}.toml"
        if not config_path.exists():
            lib.dump_config(config_path.with_suffix(""), config)

        # Output path for this seed
        output = output_base / str(seed)

        # Check if already done
        if (output / "DONE").exists() and not force:
            logger.info(f"Seed {seed} already completed, skipping")
            successful += 1
            continue

        # Run the experiment
        try:
            result = model_main(
                config=config_path,
                output=output,
                force=force,
                use_feature_selection=use_feature_selection,
                sampler_type=sampler_type,
                sample_ratio=sample_ratio,
                importance_threshold=importance_threshold,
                top_k_percent=top_k_percent,
                explainer_type=explainer_type,
                generate_collaborators=generate_collaborators,
                metric_fn=metric_fn,
                use_cis=use_cis,
                graph_density=graph_density,
                max_collaborator_subset=max_collaborator_subset,
                sampling_iterations=sampling_iterations,
            )
            if result is not None:
                successful += 1
            else:
                failed += 1
        except Exception as e:
            logger.error(f"Failed to run seed {seed}: {e}")
            failed += 1
            # Clean up on failure
            if output.exists():
                shutil.rmtree(output)

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total seeds: {n_seeds}")
    logger.info(f"Successful: {successful}")
    logger.info(f"Failed: {failed}")
    logger.info(f"Output directory: {output_base}")


if __name__ == "__main__":
    lib.configure_libraries()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "path",
        type=Path,
        help="Evaluation directory (e.g., exp/mlp/adult/0-evaluation)",
    )
    parser.add_argument(
        "--n_seeds", type=int, default=DEFAULT_N_SEEDS, help="Number of seeds to run"
    )
    parser.add_argument(
        "--force", action="store_true", help="Force overwrite existing results"
    )

    # Feature selection arguments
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
        default=None,
        help="Ratio of samples to use for feature importance. If not specified, uses up to 100k samples",
    )
    parser.add_argument(
        "--importance-threshold",
        type=float,
        default=None,
        help="Threshold for feature exclusion (cannot be used with --top-k-percent). Default: 0.0",
    )
    parser.add_argument(
        "--top-k-percent",
        type=float,
        default=None,
        help="Select top k%% of features based on importance ranking (e.g., 80 for top 80%%). Cannot be used with --importance-threshold",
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
    parser.add_argument(
        "--use-cis",
        action="store_true",
        help="Use CIS values instead of Shapley values for sampler explainer",
    )
    parser.add_argument(
        "--graph-density",
        type=float,
        default=None,
        help="Target edge density ratio for graph construction (0 to 1). If not specified, uses 2x minimum ratio",
    )
    parser.add_argument(
        "--max-collaborator-subset",
        type=int,
        default=10,
        help="Maximum size of collaborator subset (m) for sampling. Default: 10",
    )
    parser.add_argument(
        "--sampling-iterations",
        type=int,
        default=None,
        help="Number of sampling iterations. If not specified, auto-calculated based on collaborator set size",
    )

    args = parser.parse_args()

    # Validate mutual exclusivity
    if args.top_k_percent is not None and args.importance_threshold is not None:
        parser.error(
            "--top-k-percent and --importance-threshold cannot be used together"
        )

    # Set default for importance_threshold if neither is specified
    if args.top_k_percent is None and args.importance_threshold is None:
        args.importance_threshold = 0.0

    if args.top_k_percent is not None:
        if not 0 < args.top_k_percent <= 100:
            parser.error("--top-k-percent must be between 0 and 100")
        # Set importance_threshold to None to avoid confusion
        args.importance_threshold = None

    main(
        path=args.path,
        n_seeds=args.n_seeds,
        force=args.force,
        use_feature_selection=not args.no_feature_selection,
        sampler_type=args.sampler,
        sample_ratio=args.sample_ratio,
        importance_threshold=args.importance_threshold,
        top_k_percent=args.top_k_percent,
        explainer_type=args.explainer,
        generate_collaborators=args.generate_collaborators,
        metric_fn=args.metric_fn,
        use_cis=args.use_cis,
        graph_density=args.graph_density,
        max_collaborator_subset=args.max_collaborator_subset,
        sampling_iterations=args.sampling_iterations,
    )
