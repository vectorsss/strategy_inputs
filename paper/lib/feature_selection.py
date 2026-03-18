"""Feature selection pipeline based on game-theoretic importance evaluation."""

import numpy as np
import pandas as pd
import torch
import json
import networkx as nx
from typing import Dict, List, Tuple, Optional, Union
from loguru import logger
import sys
from pathlib import Path

# Add the paper directory to sys.path to import samplers and explainers
paper_dir = Path(__file__).parent.parent
if str(paper_dir) not in sys.path:
    sys.path.append(str(paper_dir))

from samplers.base import RandomSampler
from samplers.diversity_sampler.diversity_sampler import DiversitySampler
from shapG import (
    PermutationExplainer,
    ShapGExplainer,
    ExactExplainer,
    BatchedModelCharacteristic,
    CISExplainer,
    GraphBuilder,
)

# Import tools if available
try:
    from tools.feature_analysis import generate_feature_collaborators
except ImportError:
    generate_feature_collaborators = None


class FeatureSelectionPipeline:
    """
    End-to-end feature selection framework based on game-theoretic perspective.

    Components:
    1. Sample selection for feature importance calculation
    2. Game-theoretic feature importance evaluation
    3. Redundant feature elimination
    4. Model training with selected features
    """

    def __init__(
        self,
        sampler_type: str = "diversity",
        sample_ratio: Optional[float] = None,
        importance_threshold: float = 0.0,
        top_k_percent: Optional[float] = None,
        metric_fn=None,
        seed: int = 42,
        explainer_type: str = "permutation",
        collaborator_map: Optional[Dict[int, List[int]]] = None,
        use_cis: bool = False,
        graph_construction_method: Optional[str] = None,
        graph_density_ratio: float = None,
        output_dir: Optional[str] = None,
        max_diversity_samples: int = 10000,
        max_collaborator_subset: int = 10,
        sampling_iterations: Optional[int] = None,
    ):
        """
        Initialize the feature selection pipeline.

        Args:
            sampler_type: 'diversity' or 'random' sampling
            sample_ratio: Fraction of training data to use for importance calculation. If None, uses up to max_diversity_samples
            importance_threshold: Threshold for feature exclusion (features with importance <= threshold are excluded)
            top_k_percent: If specified, select top k% of features based on importance ranking. Mutually exclusive with importance_threshold
            metric_fn: Metric function for evaluating model performance
            seed: Random seed for reproducibility
            explainer_type: 'permutation', 'shapley' (TimeSeriesExplainer), or 'sampler' (SamplerExplainer)
            collaborator_map: Required for 'sampler' explainer type. Dict mapping feature indices to their collaborators
            use_cis: If True, use CIS values instead of Shapley values for sampler explainer
            graph_construction_method: Method to construct graph ('rank_deletion', None)
            graph_density_ratio: Target edge density ratio for graph construction. If None, uses 1.5x minimum ratio
            max_diversity_samples: Maximum samples for diversity sampling (pre-sample large datasets to this size)
            max_collaborator_subset: Maximum size of collaborator subset (m) for sampling in SamplerExplainer
            sampling_iterations: Number of sampling iterations for SamplerExplainer. If None, auto-calculated
        """
        self.sampler_type = sampler_type
        self.sample_ratio = sample_ratio
        self.importance_threshold = (
            importance_threshold if importance_threshold is not None else 0.0
        )
        self.top_k_percent = top_k_percent
        self.metric_fn = metric_fn
        self.seed = seed
        self.explainer_type = explainer_type
        self.collaborator_map = collaborator_map
        self.use_cis = use_cis
        self.graph_construction_method = graph_construction_method
        self.graph_density_ratio = graph_density_ratio
        self._output_dir = output_dir
        self.max_diversity_samples = max_diversity_samples
        self.max_collaborator_subset = max_collaborator_subset
        self.sampling_iterations = sampling_iterations

        # Validate explainer type and collaborator map
        if (
            explainer_type == "sampler"
            and collaborator_map is None
            and graph_construction_method is None
        ):
            raise ValueError(
                "collaborator_map or graph_construction_method is required when using 'sampler' explainer type"
            )

        # Initialize sampler
        self.sampler = None
        self._init_sampler()

    def _init_sampler(self):
        """Initialize the appropriate sampler based on sampler_type."""
        # Will be initialized with actual sample size during fit
        self.sampler = None

    def select_samples(
        self,
        X: Union[np.ndarray, torch.Tensor],
        y: Union[np.ndarray, torch.Tensor],
        weight: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> Tuple[
        Union[np.ndarray, torch.Tensor],
        Union[np.ndarray, torch.Tensor],
        Union[np.ndarray, torch.Tensor],
    ]:
        """
        Select diverse or random samples for feature importance calculation.

        Args:
            X: Input features
            y: Target values
            weight: Sample weights (optional)

        Returns:
            Selected samples (X_sampled, y_sampled, weight_sampled)
        """
        # Convert torch tensors to numpy for sampling
        if isinstance(X, torch.Tensor):
            X_np = X.cpu().numpy()
            y_np = y.cpu().numpy()
            weight_np = weight.cpu().numpy() if weight is not None else np.ones(len(X))
            convert_back = True
        else:
            X_np = X
            y_np = y
            weight_np = weight if weight is not None else np.ones(len(X))
            convert_back = False

        # Calculate target number of samples
        if self.sample_ratio is None:
            # If no ratio specified, use up to max_diversity_samples
            n_samples = min(self.max_diversity_samples, len(X_np))
            logger.info(f"No sample ratio specified, using up to {n_samples} samples")
        else:
            # Use specified ratio but cap at max_diversity_samples for diversity sampling
            n_samples = int(len(X_np) * self.sample_ratio)
            if self.sampler_type == "diversity":
                n_samples = min(n_samples, self.max_diversity_samples)
                if n_samples < int(len(X_np) * self.sample_ratio):
                    logger.info(
                        f"Capping samples at {n_samples} (max_diversity_samples) instead of {int(len(X_np) * self.sample_ratio)}"
                    )

        # Ensure at least 100 samples, at most all samples
        n_samples = max(100, min(n_samples, len(X_np)))

        # For diversity sampling with very large datasets, do pre-sampling if needed
        if self.sampler_type == "diversity" and len(X_np) > self.max_diversity_samples:
            logger.info(
                f"Dataset has {len(X_np)} samples, pre-sampling to {self.max_diversity_samples} for diversity sampling"
            )
            np.random.seed(self.seed)
            pre_sample_indices = np.random.choice(
                len(X_np), self.max_diversity_samples, replace=False
            )
            X_np = X_np[pre_sample_indices]
            y_np = y_np[pre_sample_indices]
            weight_np = (
                weight_np[pre_sample_indices]
                if weight_np is not None
                else np.ones(len(X_np))
            )
            # Recalculate n_samples after pre-sampling
            if self.sample_ratio is not None:
                n_samples = min(n_samples, len(X_np))

        # Initialize sampler with correct number of samples
        if self.sampler_type == "diversity":
            self.sampler = DiversitySampler(
                num_samples=n_samples,
                metric="euclidean",
                initial_samples=min(100, n_samples // 10),
                use_clustering=True,
            )
        else:  # random
            self.sampler = RandomSampler(num_samples=n_samples)

        logger.info(f"Selecting {n_samples} samples using {self.sampler_type} sampler")

        # Perform sampling
        X_sampled, y_sampled, weight_sampled = self.sampler(
            X_np, y_np, weight_np, seed=self.seed
        )

        # Convert back to torch if needed
        if convert_back:
            # Ensure float32 for MPS compatibility
            X_sampled = torch.from_numpy(X_sampled.astype(np.float32)).to(X.device)
            y_sampled = torch.from_numpy(y_sampled.astype(np.float32)).to(y.device)
            weight_sampled = torch.from_numpy(weight_sampled.astype(np.float32)).to(
                weight.device if weight is not None else X.device
            )

        return X_sampled, y_sampled, weight_sampled

    def calculate_feature_importance(
        self,
        model,
        X_sampled: Union[np.ndarray, torch.Tensor],
        y_sampled: Union[np.ndarray, torch.Tensor],
        feature_names: Optional[List[str]] = None,
        feature_ranges: Optional[Dict[str, Tuple[int, int]]] = None,
        task_type: Optional[str] = None,
    ) -> Dict[Union[int, str], float]:
        """
        Calculate feature importance using the configured explainer type.

        Args:
            model: Trained model with predict method
            X_sampled: Sampled input features
            y_sampled: Sampled target values
            feature_names: Optional feature names
            feature_ranges: Optional dict mapping feature types to (start, end) indices
            task_type: Optional task type ('binclass', 'multiclass', 'regression')

        Returns:
            Dictionary mapping feature indices/names to importance scores
        """
        logger.info(
            f"Calculating feature importance using {self.explainer_type} explainer"
        )

        # Store feature ranges for model_predict
        self._feature_ranges = feature_ranges

        # Create a wrapper for the model if it's a torch model
        if hasattr(model, "eval"):
            model.eval()

        # Store reference to self for use in nested function
        pipeline_self = self

        def model_predict(X):
            if isinstance(X, np.ndarray):
                X = torch.from_numpy(X.astype(np.float32))

            # Get the device from model parameters, or use lib.get_device()
            try:
                device = next(model.parameters()).device
            except:
                # Import get_device from parent lib module
                import sys
                from pathlib import Path

                parent_dir = Path(__file__).parent.parent
                if str(parent_dir) not in sys.path:
                    sys.path.append(str(parent_dir))
                import lib

                device = lib.get_device()

            X = X.to(device)

            with torch.no_grad():
                # Handle both regular models and ensemble models
                if (
                    hasattr(model, "forward")
                    and "x_cat" in model.forward.__code__.co_varnames
                ):
                    # This is a model that expects separate numerical and categorical features
                    # We need to split the merged features back
                    if (
                        hasattr(pipeline_self, "_feature_ranges")
                        and pipeline_self._feature_ranges is not None
                    ):
                        x_num = None
                        x_cat = None

                        # Extract numerical features
                        if "num" in pipeline_self._feature_ranges:
                            start, end = pipeline_self._feature_ranges["num"]
                            x_num = X[:, start:end]

                        # Extract categorical features (both original cat and converted bin)
                        cat_parts = []
                        if "cat" in pipeline_self._feature_ranges:
                            start, end = pipeline_self._feature_ranges["cat"]
                            cat_parts.append(X[:, start:end])
                        if "bin" in pipeline_self._feature_ranges:
                            start, end = pipeline_self._feature_ranges["bin"]
                            cat_parts.append(X[:, start:end])

                        if cat_parts:
                            x_cat = torch.cat(cat_parts, dim=1)
                            # CRITICAL FIX: Ensure categorical indices are valid
                            # Shapley explainer might create masked values that are negative or too large
                            x_cat = torch.clamp(x_cat, min=0).long()

                            # If model has cat_cardinalities, ensure indices don't exceed them
                            if (
                                hasattr(model, "cat_cardinalities")
                                and model.cat_cardinalities
                            ):
                                for i, card in enumerate(model.cat_cardinalities):
                                    if i < x_cat.shape[1] and card is not None:
                                        x_cat[:, i] = torch.clamp(
                                            x_cat[:, i], max=card - 1
                                        )

                        output = model(x_num, x_cat)
                    else:
                        # Fallback: assume all features are numerical
                        output = model(X, None)
                else:
                    # This is a simple model like Linear
                    output = model(X)
                if output.dim() > 2:  # Ensemble output
                    output = output.mean(1)  # Average over ensemble dimension
                return output.cpu().numpy()

        # Determine task type
        is_classification = False
        n_classes = 0

        if task_type:
            # Use provided task type from dataset
            is_classification = task_type in ["binclass", "multiclass"]
            if task_type == "binclass":
                n_classes = 2
            elif task_type == "multiclass":
                # Try to infer number of classes from y_sampled
                if isinstance(y_sampled, torch.Tensor):
                    unique_values = torch.unique(y_sampled).cpu().numpy()
                else:
                    unique_values = np.unique(y_sampled)
                n_classes = len(unique_values)
        else:
            # Fallback: check target values if task_type not provided
            logger.warning("Task type not provided, inferring from target values")
            if isinstance(y_sampled, (np.ndarray, torch.Tensor)):
                if isinstance(y_sampled, torch.Tensor):
                    unique_values = torch.unique(y_sampled).cpu().numpy()
                else:
                    unique_values = np.unique(y_sampled)
                # If we have few unique integer values, likely classification
                if len(unique_values) < 20 and np.all(
                    unique_values == unique_values.astype(int)
                ):
                    is_classification = True
                    n_classes = len(unique_values)

        # Use appropriate default metric based on task type
        if self.metric_fn is None:
            if is_classification:
                # For classification: use correctness-based metric
                def default_metric(y_true, y_pred):
                    # Ensure shapes match
                    if y_true.ndim == 1:
                        y_true = y_true.reshape(-1, 1)
                    if y_pred.ndim == 1:
                        y_pred = y_pred.reshape(-1, 1)

                    # For probabilities, convert to class predictions
                    if (
                        y_pred.min() >= 0
                        and y_pred.max() <= 1
                        and not np.all(np.isin(y_pred, [0, 1]))
                    ):
                        # Binary classification with probabilities
                        if y_pred.shape[1] == 1:
                            y_pred_class = (y_pred > 0.5).astype(float)
                        else:
                            # Multiclass with probabilities
                            y_pred_class = np.argmax(y_pred, axis=1).reshape(-1, 1)
                    else:
                        # Already class predictions
                        y_pred_class = np.round(y_pred)

                    # Return 1 for correct, -1 for incorrect (per sample)
                    # This gives positive contribution for correct predictions
                    correct = (y_true == y_pred_class).astype(float)
                    # Map: correct (1) -> 1, incorrect (0) -> -1
                    return 2 * correct - 1

                metric = default_metric
                task_str = task_type if task_type else "inferred"
                logger.info(
                    f"Task type: {task_str} classification ({n_classes} classes)"
                )
                logger.info("Using correctness-based metric for classification")
            else:
                # For regression: use negative MSE
                def default_metric(y_true, y_pred):
                    # Ensure shapes match
                    if y_true.ndim == 1:
                        y_true = y_true.reshape(-1, 1)
                    if y_pred.ndim == 1:
                        y_pred = y_pred.reshape(-1, 1)

                    # Use negative MSE per sample
                    return -((y_true - y_pred) ** 2)

                metric = default_metric
                logger.info("Using negative MSE metric for regression task")
        elif self.metric_fn == "model_output":
            # Use model output directly as importance
            def model_output_metric(y_true, y_pred):
                if y_pred.ndim == 1:
                    y_pred = y_pred.reshape(-1, 1)
                # For multi-output, take mean across outputs
                if y_pred.shape[1] > 1:
                    return y_pred.mean(axis=1, keepdims=True)
                return y_pred

            metric = model_output_metric
        else:
            metric = self.metric_fn

        # Convert to numpy for explainer
        if isinstance(X_sampled, torch.Tensor):
            X_sampled_np = X_sampled.cpu().numpy()
            y_sampled_np = y_sampled.cpu().numpy()
        else:
            X_sampled_np = X_sampled
            if isinstance(y_sampled, torch.Tensor):
                y_sampled_np = y_sampled.cpu().numpy()
            else:
                y_sampled_np = y_sampled

        # Generate feature names if not provided
        if feature_names is None:
            n_features = X_sampled_np.shape[1]
            feature_names = [f"feature_{i}" for i in range(n_features)]

        # Create a wrapper class for the model with GPU-safe handling
        class ModelWrapper:
            def __init__(self, predict_fn):
                self.predict_fn = predict_fn

            def predict(self, X):
                # Ensure X is properly formatted and on the right device
                if isinstance(X, np.ndarray):
                    # For Shapley explainer, X might be masked data that needs special handling
                    # Ensure indices are within bounds for categorical features
                    X = np.clip(X, 0, None).astype(np.float32)
                return self.predict_fn(X)

        # Check if metric is global (returns scalar)
        is_global_metric = hasattr(metric, "__name__") and metric.__name__ in [
            "r2_metric",
            "accuracy_metric",
            "f1_metric",
        ]

        # Initialize explainer based on type
        if self.explainer_type == "permutation":
            explainer = PermutationExplainer(
                model=ModelWrapper(model_predict),
                metric=metric,
                feature_names=feature_names,
                n_repeats=5,  # Reduced for faster computation
                is_global_metric=is_global_metric,
            )
        elif self.explainer_type == "shapley":
            explainer = None  # computed inline in explain step below
        elif self.explainer_type == "sampler":
            # Build collaborator map if using graph construction
            if (
                self.graph_construction_method == "rank_deletion"
                and self.collaborator_map is None
            ):
                logger.info(
                    f"Constructing feature graph using rank_deletion with density {self.graph_density_ratio}"
                )
                # Use mixed similarity for better handling of different feature types
                # Use stored feature ranges if available
                feature_ranges_to_use = getattr(self, "_feature_ranges", None)

                # Check if this is binary classification
                is_binary = len(np.unique(y_sampled_np)) == 2

                # For binary classification, use mutual information instead of cosine
                # if is_binary:
                #     correlation_method = 'mutual_info'
                #     similarity_method = 'mutual_info'
                #     logger.info("Using mutual information for binary classification graph construction")
                # else:
                #     correlation_method = 'cosine'
                #     similarity_method = 'cosine'
                correlation_method = "cosine"
                similarity_method = "cosine"

                graph = GraphBuilder.from_rank_deletion(
                    X_sampled_np,
                    y_sampled_np,
                    density_ratio=self.graph_density_ratio,
                    correlation_method=correlation_method,
                    similarity_method=similarity_method,
                    feature_ranges=feature_ranges_to_use,
                    use_mixed_similarity=False,
                    use_target_aware=False,
                    enforce_cross_type_edges=False,
                )
                self.collaborator_map = GraphBuilder.to_collaborator_map(graph)

                # Debug: Print collaborator map with feature names
                logger.info(
                    f"Generated collaborator map for {len(self.collaborator_map)} features"
                )

                # Create a mapping for feature names
                def get_feature_name(idx):
                    if feature_ranges_to_use:
                        if "num" in feature_ranges_to_use:
                            start, end = feature_ranges_to_use["num"]
                            if start <= idx < end:
                                return f"num_{idx - start}"
                        if "cat" in feature_ranges_to_use:
                            start, end = feature_ranges_to_use["cat"]
                            if start <= idx < end:
                                return f"cat_{idx - start}"
                        if "bin" in feature_ranges_to_use:
                            start, end = feature_ranges_to_use["bin"]
                            if start <= idx < end:
                                return f"bin_{idx - start}"
                    return str(idx)

                logger.info("Collaborator map details:")
                for feat_idx, collaborators in sorted(self.collaborator_map.items())[
                    :5
                ]:  # Show first 5
                    feat_name = get_feature_name(feat_idx)
                    collab_names = [get_feature_name(c) for c in collaborators]
                    logger.info(f"  {feat_name}: collaborators {collab_names}")

                # Save and visualize graph
                import networkx as nx
                import json
                import os
                import matplotlib.pyplot as plt
                from matplotlib.patches import Patch

                # Save graph structure with feature type information
                graph_data = {
                    "nodes": list(graph.nodes()),
                    "edges": [
                        (u, v, {"weight": graph[u][v]["weight"]})
                        for u, v in graph.edges()
                    ],
                    "num_nodes": graph.number_of_nodes(),
                    "num_edges": graph.number_of_edges(),
                    "density": nx.density(graph),
                    "is_connected": nx.is_connected(graph),
                    "feature_ranges": feature_ranges_to_use,
                    "feature_types": {},
                }

                # Add feature type information for each node
                for node in graph.nodes():
                    node_str = str(node)  # Convert to string for JSON compatibility
                    if feature_ranges_to_use:
                        if "num" in feature_ranges_to_use:
                            start, end = feature_ranges_to_use["num"]
                            if start <= node < end:
                                graph_data["feature_types"][node_str] = {
                                    "type": "numerical",
                                    "name": f"num_{node - start}",
                                    "index": node,
                                }
                                continue
                        if "cat" in feature_ranges_to_use:
                            start, end = feature_ranges_to_use["cat"]
                            if start <= node < end:
                                graph_data["feature_types"][node_str] = {
                                    "type": "categorical",
                                    "name": f"cat_{node - start}",
                                    "index": node,
                                }
                                continue
                        if "bin" in feature_ranges_to_use:
                            start, end = feature_ranges_to_use["bin"]
                            if start <= node < end:
                                graph_data["feature_types"][node_str] = {
                                    "type": "binary",
                                    "name": f"bin_{node - start}",
                                    "index": node,
                                }
                                continue
                    # Default if not in any range
                    graph_data["feature_types"][node_str] = {
                        "type": "unknown",
                        "name": str(node),
                        "index": node,
                    }

                # Save to output directory if available
                if hasattr(self, "_output_dir") and self._output_dir:
                    debug_dir = Path(self._output_dir)
                else:
                    # Fallback to general debug directory
                    debug_dir = Path("debug_graphs")
                debug_dir.mkdir(exist_ok=True)

                # Use actual density ratio in filename (might be auto-adjusted)
                actual_density = graph.graph.get(
                    "actual_density_ratio", self.graph_density_ratio
                )
                if actual_density is None:
                    actual_density = nx.density(graph)

                # Save graph info (with sorted feature_types by index)
                graph_file = debug_dir / f"graph_density_{actual_density:.3f}.json"
                # Sort feature_types by index for better readability
                if "feature_types" in graph_data:
                    sorted_feature_types = dict(
                        sorted(
                            graph_data["feature_types"].items(),
                            key=lambda x: (
                                x[1].get("index", float("inf"))
                                if isinstance(x[1], dict)
                                else float("inf")
                            ),
                        )
                    )
                    graph_data["feature_types"] = sorted_feature_types
                with open(graph_file, "w") as f:
                    json.dump(graph_data, f, indent=2, default=str)
                logger.info(f"Saved graph structure to {graph_file}")

                # Save collaborator map (sorted by numerical feature index)
                collab_file = (
                    debug_dir / f"collaborator_map_density_{actual_density:.3f}.json"
                )

                # Sort by numerical index - handle both int and string keys
                def get_sort_key(item):
                    key = item[0]
                    if isinstance(key, int):
                        return key
                    elif isinstance(key, str):
                        if key.isdigit():
                            return int(key)
                        elif "_" in key:
                            try:
                                return int(key.split("_")[-1])
                            except ValueError:
                                return float("inf")  # Put non-numeric at end
                    return float("inf")

                sorted_collaborator_map = dict(
                    sorted(self.collaborator_map.items(), key=get_sort_key)
                )
                with open(collab_file, "w") as f:
                    json.dump(sorted_collaborator_map, f, indent=2)
                logger.info(f"Saved collaborator map to {collab_file}")

                # Visualize the graph
                self._visualize_graph(graph, graph_data["feature_types"], debug_dir)

            _char_fn = BatchedModelCharacteristic(
                model=ModelWrapper(model_predict),
                X=X_sampled_np,
                y=y_sampled_np,
                metric_fn=metric,
                chunk_size=max(1, 512 // len(X_sampled_np)),
            )
            explainer = ShapGExplainer(
                _char_fn,
                n_samples=self.max_collaborator_subset or 15,
                verbose=True,
            ).fit(graph)
        else:
            raise ValueError(f"Unknown explainer type: {self.explainer_type}")

        # Calculate Shapley or CIS values
        if self.explainer_type == "sampler" and self.use_cis:
            logger.info("Calculating CIS values...")
            n_feat = X_sampled_np.shape[1]
            _char_fn = BatchedModelCharacteristic(
                model=ModelWrapper(model_predict),
                X=X_sampled_np,
                y=y_sampled_np,
                metric_fn=metric,
            )
            _cis_dict = CISExplainer(_char_fn).fit_explain(nx.complete_graph(n_feat))
            importance_values = {
                feature_names[i]: _cis_dict[i] for i in range(n_feat)
            }
        elif self.explainer_type == "shapley":
            n_feat = X_sampled_np.shape[-1]
            _char_fn = BatchedModelCharacteristic(
                model=ModelWrapper(model_predict),
                X=X_sampled_np,
                y=y_sampled_np,
                metric_fn=metric,
                chunk_size=max(1, 512 // len(X_sampled_np)),
            )
            _shap_dict = ExactExplainer(_char_fn, verbose=True).fit_explain(
                nx.path_graph(n_feat)
            )
            _vals = np.stack([_shap_dict[i] for i in range(n_feat)], axis=-1)
            importance_values = {name: _vals[..., j] for j, name in enumerate(feature_names)}
        elif self.explainer_type == "sampler":
            shap_dict = explainer.explain()
            n_feat = X_sampled_np.shape[1]
            importance_values = {
                feature_names[i]: shap_dict[i] for i in range(n_feat)
            }
        else:
            importance_values = explainer.explain(X_sampled_np, y_sampled_np)

        # Average importance values across samples for each feature
        # For model_output metric, we use absolute values
        # For accuracy/R2 and default, we don't need absolute values
        # use_absolute = self.metric_fn == 'model_output' or self.metric_fn is None
        use_absolute = self.metric_fn == "model_output"

        if isinstance(importance_values, dict):
            if use_absolute:
                feature_importance = {
                    feature: float(np.abs(values).mean())
                    for feature, values in importance_values.items()
                }
            else:
                feature_importance = {
                    feature: float(np.mean(values))
                    for feature, values in importance_values.items()
                }
        else:
            if use_absolute:
                feature_importance = {
                    i: float(np.abs(importance_values[:, i]).mean())
                    for i in range(importance_values.shape[1])
                }
            else:
                feature_importance = {
                    i: float(importance_values[:, i].mean())
                    for i in range(importance_values.shape[1])
                }

        return feature_importance

    def select_features(
        self, feature_importance: Dict[Union[int, str], float], n_features: int
    ) -> List[Union[int, str]]:
        """
        Select features based on importance scores.

        Args:
            feature_importance: Dictionary mapping features to importance scores
            n_features: Total number of features

        Returns:
            List of selected feature indices/names
        """
        # Sort features by importance (descending)
        sorted_features = sorted(
            feature_importance.items(), key=lambda x: x[1], reverse=True
        )

        # Debug: print feature importance values
        logger.info("Feature importance values:")
        for feature, importance in sorted_features:
            logger.info(f"  {feature}: {importance:.6f}")

        # Select features based on method
        if self.top_k_percent is not None:
            # Select top k% of features
            n_to_select = max(1, int(n_features * self.top_k_percent / 100))
            selected_features = [
                feature for feature, _ in sorted_features[:n_to_select]
            ]
            logger.info(
                f"Selected top {self.top_k_percent}% ({len(selected_features)}) out of {n_features} features"
            )
            excluded_count = n_features - len(selected_features)
            if excluded_count > 0:
                min_excluded_importance = (
                    sorted_features[n_to_select][1]
                    if n_to_select < len(sorted_features)
                    else float("-inf")
                )
                logger.info(
                    f"Excluded {excluded_count} features with importance <= {min_excluded_importance:.6f}"
                )
        else:
            # Filter features based on threshold
            selected_features = [
                feature
                for feature, importance in sorted_features
                if importance > self.importance_threshold
            ]
            logger.info(
                f"Selected {len(selected_features)} out of {n_features} features"
            )
            logger.info(
                f"Excluded {n_features - len(selected_features)} features with importance <= {self.importance_threshold}"
            )

        logger.info(f"Selected features: {selected_features}")

        return selected_features

    def create_feature_mask(
        self,
        selected_features: List[Union[int, str]],
        n_features: int,
        feature_names: Optional[List[str]] = None,
    ) -> np.ndarray:
        """
        Create a boolean mask for selected features.

        Args:
            selected_features: List of selected feature indices or names
            n_features: Total number of features
            feature_names: Optional list of feature names for mapping

        Returns:
            Boolean mask array
        """
        mask = np.zeros(n_features, dtype=bool)

        # Create feature name to index mapping if names are provided
        name_to_idx = {}
        if feature_names:
            name_to_idx = {name: idx for idx, name in enumerate(feature_names)}

        for feature in selected_features:
            if isinstance(feature, int):
                mask[feature] = True
            elif isinstance(feature, str):
                # Try to find in name mapping first
                if feature in name_to_idx:
                    mask[name_to_idx[feature]] = True
                elif feature.startswith("feature_"):
                    # Extract index from 'feature_0'
                    try:
                        idx = int(feature.split("_")[1])
                        mask[idx] = True
                    except (ValueError, IndexError):
                        logger.warning(f"Could not parse feature name: {feature}")
                else:
                    logger.warning(f"Unknown feature: {feature}")
        return mask

    def create_separate_feature_masks(
        self, feature_mask: np.ndarray, feature_ranges: Dict[str, Tuple[int, int]]
    ) -> Dict[str, np.ndarray]:
        """
        Split a combined feature mask into separate masks for each feature type.

        Args:
            feature_mask: Combined boolean mask for all features
            feature_ranges: Dict mapping feature types to (start, end) indices

        Returns:
            Dict mapping feature types to their boolean masks
        """
        separate_masks = {}

        for feature_type, (start, end) in feature_ranges.items():
            if end > start:
                separate_masks[feature_type] = feature_mask[start:end]
            else:
                separate_masks[feature_type] = np.array([], dtype=bool)

        return separate_masks

    @staticmethod
    def merge_features(
        X_num: Optional[Union[np.ndarray, torch.Tensor]] = None,
        X_cat: Optional[Union[np.ndarray, torch.Tensor]] = None,
        X_bin: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> Tuple[Union[np.ndarray, torch.Tensor], List[str], Dict[str, Tuple[int, int]]]:
        """
        Merge numerical, categorical, and binary features into a single array.

        Args:
            X_num: Numerical features (optional)
            X_cat: Categorical features (optional)
            X_bin: Binary features (optional)

        Returns:
            merged_features: Combined feature array
            feature_names: List of feature names
            feature_ranges: Dict mapping feature type to (start_idx, end_idx)
        """
        features_to_merge = []
        feature_names = []
        feature_ranges = {}
        current_idx = 0

        # Handle numerical features
        if X_num is not None:
            n_num = X_num.shape[1] if len(X_num.shape) > 1 else 1
            features_to_merge.append(X_num)
            feature_names.extend([f"num_{i}" for i in range(n_num)])
            feature_ranges["num"] = (current_idx, current_idx + n_num)
            current_idx += n_num

        # Handle categorical features
        if X_cat is not None:
            n_cat = X_cat.shape[1] if len(X_cat.shape) > 1 else 1
            features_to_merge.append(X_cat)
            feature_names.extend([f"cat_{i}" for i in range(n_cat)])
            feature_ranges["cat"] = (current_idx, current_idx + n_cat)
            current_idx += n_cat

        # Handle binary features
        if X_bin is not None:
            n_bin = X_bin.shape[1] if len(X_bin.shape) > 1 else 1
            features_to_merge.append(X_bin)
            feature_names.extend([f"bin_{i}" for i in range(n_bin)])
            feature_ranges["bin"] = (current_idx, current_idx + n_bin)
            current_idx += n_bin

        # Merge features
        if len(features_to_merge) == 0:
            raise ValueError("At least one feature type must be provided")
        elif len(features_to_merge) == 1:
            merged_features = features_to_merge[0]
        else:
            # Determine if we're working with numpy or torch
            if isinstance(features_to_merge[0], torch.Tensor):
                # Ensure all features are float tensors for concatenation
                features_to_merge = [f.float() for f in features_to_merge]
                merged_features = torch.cat(features_to_merge, dim=1)
            else:
                # Convert to float for numpy concatenation
                features_to_merge = [f.astype(np.float32) for f in features_to_merge]
                merged_features = np.concatenate(features_to_merge, axis=1)

        return merged_features, feature_names, feature_ranges

    def fit_transform(
        self,
        X_train: Union[np.ndarray, torch.Tensor],
        y_train: Union[np.ndarray, torch.Tensor],
        model,
        weight_train: Optional[Union[np.ndarray, torch.Tensor]] = None,
        feature_names: Optional[List[str]] = None,
        feature_ranges: Optional[Dict[str, Tuple[int, int]]] = None,
        task_type: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Perform the complete feature selection pipeline.

        Args:
            X_train: Training features
            y_train: Training targets
            model: Model to use for importance evaluation
            weight_train: Optional sample weights
            feature_names: Optional feature names
            feature_ranges: Optional dict mapping feature types to (start, end) indices
            task_type: Optional task type ('binclass', 'multiclass', 'regression')

        Returns:
            feature_mask: Boolean mask for selected features
            selection_info: Dictionary with selection statistics
        """
        n_features = X_train.shape[1]

        # Step 1: Sample selection
        X_sampled, y_sampled, weight_sampled = self.select_samples(
            X_train, y_train, weight_train
        )

        # Step 2: Feature importance calculation
        feature_importance = self.calculate_feature_importance(
            model, X_sampled, y_sampled, feature_names, feature_ranges, task_type
        )

        # Step 3: Feature selection
        selected_features = self.select_features(feature_importance, n_features)

        # Step 4: Create feature mask
        feature_mask = self.create_feature_mask(
            selected_features, n_features, feature_names
        )

        # Prepare selection info
        selection_info = {
            "n_features_original": n_features,
            "n_features_selected": len(selected_features),
            "n_features_excluded": n_features - len(selected_features),
            "feature_importance": feature_importance,
            "selected_features": selected_features,
            "excluded_features": [
                i for i in range(n_features) if f"feature_{i}" not in selected_features
            ],
            "sample_size": len(X_sampled),
            "sampler_type": self.sampler_type,
        }

        return feature_mask, selection_info

    def _visualize_graph(self, graph, feature_types, output_dir):
        """Visualize the collaboration graph with feature types color-coded."""
        import matplotlib

        matplotlib.use("Agg")  # Use non-interactive backend
        import matplotlib.pyplot as plt
        import networkx as nx
        from matplotlib.patches import Patch
        from pathlib import Path

        plt.figure(figsize=(14, 10))

        # Use spring layout for better visualization
        pos = nx.spring_layout(graph, k=2.5, iterations=50, seed=42)

        # Determine node colors based on feature type
        node_colors = []
        node_labels = {}

        # Color mapping for different feature types
        color_map = {
            "numerical": "lightblue",
            "categorical": "lightcoral",
            "binary": "lightgreen",
            "unknown": "lightgray",
        }

        for node in graph.nodes():
            # Use feature_types from graph data
            node_key = str(node)
            if node_key in feature_types:
                feat_info = feature_types[node_key]
                node_colors.append(color_map.get(feat_info["type"], "lightgray"))
                # Use index instead of prefixed name
                node_labels[node] = str(feat_info.get("index", node))
            else:
                # Default if no type information
                node_colors.append("lightgray")
                node_labels[node] = str(node)
                logger.debug(f"Node {node} not found in feature_types")

        # Adaptive sizes based on number of nodes
        n_nodes = graph.number_of_nodes()
        if n_nodes <= 20:
            node_size = 800
            font_size = 9
            edge_max_width = 3.5
            edge_min_width = 0.5
        elif n_nodes <= 50:
            node_size = 400
            font_size = 7
            edge_max_width = 2.5
            edge_min_width = 0.3
        elif n_nodes <= 100:
            node_size = 200
            font_size = 5
            edge_max_width = 1.5
            edge_min_width = 0.2
        else:  # > 100 nodes
            node_size = 100
            font_size = 4
            edge_max_width = 1.0
            edge_min_width = 0.1

        # Draw nodes with different colors for different types
        nx.draw_networkx_nodes(
            graph,
            pos,
            node_color=node_colors,
            node_size=node_size,
            alpha=0.9,
            edgecolors="black",
            linewidths=1,
        )

        # Draw edges with weights as thickness
        edges = graph.edges()
        weights = [graph[u][v]["weight"] for u, v in edges]
        max_weight = max(weights) if weights else 1
        min_weight = min(weights) if weights else 0
        # Scale edge widths
        edge_widths = [
            (
                edge_min_width
                + (edge_max_width - edge_min_width)
                * (w - min_weight)
                / (max_weight - min_weight)
                if max_weight > min_weight
                else (edge_min_width + edge_max_width) / 2
            )
            for w in weights
        ]

        nx.draw_networkx_edges(
            graph, pos, width=edge_widths, alpha=0.3, edge_color="gray"
        )

        # Draw labels
        nx.draw_networkx_labels(
            graph, pos, labels=node_labels, font_size=font_size, font_weight="bold"
        )

        # Add legend
        legend_elements = [
            Patch(facecolor="lightblue", edgecolor="black", label="Numerical"),
            Patch(facecolor="lightcoral", edgecolor="black", label="Categorical"),
            Patch(facecolor="lightgreen", edgecolor="black", label="Binary"),
        ]
        plt.legend(handles=legend_elements, loc="upper right", fontsize=12)

        # Use actual density in title
        density_display = graph.graph.get("actual_density_ratio", nx.density(graph))
        plt.title(
            f"Feature Collaboration Graph (density={density_display:.3f})\n"
            f"Nodes: {graph.number_of_nodes()}, Edges: {graph.number_of_edges()}, "
            f"Edge thickness = similarity strength",
            fontsize=12,
        )
        plt.axis("off")
        plt.tight_layout()

        # Save the visualization
        # Use actual density from graph metadata if available
        actual_density = graph.graph.get(
            "actual_density_ratio", self.graph_density_ratio
        )
        if actual_density is None:
            actual_density = nx.density(graph)

        viz_file = Path(output_dir) / f"graph_density_{actual_density:.3f}.png"
        plt.savefig(viz_file, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved graph visualization to {viz_file}")
