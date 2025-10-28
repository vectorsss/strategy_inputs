import numpy as np
import pandas as pd
import math
import networkx as nx
from itertools import product, combinations
from typing import Union, List, Dict, Optional, Tuple, Iterator, Callable
from tqdm import tqdm
from functools import lru_cache
from scipy.stats import pearsonr, kendalltau, spearmanr
from scipy.spatial.distance import cosine
from loguru import logger

from .base import BaseExplainer


class SamplerExplainer(BaseExplainer):
    """
    Explainer that calculates Shapley values based on sampling coalitions
    defined by feature collaborators.

    Instead of considering all 2^M coalitions, for each feature i, it only
    considers coalitions formed by subsets of its collaborators (including itself).
    """

    def __init__(
        self,
        model,
        metric,
        collaborator_map: Dict[int, List[int]],
        feature_names=None,
        mask_value=None,
        is_global_metric=False,
        max_collaborator_subset: int = None,
        sampling_iterations: int = None,
    ):
        """
        Initialize the SamplerExplainer.

        Parameters:
        - model: Trained predictive model that implements a predict method.
        - metric: Performance metric function for evaluating predictions.
        - collaborator_map: Dictionary mapping each feature index to a list of
                          indices of its collaborators (must include the feature itself).
                          Example: {0: [0, 2], 1: [1], 2: [0, 2]}
        - feature_names: Optional list of feature names.
        - mask_value: Optional value(s) to use when masking features. If None, use feature means.
        - is_global_metric: If True, metric returns a single scalar for the entire batch.
        - max_collaborator_subset: Maximum size of collaborator subset to consider (m in ShapG).
                                   If None, consider all collaborators.
        - sampling_iterations: Number of sampling iterations when collaborator set is large.
                              If None, calculated automatically based on collaborator set size.
        """
        super().__init__(model, metric, feature_names)
        self.collaborator_map = collaborator_map
        self.mask_value = mask_value
        self.is_global_metric = is_global_metric
        self.max_collaborator_subset = max_collaborator_subset
        self.sampling_iterations = sampling_iterations

        # Basic validation of the map
        if not isinstance(self.collaborator_map, dict):
            raise TypeError("collaborator_map must be a dictionary.")
        for feature_idx, collaborators in self.collaborator_map.items():
            if not isinstance(collaborators, list) or feature_idx not in collaborators:
                raise ValueError(
                    f"Collaborators for feature {feature_idx} must be a list "
                    f"and include the feature index itself."
                )

    def _calculate_shapley_weight(
        self, subset_size: int, collaborator_set_size: int
    ) -> float:
        """
        Calculate the Shapley weight for a specific subset size.

        Weight formula: s! * (k_c - s)! / (k_c + 1)!
        where s = |S| (subset_size)
        and k_c = |Collaborators - {i}| (collaborator_set_size)
        """
        if collaborator_set_size < 0:
            # Should not happen with valid collaborator_map
            return 0.0
        if collaborator_set_size == 0:
            # Only one collaborator (the feature itself), subset size must be 0
            return 1.0 if subset_size == 0 else 0.0

        # Ensure factorials are well-defined
        if subset_size < 0 or subset_size > collaborator_set_size:
            return 0.0  # Invalid subset size for the given collaborator set

        numerator = math.factorial(subset_size) * math.factorial(
            collaborator_set_size - subset_size
        )
        denominator = math.factorial(collaborator_set_size + 1)
        return numerator / denominator

    def _generate_coalitions_for_feature(
        self, feature_idx: int, n_features: int
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Generate coalition masks for a specific feature and calculate weights.

        Parameters:
        - feature_idx: Index of the feature to generate coalitions for
        - n_features: Total number of features

        Returns:
        - all_masks: Array of all coalition masks
        - weights: Array of weights for each pair of coalitions
        - num_coalitions_per_pair: Number of coalitions per feature pair (S, S+i)
        """
        collaborators = self.collaborator_map[feature_idx]
        # Core collaborators (excluding the feature itself)
        core_collaborators = [c for c in collaborators if c != feature_idx]
        k_c = len(core_collaborators)  # Size of the set C_i = F_i \ {i}

        masks_without_i = []
        weights = []

        # Handle special case: Feature is its only collaborator
        if k_c == 0:
            mask_empty = np.zeros(n_features, dtype=int)
            mask_feature_i = np.zeros(n_features, dtype=int)
            mask_feature_i[feature_idx] = 1
            all_masks = np.array([mask_empty, mask_feature_i])
            return all_masks, np.array([1.0]), 1

        # Determine if we need to sample based on collaborator set size
        m = self.max_collaborator_subset if self.max_collaborator_subset else k_c
        m = min(m, k_c)  # Can't sample more than we have

        need_sampling = k_c > m

        if need_sampling:
            # Use sampling when collaborator set is larger than m
            import random
            from math import log2, ceil

            random.seed(42)  # For reproducibility

            # Calculate number of sampling iterations
            if self.sampling_iterations:
                sample_nums = self.sampling_iterations
            else:
                # Auto-calculate based on ShapG formula
                sample_nums = ceil(
                    k_c / m * (log2(k_c) + 0.5772156649)
                )  # Euler-Mascheroni constant

            logger.info(
                f"Feature {feature_idx}: Sampling {m} out of {k_c} collaborators, {sample_nums} iterations"
            )

            # Coefficient for unbiased estimation
            coeff = (k_c + 1) / (m + 1) / sample_nums

            for iter_num in range(sample_nums):
                # Sample m collaborators from the full set
                sampled_collaborators = random.sample(core_collaborators, m)

                # Generate all subsets of the sampled collaborators
                for s_size in range(m + 1):
                    # Calculate Shapley weight for this coalition size
                    weight = self._calculate_shapley_weight(s_size, m)
                    if weight == 0:
                        continue

                    for subset_indices in combinations(sampled_collaborators, s_size):
                        # Create mask for S (feature i is OFF)
                        mask_s = np.zeros(n_features, dtype=int)
                        mask_s[list(subset_indices)] = 1
                        # Ensure feature i is off
                        mask_s[feature_idx] = 0
                        masks_without_i.append(mask_s)

                        # Store weight scaled by coefficient for unbiased estimation
                        weights.append(weight * coeff)
        else:
            # No sampling needed: iterate through all subsets
            for s_size in range(k_c + 1):
                weight = self._calculate_shapley_weight(s_size, k_c)
                if weight == 0:
                    continue  # Skip if weight is zero

                for subset_indices in combinations(core_collaborators, s_size):
                    # Create mask for S (feature i is OFF)
                    mask_s = np.zeros(n_features, dtype=int)
                    mask_s[list(subset_indices)] = 1
                    # Ensure feature i is off
                    mask_s[feature_idx] = 0
                    masks_without_i.append(mask_s)

                    # Store weight for this coalition pair
                    weights.append(weight)

        # Now create all masks with feature i turned ON by duplicating masks_without_i
        masks_with_i = []
        for mask in masks_without_i:
            # Create a copy to avoid modifying original masks
            mask_with_i = mask.copy()
            mask_with_i[feature_idx] = 1
            masks_with_i.append(mask_with_i)

        # Combine all masks for efficient processing (all OFF masks followed by all ON masks)
        all_masks = np.array(masks_without_i + masks_with_i)
        num_coalitions_per_pair = len(masks_without_i)  # Number of coalitions per pair

        return all_masks, np.array(weights), num_coalitions_per_pair

    def _generate_masked_data_iterator(self, X, feature_idx, all_masks, batch_size=32):
        """
        Generate an iterator that yields batches of masked data for a feature.

        Parameters:
        - X: Input data
        - feature_idx: Current feature index
        - all_masks: Coalition masks to apply
        - batch_size: Number of samples to process at once

        Yields:
        - Batches of masked data
        """
        is_timeseries = X.ndim == 3
        n_samples = X.shape[0]
        n_features = X.shape[2] if is_timeseries else X.shape[1]
        n_coalitions = all_masks.shape[0]

        # Determine mask_value for each feature
        mask_value = self.mask_value
        if mask_value is None:
            if is_timeseries:
                mask_value = np.mean(X, axis=(0, 1))
            else:
                mask_value = np.mean(X, axis=0)
        elif np.isscalar(mask_value):
            mask_value = np.full(n_features, mask_value)

        # Process samples in batches
        for batch_start in range(0, n_samples, batch_size):
            batch_end = min(batch_start + batch_size, n_samples)
            data_batch = X[batch_start:batch_end]

            if is_timeseries:
                # data: (batch_size, n_steps, n_features)
                n_steps = data_batch.shape[1]
                masks_reshaped = all_masks.reshape(
                    n_coalitions, 1, -1
                )  # (n_coalitions, 1, n_features)

                # Repeat each sample n_coalitions times
                data_expanded = np.repeat(
                    data_batch, n_coalitions, axis=0
                )  # (batch_size * n_coalitions, n_steps, n_features)

                # Tile masks for each sample and across time steps
                masks_expanded = np.tile(
                    masks_reshaped, (batch_end - batch_start, n_steps, 1)
                )

                # Expand mask_value
                mask_values_expanded = np.tile(
                    mask_value, (data_expanded.shape[0], n_steps, 1)
                )

                # Apply mask
                masked_data = data_expanded * masks_expanded + mask_values_expanded * (
                    1 - masks_expanded
                )

            else:
                # data: (batch_size, n_features)
                # Repeat each sample n_coalitions times
                data_expanded = np.repeat(
                    data_batch, n_coalitions, axis=0
                )  # (batch_size * n_coalitions, n_features)

                # Tile masks for each sample
                masks_expanded = np.tile(all_masks, (batch_end - batch_start, 1))

                # Expand mask_value
                mask_values_expanded = np.tile(mask_value, (data_expanded.shape[0], 1))

                # Apply mask
                masked_data = data_expanded * masks_expanded + mask_values_expanded * (
                    1 - masks_expanded
                )

            yield masked_data

    def calculate_shapley_values(self, X, y, max_combinations=1024, verbose=True):
        """
        Calculate Shapley values based on feature collaborators.

        Parameters:
        - X: Input features (n_samples, n_features) or (n_samples, n_steps, n_features).
        - y: Target values used by the metric function to evaluate predictions.
        - max_combinations: Maximum number of combinations to process at once
        - verbose: Whether to display progress bars

        Returns:
        - Shapley values array or dictionary
        """
        # Check if data is time-series (3D) or regular tabular (2D)
        if X.ndim == 3:
            n_samples, n_steps, n_features = X.shape
            is_timeseries = True
        elif X.ndim == 2:
            n_samples, n_features = X.shape
            is_timeseries = False
        else:
            raise ValueError(
                "Input data X must be either 2D (tabular) or 3D (time-series)"
            )

        # Standardize y shape
        if isinstance(y, pd.Series):
            y = y.to_numpy()
        if y.ndim == 1:
            y = y.reshape(-1, 1)  # (n_samples,) -> (n_samples, 1)
        elif y.ndim == 3:
            # Handle multi-step predictions: (n_samples, n_steps, n_targets) -> (n_samples, n_steps * n_targets)
            original_shape = y.shape
            y = y.reshape(y.shape[0], -1)

        n_pred_dims = y.shape[1]

        # Ensure collaborator map covers all features
        if len(self.collaborator_map) != n_features or any(
            i not in self.collaborator_map for i in range(n_features)
        ):
            raise ValueError(
                f"collaborator_map must contain entries for all features from 0 to {n_features-1}."
            )

        # Initialize shapley values array
        shapley_values = np.zeros((n_samples, n_pred_dims, n_features))

        feature_iterator = (
            tqdm(range(n_features), desc="Explaining Features")
            if verbose
            else range(n_features)
        )

        # Process each feature separately
        for feature_idx in feature_iterator:
            # Generate coalition masks and weights for this feature
            all_masks, weights, num_coalitions_per_pair = (
                self._generate_coalitions_for_feature(feature_idx, n_features)
            )

            # Check if number of coalitions exceeds max_combinations
            use_iterator = (all_masks.shape[0] * n_samples) > max_combinations

            if use_iterator:
                # Process using iterator approach
                all_predictions = []
                batch_size = max(1, max_combinations // all_masks.shape[0])

                data_iterator = self._generate_masked_data_iterator(
                    X, feature_idx, all_masks, batch_size
                )
                for masked_batch in data_iterator:
                    batch_predictions = self.model.predict(masked_batch)
                    if batch_predictions.ndim == 1:
                        batch_predictions = batch_predictions.reshape(-1, 1)
                    all_predictions.append(batch_predictions)

                predictions = np.concatenate(all_predictions, axis=0)
            else:
                # Process all data at once
                masked_data = self._generate_masked_data_for_feature(
                    X,
                    all_masks,
                    (
                        self.mask_value
                        if self.mask_value is not None
                        else (
                            np.mean(X, axis=(0, 1))
                            if is_timeseries
                            else np.mean(X, axis=0)
                        )
                    ),
                )
                predictions = self.model.predict(masked_data)
                if predictions.ndim == 1:
                    predictions = predictions.reshape(-1, 1)

            # Standardize predictions shape if needed
            if predictions.ndim == 3:
                predictions = predictions.reshape(predictions.shape[0], -1)

            # For proper Shapley calculation:
            # 1. Evaluate the metric for each coalition
            # 2. Calculate the marginal contribution as difference in metric values

            # Pre-broadcast targets to align with all coalition predictions
            n_total_coalitions = all_masks.shape[0]
            half_idx = all_masks.shape[0] // 2  # Split between OFF and ON coalitions

            # Calculate metric values for all coalition predictions
            if self.is_global_metric:
                # For global metrics, compute metric for each coalition separately
                metric_values = []
                for coalition_idx in range(n_total_coalitions):
                    start_idx = coalition_idx * n_samples
                    end_idx = (coalition_idx + 1) * n_samples
                    coalition_preds = predictions[start_idx:end_idx]
                    # Use original y, not broadcasted
                    metric_val = self.metric(y, coalition_preds)
                    # Store single global value for this coalition
                    metric_values.append(metric_val)
                # Reshape to (1, n_total_coalitions, 1) then broadcast to (n_samples, n_total_coalitions, 1)
                metric_values = np.array(metric_values).reshape(
                    1, n_total_coalitions, 1
                )
                metric_values_reshaped = np.broadcast_to(
                    metric_values, (n_samples, n_total_coalitions, 1)
                )
            else:
                # Broadcast y to match shape of predictions for all coalitions
                targets_broadcasted = self.target_broadcast(y, n_total_coalitions)

                # Calculate metric values for all coalition predictions
                metric_values = self.metric(targets_broadcasted, predictions)

                # Reshape metric values to (n_samples, n_total_coalitions)
                if metric_values.ndim == 1:
                    metric_values = metric_values.reshape(-1, 1)

                # Reshape to separate samples and coalitions
                metric_values_reshaped = metric_values.reshape(
                    n_samples, n_total_coalitions, -1
                )

            # Separate metric values for coalitions with feature i OFF and ON
            metric_off = metric_values_reshaped[:, :half_idx, :]
            metric_on = metric_values_reshaped[:, half_idx:, :]

            # Calculate marginal contributions (metric_on - metric_off)
            marginal_contributions = metric_on - metric_off

            # Weight the marginal contributions
            weights_reshaped = weights.reshape(1, -1, 1)
            weighted_contributions = marginal_contributions * weights_reshaped

            # Sum contributions for feature across all relevant coalition pairs
            feature_shap_values = np.sum(weighted_contributions, axis=1)

            # Handle multi-output or multi-step predictions
            for dim in range(n_pred_dims):
                dim_idx = min(dim, feature_shap_values.shape[1] - 1)
                shapley_values[:, dim, feature_idx] = feature_shap_values[:, dim_idx]

        # Format output based on dimensions
        if "original_shape" in locals():
            shapley_values = shapley_values.reshape(
                n_samples, original_shape[1], original_shape[2], n_features
            )

        # Format output
        return self.format_shapley_output(shapley_values)

    def _generate_masked_data_for_feature(self, data, masks, mask_value):
        """
        Generates masked data arrays based on the provided masks for a specific feature's coalitions.

        Parameters:
        - data: Original input data (n_samples, n_features) or (n_samples, n_steps, n_features).
        - masks: Binary masks for the coalitions (n_coalitions, n_features).
        - mask_value: Value(s) to use for masking.

        Returns:
        - masked_data: Data with masks applied (n_samples * n_coalitions, n_features)
                       or (n_samples * n_coalitions, n_steps, n_features).
        """
        is_timeseries = len(data.shape) == 3
        n_samples = data.shape[0]
        n_coalitions = masks.shape[0]
        n_features = data.shape[2] if is_timeseries else data.shape[1]

        # Ensure mask_value is properly shaped
        if mask_value is None:
            if is_timeseries:
                mask_value = np.mean(data, axis=(0, 1))
            else:
                mask_value = np.mean(data, axis=0)
        elif np.isscalar(mask_value):
            mask_value = np.full(n_features, mask_value)

        if is_timeseries:
            # data: (n_samples, n_steps, n_features)
            n_steps = data.shape[1]
            masks_reshaped = masks.reshape(
                n_coalitions, 1, -1
            )  # (n_coalitions, 1, n_features)

            # Repeat each sample n_coalitions times
            data_expanded = np.repeat(
                data, n_coalitions, axis=0
            )  # (n_samples * n_coalitions, n_steps, n_features)

            # Tile masks for each sample and across time steps
            masks_expanded = np.tile(
                masks_reshaped, (n_samples, n_steps, 1)
            )  # (n_samples * n_coalitions, n_steps, n_features)

            # Expand mask_value
            mask_values_expanded = np.tile(
                mask_value, (data_expanded.shape[0], n_steps, 1)
            )  # (n_samples * n_coalitions, n_steps, n_features)

            # Apply mask
            masked_data = data_expanded * masks_expanded + mask_values_expanded * (
                1 - masks_expanded
            )
        else:
            # data: (n_samples, n_features)
            # Repeat each sample n_coalitions times
            data_expanded = np.repeat(
                data, n_coalitions, axis=0
            )  # (n_samples * n_coalitions, n_features)

            # Tile masks for each sample
            masks_expanded = np.tile(
                masks, (n_samples, 1)
            )  # (n_samples * n_coalitions, n_features)

            # Expand mask_value
            mask_values_expanded = np.tile(
                mask_value, (data_expanded.shape[0], 1)
            )  # (n_samples * n_coalitions, n_features)

            # Apply mask
            masked_data = data_expanded * masks_expanded + mask_values_expanded * (
                1 - masks_expanded
            )

        # Preserve pandas DataFrame type if applicable
        if isinstance(data, pd.DataFrame):
            masked_data = pd.DataFrame(masked_data, columns=data.columns)

        return masked_data

    def explain(self, X, y, max_combinations=1024, verbose=True):
        """
        Generate explanations using Shapley values based on feature collaborators.

        Parameters:
        - X: Input features (n_samples, n_features) or (n_samples, n_steps, n_features).
        - y: Target values used by the metric function to evaluate predictions.
        - max_combinations: Maximum number of combinations to process at once
        - verbose: Whether to display progress bars

        Returns:
        - Shapley values array or dictionary
        """
        # Convert DataFrame to numpy if needed
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns
            X = X.to_numpy()
        if isinstance(y, pd.Series):
            y = y.to_numpy()

        # Ensure X has proper dimensions
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim not in [2, 3]:
            raise ValueError(
                "Input data X must be either 2D (tabular) or 3D (time-series)"
            )

        return self.calculate_shapley_values(X, y, max_combinations, verbose)

    def calculate_cis_values(
        self, X, y, characteristic_func: Optional[Callable] = None, verbose=True
    ):
        """
        Calculate CIS (Core-Imbalance-Surplus) values for features.

        CIS values provide a faster alternative to Shapley values by distributing
        the surplus equally among all features after accounting for individual contributions.

        Parameters:
        - X: Input features (n_samples, n_features)
        - y: Target values
        - characteristic_func: Optional custom characteristic function
        - verbose: Whether to display progress

        Returns:
        - CIS values array or dictionary
        """
        if X.ndim != 2:
            raise ValueError("CIS calculation currently supports only 2D tabular data")

        n_samples, n_features = X.shape

        # Default characteristic function: model performance on coalition
        if characteristic_func is None:

            def characteristic_func(coalition_mask):
                """Default: Use model performance on coalition as characteristic value"""
                if coalition_mask.sum() == 0:
                    # Empty coalition - use baseline
                    if self.mask_value is None:
                        mask_val = np.mean(X, axis=0)
                    else:
                        mask_val = (
                            self.mask_value
                            if not np.isscalar(self.mask_value)
                            else np.full(n_features, self.mask_value)
                        )
                    masked_X = np.tile(mask_val, (n_samples, 1))
                else:
                    # Apply mask to data
                    if self.mask_value is None:
                        mask_val = np.mean(X, axis=0)
                    else:
                        mask_val = (
                            self.mask_value
                            if not np.isscalar(self.mask_value)
                            else np.full(n_features, self.mask_value)
                        )

                    mask_expanded = coalition_mask.reshape(1, -1)
                    mask_val_expanded = mask_val.reshape(1, -1)
                    masked_X = X * mask_expanded + mask_val_expanded * (
                        1 - mask_expanded
                    )

                predictions = self.model.predict(masked_X)
                if predictions.ndim == 1:
                    predictions = predictions.reshape(-1, 1)

                if self.is_global_metric:
                    return self.metric(y, predictions)
                else:
                    metric_vals = self.metric(y, predictions)
                    return np.mean(metric_vals)

        else:
            characteristic_func = characteristic_func

        # Calculate grand coalition value (all features)
        grand_coalition_mask = np.ones(n_features)
        grand_coalition_value = characteristic_func(grand_coalition_mask)

        # Calculate individual values for each feature
        individual_values = {}
        feature_iterator = (
            tqdm(range(n_features), desc="Computing individual values")
            if verbose
            else range(n_features)
        )

        for feature_idx in feature_iterator:
            individual_mask = np.zeros(n_features)
            individual_mask[feature_idx] = 1
            individual_values[feature_idx] = characteristic_func(individual_mask)

        # Calculate total individual value
        total_individual_value = sum(individual_values.values())

        # Calculate surplus and equal share
        surplus = grand_coalition_value - total_individual_value
        equal_share = surplus / n_features if n_features > 0 else 0

        # Calculate CIS values
        cis_values = np.zeros((n_samples, n_features))
        for feature_idx in range(n_features):
            cis_values[:, feature_idx] = individual_values[feature_idx] + equal_share

        # Format output
        if self.feature_names is not None:
            return pd.DataFrame(cis_values, columns=self.feature_names)
        return cis_values

    @staticmethod
    def get_feature_rank(X, y, method="pearsonr"):
        """
        Get feature ranking based on correlation with target.

        Parameters:
        - X: Feature matrix (DataFrame or array)
        - y: Target values
        - method: Correlation method ('pearsonr', 'kendalltau', 'spearmanr', 'cosine')

        Returns:
        - Ordered list of feature indices by importance
        """
        method_map = {
            "pearsonr": pearsonr,
            "kendalltau": kendalltau,
            "spearmanr": spearmanr,
            "cosine": lambda x, y: 1
            - cosine(x, y),  # Convert distance to similarity (returns single value)
            "mutual_info": None,  # Will handle separately
        }

        if method not in method_map:
            raise ValueError(f"Method {method} not supported")

        # Handle mutual information separately
        if method == "mutual_info":
            from sklearn.feature_selection import (
                mutual_info_classif,
                mutual_info_regression,
            )

            # Check if target is binary/discrete
            is_classification = len(np.unique(y)) < 10

            if isinstance(X, pd.DataFrame):
                X_array = X.to_numpy()
            else:
                X_array = X

            # Calculate MI scores for all features
            if is_classification:
                mi_scores = mutual_info_classif(X_array, y.ravel() if y.ndim > 1 else y)
            else:
                mi_scores = mutual_info_regression(
                    X_array, y.ravel() if y.ndim > 1 else y
                )

            # Return indices sorted by MI score (highest first)
            return np.argsort(mi_scores)[::-1].tolist()

        correlation_func = method_map[method]
        # For statistical tests, use p-value (reverse=True means higher p-value = less significant)
        # For cosine, use similarity value directly (reverse=False means higher similarity = better)
        use_pvalue = method in ["pearsonr", "kendalltau", "spearmanr"]

        values = {}
        if isinstance(X, pd.DataFrame):
            for col in X.columns:
                if use_pvalue:
                    # Use p-value for statistical tests (second element of tuple)
                    values[col] = correlation_func(X[col], y)[1]
                else:
                    # Use similarity value for cosine
                    result = correlation_func(X[col], y)
                    values[col] = result if np.isscalar(result) else result[0]
            # For p-values: higher value = less correlated (sort descending to process first)
            # For cosine: higher value = more similar (sort ascending to process less important first)
            values_rank = sorted(values, key=values.get, reverse=use_pvalue)
            # Convert to indices
            return [X.columns.get_loc(col) for col in values_rank]
        else:
            # Handle numpy arrays
            n_features = X.shape[1]
            for i in range(n_features):
                if use_pvalue:
                    values[i] = correlation_func(X[:, i], y)[1]
                else:
                    result = correlation_func(X[:, i], y)
                    values[i] = result if np.isscalar(result) else result[0]
            return sorted(values, key=values.get, reverse=use_pvalue)

    @staticmethod
    def construct_graph_by_rank_deletion(
        X,
        y,
        density_ratio=None,
        correlation_method="pearsonr",
        similarity_method="pearsonr",
        feature_ranges=None,
        use_mixed_similarity=False,
        use_target_aware=False,
        enforce_cross_type_edges=False,
    ):
        """
        Construct a feature collaboration graph by selectively removing edges based on feature ranking.

        Parameters:
        - X: Feature matrix
        - y: Target values
        - density_ratio: Target edge density ratio (0 to 1). If None, uses 1.5x minimum ratio
        - correlation_method: Method for feature ranking
        - similarity_method: Method for edge weight calculation
        - feature_ranges: Dict with 'num', 'cat', 'bin' keys for feature type ranges
        - use_mixed_similarity: If True, use appropriate similarity for each feature type
        - use_target_aware: If True, use target-aware similarity for binary classification
        - enforce_cross_type_edges: If True, always keep edges between different feature types

        Returns:
        - NetworkX graph with weighted edges
        """
        if isinstance(X, pd.DataFrame):
            features = X.columns.tolist()
            X_array = X.to_numpy()
        else:
            n_features = X.shape[1]
            features = list(range(n_features))
            X_array = X

        n_features = len(features)

        # Use target-aware similarity for binary classification
        if use_target_aware and len(np.unique(y)) == 2:
            from sklearn.feature_selection import mutual_info_classif
            from sklearn.metrics import matthews_corrcoef

            # Get feature importance using mutual information with target
            mi_scores = mutual_info_classif(X_array, y.ravel() if y.ndim > 1 else y)
            feature_rank_indices = np.argsort(mi_scores)[::-1]
            feature_rank = [features[i] for i in feature_rank_indices]

            # Calculate similarity based on how similarly features predict the target
            similarity_matrix = np.zeros((n_features, n_features))

            for i in range(n_features):
                for j in range(i + 1, n_features):
                    # Method 1: Correlation of feature values for same-class samples
                    # This captures if features behave similarly within each class
                    sim = 0
                    for class_val in np.unique(y):
                        mask = (
                            (y == class_val).ravel() if y.ndim > 1 else (y == class_val)
                        )
                        if np.sum(mask) > 1:
                            X_class = X_array[mask]
                            # Use appropriate correlation for feature types
                            try:
                                if feature_ranges and use_mixed_similarity:
                                    # Determine feature types
                                    type_i = "num"
                                    type_j = "num"
                                    if (
                                        "cat" in feature_ranges
                                        and feature_ranges["cat"][0]
                                        <= i
                                        < feature_ranges["cat"][1]
                                    ):
                                        type_i = "cat"
                                    elif (
                                        "bin" in feature_ranges
                                        and feature_ranges["bin"][0]
                                        <= i
                                        < feature_ranges["bin"][1]
                                    ):
                                        type_i = "bin"
                                    if (
                                        "cat" in feature_ranges
                                        and feature_ranges["cat"][0]
                                        <= j
                                        < feature_ranges["cat"][1]
                                    ):
                                        type_j = "cat"
                                    elif (
                                        "bin" in feature_ranges
                                        and feature_ranges["bin"][0]
                                        <= j
                                        < feature_ranges["bin"][1]
                                    ):
                                        type_j = "bin"

                                    if type_i == "num" and type_j == "num":
                                        from scipy.stats import pearsonr

                                        corr, _ = pearsonr(X_class[:, i], X_class[:, j])
                                        sim += abs(corr) * (np.sum(mask) / len(y))
                                    else:
                                        # For categorical/binary, use normalized mutual information
                                        from sklearn.metrics import (
                                            normalized_mutual_info_score,
                                        )

                                        sim += normalized_mutual_info_score(
                                            X_class[:, i], X_class[:, j]
                                        ) * (np.sum(mask) / len(y))
                                else:
                                    # Default: use correlation
                                    from scipy.stats import pearsonr

                                    corr, _ = pearsonr(X_class[:, i], X_class[:, j])
                                    sim += abs(corr) * (np.sum(mask) / len(y))
                            except:
                                sim += 0

                    similarity_matrix[i, j] = sim
                    similarity_matrix[j, i] = sim
        # Use mixed similarity if requested
        elif use_mixed_similarity:
            from .feature_similarity import (
                calculate_mixed_similarity_matrix,
                get_feature_ranking_mixed,
            )

            # Get feature ranking using mixed methods
            feature_rank_indices = get_feature_ranking_mixed(
                X, y, feature_ranges=feature_ranges
            )
            feature_rank = [features[i] for i in feature_rank_indices]

            # Calculate similarity matrix using mixed methods
            similarity_matrix, _ = calculate_mixed_similarity_matrix(
                X, feature_ranges=feature_ranges
            )
        else:
            # Get feature ranking
            feature_rank_indices = SamplerExplainer.get_feature_rank(
                X, y, correlation_method
            )
            feature_rank = [features[i] for i in feature_rank_indices]

            # Calculate similarity matrix for edge weights
            similarity_matrix = np.zeros((n_features, n_features))

            if similarity_method == "mutual_info":
                # Use normalized mutual information for feature-to-feature similarity
                from sklearn.metrics import normalized_mutual_info_score

                for i in range(n_features):
                    for j in range(i + 1, n_features):
                        nmi = normalized_mutual_info_score(X_array[:, i], X_array[:, j])
                        similarity_matrix[i, j] = nmi
                        similarity_matrix[j, i] = nmi
            else:
                for i in range(n_features):
                    for j in range(i + 1, n_features):
                        if similarity_method in ["pearsonr", "kendalltau", "spearmanr"]:
                            corr, _ = eval(similarity_method)(
                                X_array[:, i], X_array[:, j]
                            )
                            similarity_matrix[i, j] = abs(corr)
                            similarity_matrix[j, i] = abs(corr)
                        elif similarity_method == "cosine":
                            sim = 1 - cosine(X_array[:, i], X_array[:, j])
                            similarity_matrix[i, j] = abs(sim)
                            similarity_matrix[j, i] = abs(sim)

        # Helper function to determine feature type
        def get_feature_type(idx):
            if feature_ranges:
                if (
                    "num" in feature_ranges
                    and feature_ranges["num"][0] <= idx < feature_ranges["num"][1]
                ):
                    return "num"
                elif (
                    "cat" in feature_ranges
                    and feature_ranges["cat"][0] <= idx < feature_ranges["cat"][1]
                ):
                    return "cat"
                elif (
                    "bin" in feature_ranges
                    and feature_ranges["bin"][0] <= idx < feature_ranges["bin"][1]
                ):
                    return "bin"
            return "unknown"

        # Helper function to check if edge is cross-type
        def is_cross_type_edge(i, j):
            if not enforce_cross_type_edges or not feature_ranges:
                return False
            type_i = get_feature_type(i)
            type_j = get_feature_type(j)
            # Edge is cross-type if one is numerical and the other is categorical/binary
            return (type_i == "num" and type_j in ["cat", "bin"]) or (
                type_j == "num" and type_i in ["cat", "bin"]
            )

        # Create initial complete graph
        G = nx.Graph()
        edges = []
        cross_type_edges = set()

        for i in range(n_features):
            for j in range(i + 1, n_features):
                weight = similarity_matrix[i, j]
                edges.append((features[i], features[j], weight))
                # Track cross-type edges
                if is_cross_type_edge(i, j):
                    cross_type_edges.add((features[i], features[j]))
                    cross_type_edges.add(
                        (features[j], features[i])
                    )  # Add both directions

        # Sort edges by weight (descending)
        edges.sort(key=lambda x: x[2], reverse=True)
        G.add_weighted_edges_from(edges)

        # Check initial connectivity
        if not nx.is_connected(G):
            raise ValueError("Initial graph is not connected")

        # Calculate target number of edges
        max_edges = (n_features * (n_features - 1)) // 2

        # If density_ratio not specified, use 1.5x minimum ratio as default
        if density_ratio is None:
            min_ratio = (n_features - 1) / max_edges if max_edges > 0 else 0.3
            density_ratio = min(
                1.5 * min_ratio, 0.3
            )  # Cap at 0.3 for reasonable density
            logger.info(
                f"No density ratio specified. Using {density_ratio:.3f} (1.5x minimum ratio)"
            )

        target_edges = int(density_ratio * max_edges)

        # If enforcing cross-type edges, count them separately
        num_cross_type_edges = (
            len(cross_type_edges) // 2 if enforce_cross_type_edges else 0
        )
        if num_cross_type_edges > 0:
            logger.info(
                f"Enforcing {num_cross_type_edges} cross-type edges between numerical and categorical/binary features"
            )
            # Adjust target to account for protected edges
            target_edges = max(
                target_edges,
                num_cross_type_edges + min(n_features - 1, target_edges // 2),
            )

        # Minimum edges for connectivity
        min_edges = n_features - 1
        min_ratio = min_edges / max_edges if max_edges > 0 else 1.0

        # Auto-adjust if density ratio is too small
        actual_density_ratio = density_ratio
        if target_edges < min_edges:
            # Use 1.5x minimum ratio for better connectivity
            actual_density_ratio = min(1.5 * min_ratio, 1.0)
            target_edges = int(actual_density_ratio * max_edges)
            target_edges = max(target_edges, min_edges)  # Ensure at least minimum
            logger.info(
                f"Density ratio {density_ratio} is too small (minimum: {min_ratio:.3f}). Auto-adjusting to {actual_density_ratio:.3f}"
            )

        # Remove edges following feature rank while maintaining connectivity
        for node in feature_rank:
            if G.number_of_edges() <= target_edges:
                break

            # Get edges of current node sorted by weight (descending)
            node_edges = [(u, v) for u, v in G.edges(node)]
            node_edges.sort(key=lambda x: G[x[0]][x[1]]["weight"], reverse=True)

            for edge in node_edges:
                if G.number_of_edges() <= target_edges:
                    break

                # Skip cross-type edges if enforcing
                if enforce_cross_type_edges and (
                    edge in cross_type_edges or (edge[1], edge[0]) in cross_type_edges
                ):
                    continue

                # Try removing edge
                weight = G[edge[0]][edge[1]]["weight"]
                G.remove_edge(*edge)

                # Check connectivity
                if nx.is_connected(G):
                    continue  # Keep the removal
                else:
                    # Restore edge to maintain connectivity
                    G.add_edge(*edge, weight=weight)

        # Add metadata about the actual density used
        G.graph["actual_density_ratio"] = actual_density_ratio

        return G

    @staticmethod
    def graph_to_collaborator_map(G):
        """
        Convert a NetworkX graph to a collaborator map for SamplerExplainer.

        Parameters:
        - G: NetworkX graph

        Returns:
        - Dictionary mapping node/feature to list of collaborators
        """
        collaborator_map = {}

        # Handle both string and integer node labels
        nodes = list(G.nodes())

        # Check if nodes are integers or need mapping
        if all(isinstance(node, int) for node in nodes):
            # Nodes are already integers
            for node in nodes:
                neighbors = list(G.neighbors(node))
                collaborator_map[node] = [node] + neighbors
        else:
            # Create mapping from node labels to indices
            node_to_idx = {node: idx for idx, node in enumerate(nodes)}
            for node in nodes:
                neighbors = list(G.neighbors(node))
                node_idx = node_to_idx[node]
                neighbor_indices = [node_to_idx[n] for n in neighbors]
                collaborator_map[node_idx] = [node_idx] + neighbor_indices

        return collaborator_map
