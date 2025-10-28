import numpy as np
import pandas as pd
import math
from itertools import combinations
from tqdm import tqdm
from typing import Union, Dict, Optional, Iterator
from functools import lru_cache
from .base import BaseExplainer


class TimeSeriesExplainer(BaseExplainer):
    """
    A unified explainer that handles multiple data types and prediction scenarios:
    1. Time-series data with multi-step predictions
    2. Time-series data with single-step predictions
    3. Tabular data with single/multiple target variables

    Input formats supported:
    - Time-series: (batch_size, timesteps, n_features)
    - Tabular: (batch_size, n_features)

    Target formats supported:
    - Multi-step time-series: (batch_size, n_pred_steps, n_targets)
    - Single-step time-series: (batch_size, n_targets)
    - Single target: (batch_size,)
    """

    def __init__(self, model, metric, feature_names=None, is_global_metric=False):
        """Initialize with optional global metric flag."""
        super().__init__(model, metric, feature_names)
        self.is_global_metric = is_global_metric

    def calculate_shapley_values(
        self,
        masked_data: Union[np.ndarray, Iterator],
        targets: np.ndarray,
        n_features: int,
        verbose: bool = True,
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """
        Calculate Shapley values for all supported data types.

        Parameters:
        ----------
        masked_data : Union[np.ndarray, Iterator]
            Either the fully masked data for all coalitions or an iterator that yields batches
            For tabular: (n_coalitions * batch_size, n_features)
            For time-series: (n_coalitions * batch_size, timesteps, n_features)

        targets : np.ndarray
            Target values in various formats:
            - Single target: (batch_size,)
            - Multiple targets: (batch_size, n_targets)
            - Time-series targets: (batch_size, n_pred_steps, n_targets)

        n_features : int
            Number of input features

        verbose : bool, default=True
            If True, displays progress bars during computation

        Returns:
        --------
        Union[np.ndarray, Dict[str, np.ndarray]]
            Shapley values with shape depending on input:
            - Tabular, single target: (batch_size, n_features)
            - Tabular, multiple targets: (batch_size, n_targets, n_features)
            - Time-series: (batch_size, n_pred_steps, n_features)

            If feature_names is provided, returns a dictionary mapping feature
            names to their respective Shapley values.
        """
        if isinstance(targets, pd.Series):
            targets = targets.to_numpy()

        # Standardize target shape
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)  # (batch_size,) -> (batch_size, 1)
        elif targets.ndim == 3:
            # Handle multi-target time-series predictions:
            # (batch_size, n_pred_steps, n_targets) -> (batch_size, n_pred_steps * n_targets)
            original_shape = targets.shape
            targets = targets.reshape(targets.shape[0], -1)

        n_samples = len(targets)
        n_pred_dims = targets.shape[
            1
        ]  # This could be n_targets or n_pred_steps * n_targets
        coalitions_per_sample = 2**n_features

        # Initialize Shapley values array
        shapley_values = np.zeros((n_samples, n_pred_dims, n_features))

        # Calculate factorials once
        factorials = [math.factorial(i) for i in range(n_features + 1)]

        # Precompute bit weights for index conversion.
        # The weight for feature i is 2**(n_features - i - 1), matching the bit order.
        weights = tuple(2 ** (n_features - i - 1) for i in range(n_features))
        shapley_weights = [
            (factorials[s] * factorials[n_features - s - 1]) / factorials[n_features]
            for s in range(n_features)
        ]

        # Cache for subset index conversion using bit arithmetic.
        @lru_cache(maxsize=None)
        def subset_to_index(subset: tuple) -> int:
            """Convert a subset (tuple of indices) to its integer index using bit arithmetic."""
            return sum(weights[j] for j in subset)

        # Precompute "other indices" for each feature to avoid recomputing lists in inner loops.
        others = {
            i: tuple(j for j in range(n_features) if j != i) for i in range(n_features)
        }

        # Get predictions
        is_iterator = hasattr(masked_data, "__next__")
        if is_iterator:
            # Process batches of coalitions
            all_coalition_predictions = []
            for batch in tqdm(
                masked_data, desc="Processing coalition batches", disable=not verbose
            ):
                batch_predictions = self.model.predict(batch)
                all_coalition_predictions.append(batch_predictions)
            predictions = np.concatenate(all_coalition_predictions, axis=0)
        else:
            predictions = self.model.predict(masked_data)

        # Standardize predictions shape
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)
        elif predictions.ndim == 3:
            predictions = predictions.reshape(predictions.shape[0], -1)
        if predictions.ndim != 2:
            raise ValueError("Predictions should be a 2D array after reshaping")

        # Pre-broadcast targets to align with all coalition predictions.
        # This results in an array of shape (coalitions_per_sample * n_samples, n_pred_dims)
        targets_broadcasted = self.target_broadcast(targets, coalitions_per_sample)

        # Compute metric values for all coalition predictions in a single vectorized call.
        # This assumes that self.metric is implemented to handle batched inputs.
        if self.is_global_metric:
            # For global metrics, compute metric for each coalition separately
            n_coalitions_total = predictions.shape[0] // n_samples
            metric_values = []
            for i in range(n_coalitions_total):
                start_idx = i * n_samples
                end_idx = (i + 1) * n_samples
                coalition_targets = targets if targets.ndim <= 2 else targets
                coalition_preds = predictions[start_idx:end_idx]
                metric_val = self.metric(coalition_targets, coalition_preds)
                # Repeat the global metric value for each sample in the coalition
                metric_values.extend([metric_val] * n_samples)
            metric_values = np.array(metric_values).reshape(-1, 1)
        else:
            metric_values = self.metric(targets_broadcasted, predictions)

        feature_contribution_maps = {}
        for feature_idx in range(n_features):
            # Create a map from subset size to list of (subset_idx, subset_union_idx) pairs
            size_to_pairs = {size: [] for size in range(n_features)}
            other_indices = others[feature_idx]

            for subset_size in range(n_features):
                for subset in combinations(other_indices, subset_size):
                    subset_idx = subset_to_index(subset)
                    subset_union_idx = subset_idx + weights[feature_idx]
                    size_to_pairs[subset_size].append((subset_idx, subset_union_idx))

            feature_contribution_maps[feature_idx] = size_to_pairs
        # Calculate Shapley values for each prediction dimension.
        dim_iterator = (
            tqdm(range(n_pred_dims), desc="Processing prediction dimensions")
            if (n_pred_dims != 1 and verbose)
            else range(n_pred_dims)
        )
        for dim in dim_iterator:
            feature_iterator = (
                tqdm(range(n_features), desc="Processing features")
                if ((n_pred_dims == 1) and verbose)
                else range(n_features)
            )
            for feature_idx in feature_iterator:
                shapley_value = np.zeros(n_samples)

                for subset_size in range(n_features):
                    # Calculate weight once per subset size
                    weight = shapley_weights[subset_size]

                    # Get all pairs for this subset size
                    pairs = feature_contribution_maps[feature_idx][subset_size]
                    if not pairs:
                        continue

                    # Create arrays for vectorized operations
                    subset_indices = np.array([p[0] for p in pairs])
                    union_indices = np.array([p[1] for p in pairs])

                    # Calculate all contributions in one go
                    # Create index arrays for advanced indexing
                    sample_indices = (
                        np.arange(n_samples)[:, None] * coalitions_per_sample
                        + subset_indices
                    )
                    union_sample_indices = (
                        np.arange(n_samples)[:, None] * coalitions_per_sample
                        + union_indices
                    )

                    # Get all values at once using advanced indexing
                    v_s_all = metric_values.reshape(-1, n_pred_dims)[
                        sample_indices, dim
                    ]
                    v_s_union_all = metric_values.reshape(-1, n_pred_dims)[
                        union_sample_indices, dim
                    ]

                    # Sum all contributions with appropriate weight
                    shapley_value += np.sum((v_s_union_all - v_s_all) * weight, axis=1)

                shapley_values[:, dim, feature_idx] = shapley_value

        # Reshape back to original target dimensions if needed.
        if "original_shape" in locals():
            shapley_values = shapley_values.reshape(
                n_samples, original_shape[1], original_shape[2], n_features
            )

        # Format output
        return self.format_shapley_output(shapley_values)

    def explain(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        max_combinations: int = 1024,
        verbose: bool = True,
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """
        Generate explanations for all supported data types.

        Parameters:
        ----------
        X : Union[np.ndarray, pd.DataFrame]
            Input data in one of these formats:
            - Tabular: (batch_size, n_features)
            - Time-series: (batch_size, timesteps, n_features)

        y : Union[np.ndarray, pd.Series]
            Target values in one of these formats:
            - Single target: (batch_size,)
            - Multiple targets: (batch_size, n_targets)
            - Time-series targets: (batch_size, n_pred_steps, n_targets)

        max_combinations: int
            Maximum number of combinations to generate at once before switching to iterator

        verbose: bool
            Whether to display progress bar during computation

        Returns:
        --------
        Union[np.ndarray, Dict[str, np.ndarray]]
            Shapley values with appropriate shape based on input format.
            Returns dictionary if feature_names is provided.
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns
            X = X.to_numpy()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if len(X.shape) != 2 and len(X.shape) != 3:
            raise ValueError("Input data must be either 2D or 3D.")

        masked_data = self.generate_coalition_data(X, -1, max_combinations)
        n_features = X.shape[2] if len(X.shape) == 3 else X.shape[1]

        return self.calculate_shapley_values(masked_data, y, n_features, verbose)
