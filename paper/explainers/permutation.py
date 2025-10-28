import numpy as np
from typing import Callable, Dict, Optional
from .base import BaseExplainer
from tqdm import tqdm


class PermutationExplainer(BaseExplainer):
    """
    Permutation Feature Importance explainer for time series.

    This implementation permutes each feature across the batch and measures
    the change in model performance to determine feature importance.
    """

    def __init__(
        self,
        model: Callable,
        metric: Callable,
        feature_names: list,
        n_repeats: int = 10,
        random_state: Optional[int] = None,
        is_global_metric: bool = False,
    ):
        """
        Initialize Permutation Feature Importance explainer.

        Args:
            model: Model to explain
            metric: Metric function for evaluation
            feature_names: List of feature names
            n_repeats: Number of times to permute each feature
            random_state: Random seed for reproducibility
            is_global_metric: If True, metric returns a single scalar for the entire batch
        """
        super().__init__(model, metric, feature_names)
        self.n_repeats = n_repeats
        self.random_state = random_state
        self.is_global_metric = is_global_metric
        if random_state is not None:
            np.random.seed(random_state)

    def _permute_feature(self, X: np.ndarray, feature_idx: int) -> np.ndarray:
        """
        Permute a specific feature across the batch dimension.

        Args:
            X: Input data (batch_size, features) or (batch_size, time_steps, features)
            feature_idx: Index of feature to permute

        Returns:
            X_permuted: Data with permuted feature
        """
        X_permuted = X.copy()
        batch_size = X.shape[0]

        # Generate random permutation indices
        perm_idx = np.random.permutation(batch_size)

        # Handle both 2D (tabular) and 3D (time series) data
        if X.ndim == 2:
            # 2D tabular data: (batch_size, features)
            X_permuted[:, feature_idx] = X_permuted[perm_idx, feature_idx]
        elif X.ndim == 3:
            # 3D time series data: (batch_size, time_steps, features)
            X_permuted[:, :, feature_idx] = X_permuted[perm_idx, :, feature_idx]
        else:
            raise ValueError(f"Expected 2D or 3D array, got {X.ndim}D")

        return X_permuted

    def explain(
        self, X: np.ndarray, y: np.ndarray, verbose: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        Calculate permutation feature importance.

        Args:
            X: Input data (batch_size, features) or (batch_size, time_steps, features)
            y: True labels
            verbose: Whether to show progress

        Returns:
            feature_importance: Dictionary mapping feature names to importance scores
        """
        # Detect if this is time series data
        is_timeseries = X.ndim == 3
        batch_size = X.shape[0]
        if is_timeseries:
            _, _, n_features_data = X.shape
            # Use output timesteps from y for proper reshaping
            n_timesteps = y.shape[1] if y.ndim >= 2 else 1
        else:
            # 2D tabular data
            n_features_data = X.shape[1]
            n_timesteps = 1

        # Get baseline performance
        y_pred_baseline = self.model.predict(X)

        # Ensure y_pred has same shape as y for metrics
        if y.shape != y_pred_baseline.shape:
            # Check for flattened multi-target predictions first
            if (
                len(y_pred_baseline.shape) == 3
                and y_pred_baseline.shape[2] == 1
                and y_pred_baseline.shape[1] == y.shape[1] * y.shape[2]
            ):
                # Handle flattened multi-target predictions (32, 336, 1) -> (32, 24, 14)
                y_pred_baseline = np.squeeze(
                    y_pred_baseline, axis=-1
                )  # Remove last dimension
                batch_size = y_pred_baseline.shape[0]
                time_steps = y.shape[1]
                n_features = y.shape[2]
                y_pred_baseline = y_pred_baseline.reshape(
                    batch_size, time_steps, n_features
                )
            elif len(y_pred_baseline.shape) == len(y.shape) - 1:
                # Add missing dimension (e.g., (32, 24) -> (32, 24, 1))
                y_pred_baseline = np.expand_dims(y_pred_baseline, axis=-1)
            elif len(y_pred_baseline.shape) == len(y.shape) + 1:
                # Remove extra dimension only if it has size 1
                if y_pred_baseline.shape[-1] == 1:
                    y_pred_baseline = np.squeeze(y_pred_baseline, axis=-1)

        baseline_score = self.metric(y, y_pred_baseline)

        # Handle global metrics differently
        if self.is_global_metric:
            # Global metric returns a single scalar value
            if not np.isscalar(baseline_score):
                baseline_score = float(baseline_score)
        # Handle regular tabular data with multiple outputs
        elif not is_timeseries and isinstance(baseline_score, np.ndarray):
            # If baseline_score has shape (n_samples, n_outputs), average over outputs
            if baseline_score.ndim == 2 and baseline_score.shape[1] > 1:
                baseline_score = np.mean(baseline_score, axis=1)  # Shape: (n_samples,)
            elif baseline_score.ndim == 2 and baseline_score.shape[1] == 1:
                baseline_score = baseline_score.squeeze(axis=1)  # Shape: (n_samples,)
        # For time series, reshape baseline score to preserve batch dimension
        elif is_timeseries and isinstance(baseline_score, np.ndarray):
            # Check if this is a multi-target model (predicting all features)
            if y.ndim == 3 and y.shape[2] > 1:  # Multi-target case
                total_elements = batch_size * n_timesteps * y.shape[2]
                if (
                    baseline_score.ndim == 2
                    and baseline_score.shape[0] == total_elements
                ):
                    # Reshape from (batch*time*features, 1) to (batch, time, features)
                    baseline_score = baseline_score.reshape(
                        batch_size, n_timesteps, y.shape[2]
                    )
                # Average over time and features to get per-sample importance
                if baseline_score.ndim == 3:
                    baseline_score = np.mean(
                        baseline_score, axis=(1, 2)
                    )  # Shape: (batch,)
            else:  # Single target case
                if (
                    baseline_score.ndim == 2
                    and baseline_score.shape[0] == batch_size * n_timesteps
                ):
                    # Reshape from (batch*time, 1) to (batch, time)
                    baseline_score = baseline_score.reshape(batch_size, n_timesteps)
                elif baseline_score.ndim == 3 and baseline_score.shape[2] == 1:
                    # Shape is (batch, time, 1) - squeeze last dimension
                    baseline_score = np.squeeze(
                        baseline_score, axis=2
                    )  # Shape: (batch, time)
                # Keep per-sample scores by averaging over time
                if baseline_score.ndim == 2 and baseline_score.shape[0] == batch_size:
                    baseline_score = np.mean(baseline_score, axis=1)  # Shape: (batch,)

        if verbose:
            if isinstance(baseline_score, np.ndarray):
                print(
                    f"Baseline score shape: {baseline_score.shape}, mean: {np.mean(baseline_score):.4f}"
                )
            else:
                print(f"Baseline score: {baseline_score:.4f}")

        # Calculate importance for each feature
        feature_importance = {}
        n_features = len(self.feature_names)

        # Create progress bar if verbose
        iterator = (
            tqdm(range(n_features), desc="Computing permutation importance")
            if verbose
            else range(n_features)
        )

        for feature_idx in iterator:
            feature_name = self.feature_names[feature_idx]
            scores = []

            # Repeat permutation n_repeats times
            for _ in range(self.n_repeats):
                # Permute feature
                X_permuted = self._permute_feature(X, feature_idx)

                # Get predictions with permuted feature
                y_pred_permuted = self.model.predict(X_permuted)

                # Ensure y_pred has same shape as y for metrics
                if y.shape != y_pred_permuted.shape:
                    # Check for flattened multi-target predictions first
                    if (
                        len(y_pred_permuted.shape) == 3
                        and y_pred_permuted.shape[2] == 1
                        and y_pred_permuted.shape[1] == y.shape[1] * y.shape[2]
                    ):
                        # Handle flattened multi-target predictions (32, 336, 1) -> (32, 24, 14)
                        y_pred_permuted = np.squeeze(
                            y_pred_permuted, axis=-1
                        )  # Remove last dimension
                        batch_size = y_pred_permuted.shape[0]
                        time_steps = y.shape[1]
                        n_features = y.shape[2]
                        y_pred_permuted = y_pred_permuted.reshape(
                            batch_size, time_steps, n_features
                        )
                    elif len(y_pred_permuted.shape) == len(y.shape) - 1:
                        # Add missing dimension (e.g., (32, 24) -> (32, 24, 1))
                        y_pred_permuted = np.expand_dims(y_pred_permuted, axis=-1)
                    elif len(y_pred_permuted.shape) == len(y.shape) + 1:
                        # Remove extra dimension only if it has size 1
                        if y_pred_permuted.shape[-1] == 1:
                            y_pred_permuted = np.squeeze(y_pred_permuted, axis=-1)

                # Calculate score with permuted feature
                permuted_score = self.metric(y, y_pred_permuted)

                # Handle global metrics
                if self.is_global_metric:
                    # Global metric returns a single scalar value
                    if not np.isscalar(permuted_score):
                        permuted_score = float(permuted_score)
                # Handle regular tabular data with multiple outputs
                elif not is_timeseries and isinstance(permuted_score, np.ndarray):
                    # If permuted_score has shape (n_samples, n_outputs), average over outputs
                    if permuted_score.ndim == 2 and permuted_score.shape[1] > 1:
                        permuted_score = np.mean(
                            permuted_score, axis=1
                        )  # Shape: (n_samples,)
                    elif permuted_score.ndim == 2 and permuted_score.shape[1] == 1:
                        permuted_score = permuted_score.squeeze(
                            axis=1
                        )  # Shape: (n_samples,)
                # For time series, reshape importance to preserve batch dimension
                elif is_timeseries and isinstance(permuted_score, np.ndarray):
                    # Check if this is a multi-target model (predicting all features)
                    if y.ndim == 3 and y.shape[2] > 1:  # Multi-target case
                        total_elements = batch_size * n_timesteps * y.shape[2]
                        if (
                            permuted_score.ndim == 2
                            and permuted_score.shape[0] == total_elements
                        ):
                            # Reshape from (batch*time*features, 1) to (batch, time, features)
                            permuted_score = permuted_score.reshape(
                                batch_size, n_timesteps, y.shape[2]
                            )
                        # Average over time and features to get per-sample importance
                        if permuted_score.ndim == 3:
                            permuted_score = np.mean(
                                permuted_score, axis=(1, 2)
                            )  # Shape: (batch,)
                    else:  # Single target case
                        if (
                            permuted_score.ndim == 2
                            and permuted_score.shape[0] == batch_size * n_timesteps
                        ):
                            # Reshape from (batch*time, 1) to (batch, time)
                            permuted_score = permuted_score.reshape(
                                batch_size, n_timesteps
                            )
                        elif permuted_score.ndim == 3 and permuted_score.shape[2] == 1:
                            # Shape is (batch, time, 1) - squeeze last dimension
                            permuted_score = np.squeeze(
                                permuted_score, axis=2
                            )  # Shape: (batch, time)
                        # Keep per-sample scores by averaging over time
                        if (
                            permuted_score.ndim == 2
                            and permuted_score.shape[0] == batch_size
                        ):
                            permuted_score = np.mean(
                                permuted_score, axis=1
                            )  # Shape: (batch,)

                # Calculate importance as decrease in performance
                if self.is_global_metric:
                    # For global metrics, importance is a single scalar
                    importance = baseline_score - permuted_score
                else:
                    # For per-sample metrics, importance is per sample
                    importance = baseline_score - permuted_score

                scores.append(importance)

            # Store importance scores - maintain time dimension if present
            scores_array = np.array(
                scores
            )  # Shape: (n_repeats, ...) where ... can be time steps

            # Average across repeats but preserve other dimensions
            if scores_array.ndim == 1:
                # All scores are scalars - just take the mean
                feature_importance[feature_name] = np.mean(scores_array)
            else:
                # Time series or other multi-dimensional case - average across repeats (axis 0)
                feature_importance[feature_name] = np.mean(scores_array, axis=0)

            if verbose and not isinstance(iterator, tqdm):
                mean_importance = np.mean(scores)
                std_importance = np.std(scores)
                print(f"{feature_name}: {mean_importance:.4f} ± {std_importance:.4f}")

        # Convert dictionary to array format for format_shapley_output
        if is_timeseries:
            # For time series, stack features in the last dimension
            # First, find the shape of importance values
            first_feature = list(feature_importance.values())[0]
            if isinstance(first_feature, np.ndarray):
                # Multi-dimensional importance (e.g., per timestep)
                importance_shape = first_feature.shape
                shapley_values = np.zeros(importance_shape + (len(self.feature_names),))
                for i, feature_name in enumerate(self.feature_names):
                    shapley_values[..., i] = feature_importance[feature_name]
            else:
                # Scalar importance for each feature
                shapley_values = np.array(
                    [feature_importance[fn] for fn in self.feature_names]
                )
        else:
            # For non-time series, create array with shape (n_samples, n_features)
            n_features_output = len(self.feature_names)
            # Get n_samples from the data or from the first importance value
            first_feature = list(feature_importance.values())[0]
            if isinstance(first_feature, np.ndarray):
                n_samples_output = first_feature.shape[0]
            else:
                n_samples_output = batch_size

            shapley_values = np.zeros((n_samples_output, n_features_output))
            for i, feature_name in enumerate(self.feature_names):
                importance = feature_importance[feature_name]
                if (
                    isinstance(importance, np.ndarray)
                    and importance.shape[0] == n_samples_output
                ):
                    shapley_values[:, i] = importance.flatten()
                else:
                    # Single value for all samples
                    shapley_values[:, i] = importance

        # Use the base class formatting method
        return self.format_shapley_output(shapley_values)
