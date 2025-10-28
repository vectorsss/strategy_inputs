import numpy as np
import pandas as pd
import math
from itertools import product, combinations
from typing import Iterator, Union, List, Dict, Optional
from tqdm import tqdm


class BaseExplainer:
    """
    Base class for Shapley value-based explainers.

    This class provides common functionality for calculating Shapley values
    for model explanations, supporting both tabular and time-series data.
    """

    def __init__(self, model, metric, feature_names=None):
        """
        Initialize the BaseExplainer.

        Parameters:
        - model: Trained predictive model that implements a predict method
        - metric: Performance metric function for evaluating predictions
        - feature_names: Optional list of feature names
        """
        self.model = model
        self.metric = metric
        self.feature_names = feature_names

    def generate_coalition_data(
        self,
        data: np.ndarray,
        mask_value: Optional[Union[float, np.ndarray]] = None,
        max_combinations: int = 1024,
    ) -> Union[np.ndarray, Iterator]:
        """
        Generate coalition data for either time-series or regular tabular data.

        Parameters:
        - data: Input dataset as a NumPy array, either time-series (3D) or tabular (2D)
        - mask_value: Value to replace masked features. If None, use feature means.
        - max_combinations: Maximum number of coalition combinations to generate at once
                            before switching to an iterator approach.

        Returns:
        - masked_data: Masked data for all coalitions, or an iterator that yields batches
          if the total number of combinations exceeds max_combinations.
        """
        # Check if data is time-series (3D) or regular tabular (2D)
        if len(data.shape) == 3:
            # Time-series data (n_samples, n_steps, n_features)
            n_samples, n_steps, n_features = data.shape
            is_timeseries = True
        elif len(data.shape) == 2:
            # Tabular data (n_samples, n_features)
            n_samples, n_features = data.shape
            is_timeseries = False
        else:
            raise ValueError(
                "Input data must be either 2D (tabular) or 3D (time-series)"
            )

        # Determine mask_value for each feature
        if mask_value is None:
            mask_value = (
                np.mean(data, axis=(0, 1)) if is_timeseries else np.mean(data, axis=0)
            )
        elif np.isscalar(mask_value):
            mask_value = np.full(n_features, mask_value)

        # Calculate the total number of possible coalition combinations
        total_combinations = 2**n_features
        if total_combinations > max_combinations:
            # Use iterator approach if total_combinations is too large
            return self._coalition_data_iterator(
                data, mask_value, is_timeseries, n_features
            )

        # Full (non-iterator) approach: generate all binary masks at once
        coalitions = np.array(list(product([0, 1], repeat=n_features)), dtype=int)

        if is_timeseries:
            coalitions_reshaped = coalitions.reshape(len(coalitions), 1, n_features)
            data_expanded = np.repeat(data, len(coalitions), axis=0)
            masks_expanded = np.tile(coalitions_reshaped, (n_samples, data.shape[1], 1))
            mask_values_expanded = np.tile(
                mask_value, (data_expanded.shape[0], data.shape[1], 1)
            )
            masked_data = data_expanded * masks_expanded + mask_values_expanded * (
                1 - masks_expanded
            )
        else:
            data_expanded = np.repeat(data, len(coalitions), axis=0)
            masks_expanded = np.tile(coalitions, (n_samples, 1))
            mask_values_expanded = np.tile(mask_value, (data_expanded.shape[0], 1))
            masked_data = data_expanded * masks_expanded + mask_values_expanded * (
                1 - masks_expanded
            )

        if isinstance(data, pd.DataFrame):
            masked_data = pd.DataFrame(masked_data, columns=data.columns)

        return masked_data

    def _coalition_data_iterator(
        self, data, mask_value, is_timeseries, n_features, batch_size=1024
    ):
        """
        Create an iterator that yields batches of coalition data in the same order as the full method.

        The iterator yields data in the following order: for each sample in the input data, all masked versions
        (generated in batches) corresponding to all coalition combinations are produced in the order defined by
        itertools.product.

        Parameters:
        - data: Original input data.
        - mask_value: Value to replace masked features.
        - is_timeseries: Boolean indicating if the data is time-series.
        - n_features: Number of features.
        - batch_size: Number of coalition combinations to process in each batch for each sample.

        Yields:
        - Batches of masked data for a single sample at a time.
        """
        if is_timeseries:
            n_samples, n_steps, _ = data.shape
            # Iterate over each sample individually to maintain proper ordering
            for i in range(n_samples):
                sample = data[i : i + 1]  # shape (1, n_steps, n_features)
                coalition_generator = product([0, 1], repeat=n_features)
                while True:
                    # Collect a batch of coalition masks for the current sample
                    coalition_batch = []
                    for _ in range(batch_size):
                        try:
                            coalition_batch.append(next(coalition_generator))
                        except StopIteration:
                            break
                    if not coalition_batch:
                        break
                    coalitions = np.array(coalition_batch, dtype=int)
                    coalitions_reshaped = coalitions.reshape(
                        len(coalitions), 1, n_features
                    )
                    # Repeat the sample for each coalition in the current batch
                    sample_expanded = np.repeat(sample, len(coalitions), axis=0)
                    # Tile the mask_value to match the sample shape per coalition
                    mask_values_expanded = np.tile(
                        mask_value, (len(coalitions), n_steps, 1)
                    )
                    # Tile coalitions along the time dimension
                    masks_expanded = np.tile(coalitions_reshaped, (1, n_steps, 1))
                    masked_data = (
                        sample_expanded * masks_expanded
                        + mask_values_expanded * (1 - masks_expanded)
                    )
                    if isinstance(data, pd.DataFrame):
                        masked_data = pd.DataFrame(masked_data, columns=data.columns)
                    yield masked_data
        else:
            n_samples, _ = data.shape
            # Iterate over each sample individually to maintain proper ordering
            for i in range(n_samples):
                sample = data[i : i + 1]  # shape (1, n_features)
                coalition_generator = product([0, 1], repeat=n_features)
                while True:
                    # Collect a batch of coalition masks for the current sample
                    coalition_batch = []
                    for _ in range(batch_size):
                        try:
                            coalition_batch.append(next(coalition_generator))
                        except StopIteration:
                            break
                    if not coalition_batch:
                        break
                    coalitions = np.array(coalition_batch, dtype=int)
                    # Repeat the sample for each coalition in the current batch
                    sample_expanded = np.repeat(sample, len(coalitions), axis=0)
                    mask_values_expanded = np.tile(mask_value, (len(coalitions), 1))
                    masks_expanded = np.tile(coalitions, (1, 1))
                    masked_data = (
                        sample_expanded * masks_expanded
                        + mask_values_expanded * (1 - masks_expanded)
                    )
                    if isinstance(data, pd.DataFrame):
                        masked_data = pd.DataFrame(masked_data, columns=data.columns)
                    yield masked_data

    def explain(self, X, y):
        """
        Generate explanations using Shapley values.

        This is an abstract method that should be implemented by subclasses.

        Parameters:
        - X: Input features.
        - y: Target values.

        Returns:
        - Shapley values.
        """
        raise NotImplementedError("Subclasses must implement this method")

    def target_broadcast(self, y: np.ndarray, coalitions_per_sample: int) -> np.ndarray:
        """
        Broadcast the target values to match the shape of the coalition data.

        """
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        # This results in an array of shape (coalitions_per_sample * n_samples, n_pred_dims)
        targets_broadcasted = np.repeat(y, coalitions_per_sample, axis=0)
        return targets_broadcasted

    def format_shapley_output(self, shapley_values: np.ndarray) -> dict:
        """
        Format the Shapley values output.

        Parameters:
        - shapley_values: Shapley values array.

        Returns:
        - Dictionary with feature names as keys and Shapley values as values.
        """
        # Determine the axes in all dimensions (except the last) that can be squeezed.
        axes_to_squeeze = [i for i, s in enumerate(shapley_values.shape[:-1]) if s == 1]
        if axes_to_squeeze:
            shapley_values_squeezed = np.squeeze(
                shapley_values, axis=tuple(axes_to_squeeze)
            )
        else:
            shapley_values_squeezed = shapley_values

        # Map to feature names if available.
        if self.feature_names is not None:
            result = {
                feature: shapley_values_squeezed[..., i]
                for i, feature in enumerate(self.feature_names)
            }
            return result
        else:
            return shapley_values_squeezed
