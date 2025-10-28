"""
Feature-related utility functions for TempShap.
"""

import numpy as np
import tensorflow as tf
from typing import List, Dict, Any, Tuple


def mask_features_in_batch(X, features_to_mask, feature_names, feature_means):
    """
    Mask features in the input batch X.

    Args:
        X: Input tensor (batch_size, time_steps, num_features)
        features_to_mask: List of feature names to mask
        feature_names: List of all feature names in order
        feature_means: Dictionary of feature means

    Returns:
        X_masked: Tensor with masked features
    """
    # Convert to numpy for easier manipulation
    X_masked = X.numpy().copy() if hasattr(X, "numpy") else X.copy()

    # Mask each feature
    for feature in features_to_mask:
        if feature in feature_names:
            feature_idx = list(feature_names).index(feature)
            # Replace all timesteps of this feature with its mean
            X_masked[:, :, feature_idx] = feature_means[feature]

    # Convert back to tensor
    return tf.constant(X_masked, dtype=X.dtype)


def evaluate_with_masked_features(
    model, window, features_to_mask, feature_names, feature_means
):
    """
    Evaluate model with masked features in the input.

    Args:
        model: Trained model
        window: WindowGenerator object
        features_to_mask: List of features to mask
        feature_names: List of all feature names
        feature_means: Dictionary of feature means

    Returns:
        loss, metric: Evaluation results
    """
    total_loss = 0
    total_metric = 0
    num_batches = 0

    # Iterate through test batches
    for X, y in window.test:
        # Mask features in X only
        X_masked = mask_features_in_batch(
            X, features_to_mask, feature_names, feature_means
        )

        # Evaluate on masked batch
        loss, metric = model.evaluate(X_masked, y, verbose=0)
        total_loss += loss
        total_metric += metric
        num_batches += 1

    # Return average loss and metric
    return total_loss / num_batches, total_metric / num_batches


def get_feature_importance_ranking(
    feature_importance_dict: Dict[str, Any]
) -> List[str]:
    """
    Extract feature ranking from importance dictionary.

    Args:
        feature_importance_dict: Dictionary with feature names as keys and importance values

    Returns:
        List of feature names sorted by importance (descending)
    """
    # Calculate mean importance for each feature
    mean_importance = {}
    for feature, values in feature_importance_dict.items():
        mean_importance[feature] = np.abs(np.mean(values))

    # Sort by importance
    sorted_features = sorted(mean_importance.items(), key=lambda x: x[1], reverse=True)
    return [feature for feature, _ in sorted_features]
