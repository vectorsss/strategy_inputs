import numpy as np


def negative_square_error(y_true, y_pred):
    """
    Calculate negative squared error.

    Parameters:
    - y_true: True values
    - y_pred: Predicted values

    Returns:
    - Negative squared error (higher is better)
    """
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)
    return -((y_true - y_pred) ** 2)


def multi_step_negative_square_error(y_true, y_pred):
    """
    Calculate negative squared error for multi-step predictions.

    Parameters:
    - y_true: True values
    - y_pred: Predicted values

    Returns:
    - Negative squared error (higher is better)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    y_true = y_true.reshape(-1, 1)
    y_pred = y_pred.reshape(-1, 1)

    # Return negative MSE (higher values are better)
    return -((y_true - y_pred) ** 2)


def multi_step_r2_score(y_true, y_pred):
    """
    Calculate R² score for multi-step predictions.

    Parameters:
    - y_true: True values with shape (batch_size, n_steps) or (batch_size,)
    - y_pred: Predicted values with same shape as y_true

    Returns:
    - R² score
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    return 1 - (ss_res / (ss_tot + np.finfo(float).eps))
