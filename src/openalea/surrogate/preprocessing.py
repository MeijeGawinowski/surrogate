"""Preprocessing utilities for the surrogate models."""

import numpy as np


def normalize(X, Bounds):
    """Rescale inputs to the unit interval using user-defined bounds.

    Each column ``j`` is transformed as
    ``(X[:, j] - lower_j) / (upper_j - lower_j)``, so that values lying
    within the bounds are mapped to [0, 1].

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features) or (n_features,)
        Input values to normalize. A 1D input is treated as a single sample.
    Bounds : pandas.DataFrame of shape (n_features, 2)
        Parameter bounds. The first column holds the lower bounds and the
        second column the upper bounds, one row per input variable.

    Returns
    -------
    numpy.ndarray
        Normalized inputs of shape (n_samples, n_features). If only one
        sample is given, a 1D array of shape (n_features,) is returned.
    """
    X = np.atleast_2d(X)
    # Broadcasting: bounds (n_features,) are applied to every row of X
    res = (X - Bounds.iloc[:, 0].to_numpy()) / (
        Bounds.iloc[:, 1].to_numpy() - Bounds.iloc[:, 0].to_numpy()
    )

    # Return a flat vector when a single sample was provided
    if res.shape[0] == 1:
        return res.flatten()
    else:
        return res