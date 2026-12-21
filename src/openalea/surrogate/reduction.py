"""Dimension reduction of the model outputs by principal component analysis."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def reduction(Y, threshold=0.99, min_comp=2):
    """Reduce the dimension of the outputs with a PCA.

    A PCA is fitted on the output matrix ``Y`` (e.g. simulated time series).
    The number of retained components is the smallest one whose cumulative
    explained variance reaches ``threshold``, with a lower bound of
    ``min_comp``. The scores are divided by the singular values, so that the
    returned components ``U`` are the (unit-norm) left singular vectors of the
    centered data. These components are the targets to be learned by the
    surrogate models.

    Parameters
    ----------
    Y : pandas.DataFrame or numpy.ndarray of shape (n_samples, n_outputs)
        Output matrix, one row per simulation and one column per output
        (e.g. one column per day).
    threshold : float, default=0.99
        Minimum cumulative fraction of explained variance to retain.
    min_comp : int, default=2
        Minimum number of components to keep, whatever the threshold.

    Returns
    -------
    red : dict
        Reduction model, with the keys:

        - ``"ncomp"`` : number of retained components.
        - ``"S"`` : singular values of all components.
        - ``"Vt"`` : principal axes, of shape (n_outputs, n_outputs).
        - ``"meansY"`` : column means of ``Y`` (used to un-center).
    U : numpy.ndarray of shape (n_samples, ncomp)
        Normalized scores of the retained components.

    See Also
    --------
    inverse_reduction : Reconstruct the outputs from predicted components.
    """
    # Fit a full PCA first to be able to inspect the explained variance
    pca = PCA(n_components=Y.shape[1])
    Y_pca = pca.fit_transform(Y)
    cum = np.cumsum(pca.explained_variance_ratio_)
    # First component index reaching the threshold (+1 to turn index into count)
    ncomp = max(int(np.where(cum >= threshold)[0][0]) + 1, min_comp)
    # Divide scores by singular values to obtain unit-variance-like targets
    U = (Y_pca / pca.singular_values_)[:, :ncomp]
    red = {"ncomp": ncomp, "S": pca.singular_values_,
           "Vt": pca.components_, "meansY": np.asarray(Y).mean(axis=0)}
    return red, U


def inverse_reduction(red, U_pred):
    """Reconstruct the outputs from predicted PCA components.

    Applies the inverse of the transformation done in :func:`reduction`:
    ``Y = U_pred @ diag(S) @ Vt + meansY``. Negative values are set to zero,
    since the modelled outputs are physical quantities that cannot be negative.

    Parameters
    ----------
    red : dict
        Reduction model returned by :func:`reduction` (or any model dictionary
        containing the keys ``"ncomp"``, ``"S"``, ``"Vt"`` and ``"meansY"``).
    U_pred : numpy.ndarray of shape (n_samples, ncomp)
        Predicted normalized scores of the retained components.

    Returns
    -------
    pandas.DataFrame of shape (n_samples, n_outputs)
        Reconstructed outputs, with negative values clipped to zero.
    """
    n = red["ncomp"]
    # Rescale the scores and project them back into the output space
    Y = U_pred @ np.diag(red["S"][:n]) @ red["Vt"][:n] + red["meansY"]
    # Outputs are non-negative by construction
    Y[Y < 0] = 0
    return pd.DataFrame(Y)