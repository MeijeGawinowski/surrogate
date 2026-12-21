"""Tests for the PCA-based output reduction in openalea.surrogate.reduction.

The reduction takes the output matrix Y (samples x outputs), runs a PCA on it,
and keeps the smallest number of components whose cumulative explained variance
reaches a threshold (never fewer than min_comp). It returns a dictionary with the
kept components and a matrix U of reduced coordinates, one column per component.
"""

import numpy as np
import pytest
from openalea.surrogate.reduction import reduction, inverse_reduction


def test_output_shapes(data):
    """The reduced coordinates U must have one row per sample and one column per
    kept component, and the number of components cannot exceed the number of outputs."""
    _, Ytr, _, _ = data
    red, U = reduction(Ytr.values)
    assert U.shape == (Ytr.shape[0], red["ncomp"])
    assert red["ncomp"] <= Ytr.shape[1]


def test_threshold_reached(data):
    """The cumulative explained variance of the kept components must reach the
    requested threshold. Variance is computed from the singular values S, since
    the explained variance ratio is proportional to S**2."""
    _, Ytr, _, _ = data
    threshold = 0.99
    red, _ = reduction(Ytr.values, threshold=threshold)
    # cumulative variance ratio computed from the singular values
    s2 = red["S"] ** 2
    cum = np.cumsum(s2) / np.sum(s2)
    assert cum[red["ncomp"] - 1] >= threshold


def test_min_comp_respected(data):
    """Even with a threshold of 0 (which is reached by the first component), the
    function must keep at least min_comp components."""
    _, Ytr, _, _ = data
    red, _ = reduction(Ytr.values, threshold=0.0, min_comp=3)
    assert red["ncomp"] >= 3


def test_full_reconstruction(data):
    """Keeping all components must reconstruct the original outputs exactly
    (up to numerical precision). The reconstruction is rebuilt by hand from the
    PCA factors: Y ~ U * S * Vt + mean(Y)."""
    _, Ytr, _, _ = data
    Y = Ytr.values
    # min_comp = number of outputs forces all components to be kept
    red, U = reduction(Y, threshold=0.999999, min_comp=Y.shape[1])
    n = red["ncomp"]
    Yrec = U[:, :n] @ np.diag(red["S"][:n]) @ red["Vt"][:n] + red["meansY"]
    np.testing.assert_allclose(Yrec, Y, atol=1e-6)