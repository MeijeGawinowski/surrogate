"""Surrogate model builders.

Each ``*_surrogate`` function fits one type of surrogate on a training set
and returns the fitted model. All of them share the same interface and
two training strategies, controlled by the argument ``redim``:

- ``redim=False``: the model is fitted directly on the full output matrix.
- ``redim=True``: the outputs are first reduced by PCA (see
  :func:`surrogate.reduction.reduction`), one model is fitted per retained
  component, and the result is a dictionary holding the reduction
  information and the list of fitted models under ``"mods"``
  (or ``"gpis"`` for Gaussian processes).
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.base import BaseEstimator, RegressorMixin
from xgboost import XGBRegressor  # or install sklearn.ensemble.HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
import rpy2.robjects as robjects
from rpy2.robjects.conversion import localconverter
from rpy2.robjects import pandas2ri
from rpy2.robjects import numpy2ri
import chaospy as cp
from pygam import LinearGAM, s
from .reduction import reduction


def LinearRegression_surrogate(X_train, Y_train, redim):
    """Fit a multi-output linear regression surrogate.

    Parameters
    ----------
    X_train : pandas.DataFrame of shape (n_samples, n_features)
        Training inputs (model parameters).
    Y_train : pandas.DataFrame of shape (n_samples, n_outputs)
        Training outputs (e.g. one column per day).
    redim : bool
        If True, fit one regression per PCA component of ``Y_train``.
        If False, fit directly on the full outputs.

    Returns
    -------
    sklearn.linear_model.LinearRegression or dict
        The fitted model if ``redim`` is False. Otherwise the reduction
        dictionary (see :func:`surrogate.reduction.reduction`) with an
        additional key ``"mods"`` containing the list of fitted regressions,
        one per component.
    """
    print('Linear regression')
    if redim == False:
        model = LinearRegression()
        model.fit(X_train, Y_train)
    else:
        # Reduce outputs, then learn each component independently
        model, U = reduction(Y_train, threshold=0.99, min_comp=2)
        model['mods'] = []
        for i in range(0, model['ncomp']):
            mod = LinearRegression()
            mod.fit(X_train, U[:, i])
            model["mods"].append(mod)

    return model


def GaussianProcesses_surrogate(X_train, Y_train, redim):
    """Fit Gaussian process surrogates (scikit-learn) on PCA components.

    One Gaussian process with an anisotropy-free RBF kernel scaled by a
    constant is fitted per retained component. Gaussian processes are only
    run after dimension reduction: ``redim`` is ignored (a message is printed
    if it is False).

    Parameters
    ----------
    X_train : pandas.DataFrame of shape (n_samples, n_features)
        Training inputs (model parameters).
    Y_train : pandas.DataFrame of shape (n_samples, n_outputs)
        Training outputs.
    redim : bool
        Kept for interface consistency. The reduction is always applied.

    Returns
    -------
    dict
        Reduction dictionary (see :func:`surrogate.reduction.reduction`) with
        an additional key ``"gpis"`` containing the list of fitted
        :class:`sklearn.gaussian_process.GaussianProcessRegressor`, one per
        component.
    """
    print("GaussianProcesses")
    if redim == False:
        print("redim is set to False but GP are only ran after dimension reduction")

    model, U = reduction(Y_train, threshold=0.99, min_comp=2)
    model['gpis'] = []
    for i in range(0, model['ncomp']):
        # Amplitude x RBF kernel, hyperparameters optimized within the bounds
        kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
        # Restarts limit the risk of ending in a poor local optimum;
        # alpha adds a small nugget for numerical stability
        gpi = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, alpha=1e-6, normalize_y=True)
        gpi.fit(X_train, U[:, i])
        model["gpis"].append(gpi)
    return model


def RandomForest_surrogate(X_train, Y_train, redim):
    """Fit a random forest surrogate.

    Parameters
    ----------
    X_train : pandas.DataFrame of shape (n_samples, n_features)
        Training inputs (model parameters).
    Y_train : pandas.DataFrame of shape (n_samples, n_outputs)
        Training outputs.
    redim : bool
        If True, fit one forest per PCA component of ``Y_train``.
        If False, fit one forest per output column.

    Returns
    -------
    sklearn.multioutput.MultiOutputRegressor or dict
        If ``redim`` is False, a multi-output wrapper around
        :class:`sklearn.ensemble.RandomForestRegressor` (100 trees).
        Otherwise the reduction dictionary with an additional key ``"mods"``
        containing one fitted forest per component.
    """
    if redim == False:
        base_rf = RandomForestRegressor(n_estimators=100, random_state=42)
        # One independent forest per output column
        model = MultiOutputRegressor(base_rf)
        model.fit(X_train, Y_train)
    else:
        model, U = reduction(Y_train, threshold=0.99, min_comp=2)
        model['mods'] = []
        for i in range(0, model['ncomp']):
            base_rf = RandomForestRegressor(n_estimators=100, random_state=42)
            base_rf.fit(X_train, U[:, i])
            model["mods"].append(base_rf)
    return model


def GradientBoosting_surrogate(X_train, Y_train, redim):
    """Fit a gradient boosting surrogate (XGBoost).

    Parameters
    ----------
    X_train : pandas.DataFrame of shape (n_samples, n_features)
        Training inputs (model parameters).
    Y_train : pandas.DataFrame of shape (n_samples, n_outputs)
        Training outputs.
    redim : bool
        If True, fit one booster per PCA component of ``Y_train``.
        If False, fit one booster per output column.

    Returns
    -------
    sklearn.multioutput.MultiOutputRegressor or dict
        If ``redim`` is False, a multi-output wrapper around
        :class:`xgboost.XGBRegressor` (100 trees, depth 4, learning rate 0.1).
        Otherwise the reduction dictionary with an additional key ``"mods"``
        containing one fitted booster per component.
    """
    if redim == False:
        gb_model = XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            objective='reg:squarederror',  # obligatoire en multi-output
            verbosity=0)
        # One independent booster per output column
        model = MultiOutputRegressor(gb_model)
        model.fit(X_train, Y_train)
    else:
        model, U = reduction(Y_train, threshold=0.99, min_comp=2)
        model['mods'] = []
        for i in range(0, model['ncomp']):
            gb_model = XGBRegressor(n_estimators=100,
                                    max_depth=4,
                                    learning_rate=0.1,
                                    objective='reg:squarederror',  # obligatoire en multi-output
                                    verbosity=0)
            gb_model.fit(X_train, U[:, i])
            model["mods"].append(gb_model)
    return model


def MultiLayerPerceptron_surrogate(X_train, Y_train, redim):
    """Fit a multi-layer perceptron (neural network) surrogate.

    Parameters
    ----------
    X_train : pandas.DataFrame of shape (n_samples, n_features)
        Training inputs (model parameters).
    Y_train : pandas.DataFrame of shape (n_samples, n_outputs)
        Training outputs.
    redim : bool
        If True, fit one network per PCA component of ``Y_train``.
        If False, fit a single network with all outputs.

    Returns
    -------
    sklearn.neural_network.MLPRegressor or dict
        The fitted network if ``redim`` is False. Otherwise the reduction
        dictionary with an additional key ``"mods"`` containing one fitted
        network per component.

    Notes
    -----
    The networks use scikit-learn's default architecture (one hidden layer of
    100 units), up to 2000 iterations and a loose tolerance (``tol=0.1``).
    """
    if redim == False:
        model = MLPRegressor(random_state=1, max_iter=2000, tol=0.1)
        model.fit(X_train, Y_train)
    else:
        model, U = reduction(Y_train, threshold=0.99, min_comp=2)
        model['mods'] = []
        for i in range(0, model['ncomp']):
            MLP_model = MLPRegressor(random_state=1, max_iter=2000, tol=0.1)
            MLP_model.fit(X_train, U[:, i])
            model["mods"].append(MLP_model)
    return model


def GaussianProcessesR_surrogate(X_train, Y_train, redim):
    """Fit Gaussian process surrogates with R (DiceKriging) on PCA components.

    The PCA (``FactoMineR``) and the kriging models (``DiceKriging::km``) are
    both computed in R through ``rpy2``. One universal kriging model with a
    linear trend is fitted per retained component.

    Parameters
    ----------
    X_train : pandas.DataFrame of shape (n_samples, n_features)
        Training inputs (model parameters).
    Y_train : pandas.DataFrame of shape (n_samples, n_outputs)
        Training outputs.
    redim : bool
        Unused. The reduction is always applied.

    Returns
    -------
    rpy2.robjects.vectors.ListVector
        R list with the elements:

        - ``gpis`` : fitted ``km`` models, one per component.
        - ``ncomp`` : number of retained components (95 % of explained
          variance, at least 2).
        - ``Vsvd`` : right singular vectors.
        - ``dsvd`` : singular values.
        - ``means`` : column means of ``Y_train``.

    Notes
    -----
    Requires a working R installation with the packages ``FactoMineR`` and
    ``DiceKriging``. Unlike the Python models, the variance threshold is 95 %
    instead of 99 %.
    """
    # Convert pandas objects to R data frames
    with localconverter(
        robjects.default_converter +
        pandas2ri.converter +
        numpy2ri.converter
    ):
        r_X = robjects.conversion.py2rpy(X_train)
        r_Y = robjects.conversion.py2rpy(Y_train)

    # Injection dans R
    robjects.globalenv["X_train"] = r_X
    robjects.globalenv["Y_train"] = r_Y
    robjects.r('Sys.setlocale("LC_CTYPE", "English_United States.utf8")')
    robjects.r("""
    library(FactoMineR)
    library(DiceKriging)
    
    # PCA on the raw (non-scaled) outputs
    acp <- PCA(Y_train, scale.unit=FALSE, graph=FALSE)
    means = colMeans(Y_train)
    Usvd = acp$svd$U
    Vsvd = acp$svd$V
    dsvd = acp$svd$vs
    res_var <- as.data.frame(acp$eig)
    # Keep enough components to explain 95% of the variance (at least 2)
    ncomp <- which(cumsum(res_var$`percentage of variance`) >= 0.95)[1]
    if (ncomp < 2){
        ncomp <- 2
    }
    
    reskrig <- matrix(nrow=210,ncol=ncomp)
    gpis = c()
    # One kriging model per component, with a linear trend (formula = ~.)
    for (i in seq(1,ncomp)){
        m <- km(design=X_train, response=Usvd[,i],control=list(trace=FALSE),formula=~.)
        gpis <- c(gpis, m)
    }
               
    model <- list(gpis = gpis, ncomp=ncomp, Vsvd = Vsvd, dsvd = dsvd, means=means)
    
    """)
    model = robjects.globalenv["model"]

    return model


def PolynomialRegression_surrogate(X_train, Y_train, redim):
    """Fit a polynomial regression surrogate (degree 3).

    Parameters
    ----------
    X_train : pandas.DataFrame of shape (n_samples, n_features)
        Training inputs (model parameters).
    Y_train : pandas.DataFrame of shape (n_samples, n_outputs)
        Training outputs.
    redim : bool
        If True, fit one polynomial model per PCA component of ``Y_train``.
        If False, fit directly on the full outputs.

    Returns
    -------
    sklearn.pipeline.Pipeline or dict
        If ``redim`` is False, a pipeline of
        :class:`~sklearn.preprocessing.PolynomialFeatures` (degree 3) followed
        by :class:`~sklearn.linear_model.LinearRegression`. Otherwise the
        reduction dictionary with an additional key ``"mods"`` containing one
        pipeline per component.
    """
    print('Polynomial regression')
    if redim == False:
        # Expand inputs into polynomial terms, then fit a linear model on them
        model = Pipeline([("poly", PolynomialFeatures(degree=3)),
                          ("reg", LinearRegression())])
        model.fit(X_train, Y_train)
    else:
        model, U = reduction(Y_train, threshold=0.99, min_comp=2)
        model['mods'] = []
        for i in range(0, model['ncomp']):
            mod = Pipeline([("poly", PolynomialFeatures(degree=3)),
                            ("reg", LinearRegression())])
            mod.fit(X_train, U[:, i])
            model["mods"].append(mod)
    return model


def PCE_surrogate(X_train, Y_train, redim):
    """Fit a polynomial chaos expansion (PCE) surrogate (degree 3).

    The expansion is built with ``chaospy`` on independent standard normal
    inputs (Hermite polynomials), and its coefficients are estimated by
    least-squares regression on the training set.

    Parameters
    ----------
    X_train : pandas.DataFrame of shape (n_samples, n_features)
        Training inputs (model parameters).
    Y_train : pandas.DataFrame of shape (n_samples, n_outputs)
        Training outputs.
    redim : bool
        If True, fit one expansion per PCA component of ``Y_train``.
        If False, fit directly on the full outputs.

    Returns
    -------
    chaospy.ndpoly or dict
        If ``redim`` is False, the fitted polynomial, callable with one
        argument per input variable. Otherwise the reduction dictionary with
        an additional key ``"mods"`` containing one fitted polynomial per
        component.

    Notes
    -----
    The inputs are assumed to be (approximately) standard normal, which
    matches the Hermite basis. Inputs should be scaled accordingly before
    calling this function.
    """
    print("PCE")
    X = np.asarray(X_train, dtype=float).copy()
    Y = np.asarray(Y_train, dtype=float).copy()
    degree = 3
    d = X.shape[1]
    # Joint distribution of the inputs: d independent N(0, 1) variables
    dist = cp.Iid(cp.Normal(0, 1), d)
    expansion = cp.generate_expansion(degree, dist)
    if redim == False:
        # chaospy expects samples with shape (n_features, n_samples)
        model = cp.fit_regression(expansion, X.T, Y)
    else:
        model, U = reduction(Y_train, threshold=0.99, min_comp=2)
        model['mods'] = []
        for i in range(0, model['ncomp']):
            mod = cp.fit_regression(expansion, X.T, U[:, i])
            model["mods"].append(mod)
    return model


def GAM_surrogate(X_train, Y_train, redim):
    """Fit a generalized additive model (GAM) surrogate.

    Each input variable enters the model through its own smooth spline term
    (additive structure, no interactions), using ``pygam``.

    Parameters
    ----------
    X_train : pandas.DataFrame of shape (n_samples, n_features)
        Training inputs (model parameters).
    Y_train : pandas.DataFrame of shape (n_samples, n_outputs)
        Training outputs.
    redim : bool
        If True, fit one GAM per PCA component of ``Y_train``.
        If False, fit directly on ``Y_train``.

    Returns
    -------
    pygam.LinearGAM or dict
        If ``redim`` is False, the fitted GAM. Otherwise the reduction
        dictionary with an additional key ``"mods"`` containing one GAM per
        component.

    Notes
    -----
    ``LinearGAM`` handles a single response only, so ``redim=False`` is only
    valid when ``Y_train`` has one column.
    """
    print('GAM')
    # Build one spline term per input variable: s(0) + s(1) + ...
    terms = s(0)
    for i in range(1, X_train.shape[1]):
        terms += s(i)
    model = LinearGAM(terms)
    if redim == False:
        model = LinearGAM(terms)
        model.fit(X_train, Y_train)
    else:
        model, U = reduction(Y_train, threshold=0.99, min_comp=2)
        model['mods'] = []
        for i in range(0, model['ncomp']):
            mod = LinearGAM(terms)
            mod.fit(X_train, U[:, i])
            model["mods"].append(mod)
    return model