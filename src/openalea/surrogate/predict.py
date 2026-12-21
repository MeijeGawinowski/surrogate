"""Prediction and cross-validation utilities for the surrogate models."""

import numpy as np
import pandas as pd
import rpy2.robjects as robjects
from rpy2.robjects.conversion import localconverter
from rpy2.robjects import pandas2ri, numpy2ri

from .reduction import inverse_reduction
from .models import (
    LinearRegression_surrogate,
    GaussianProcesses_surrogate,
    RandomForest_surrogate,
    GradientBoosting_surrogate,
    MultiLayerPerceptron_surrogate,
    GaussianProcessesR_surrogate,
    PolynomialRegression_surrogate,
    PCE_surrogate,
    GAM_surrogate)


def predict_surrogate(method, model, X_test, redim):
    """Predict the outputs of a fitted surrogate model.

    When the model was trained on PCA components, each component is predicted
    separately and the outputs are reconstructed with
    :func:`surrogate.reduction.inverse_reduction`.

    Parameters
    ----------
    method : str
        Surrogate type used to build ``model``. One of ``'LinearRegression'``,
        ``'GaussianProcesses'``, ``'GaussianProcessesR'``, ``'RandomForest'``,
        ``'GradientBoosting'``, ``'MultiLayerPerceptron'``,
        ``'PolynomialRegression'``, ``'PCE'`` or ``'GAM'``.
    model : object or dict
        Fitted model returned by the corresponding ``*_surrogate`` function
        of :mod:`surrogate.models`.
    X_test : pandas.DataFrame of shape (n_samples, n_features)
        Inputs at which to predict.
    redim : bool
        Whether ``model`` was trained after dimension reduction. Ignored for
        Gaussian processes, which always use the reduction.

    Returns
    -------
    pandas.DataFrame of shape (n_samples, n_outputs)
        Predicted outputs. With ``redim=False`` the raw output of the
        underlying model is returned (an array for most methods).

    Notes
    -----
    For ``'GaussianProcessesR'`` the prediction is done in R (universal
    kriging, mean prediction only) and negative values are set to zero.
    """
    if method == 'GaussianProcesses':
        gpis = model['gpis']
        # Predict each component, then go back to the output space
        U_pred = np.zeros((X_test.shape[0], model['ncomp']))
        for i in range(0, model['ncomp']):
            gpi = gpis[i]
            U_pred[:, i] = gpi.predict(X_test)
        Y_pred = inverse_reduction(model, U_pred)
        Y_pred = pd.DataFrame(Y_pred)
    elif method == 'GaussianProcessesR':
        # Send the test inputs and the R model to the R session
        with localconverter(
                robjects.default_converter +
                pandas2ri.converter +
                numpy2ri.converter):
            r_X_test = robjects.conversion.py2rpy(X_test)

        robjects.globalenv["model"] = model
        robjects.globalenv["X_test"] = r_X_test

        robjects.r("""
        gpis = model[['gpis']]
        ncomp = model[['ncomp']]
        Vsvd = model[['Vsvd']]
        dsvd = model[['dsvd']]
        means = model[['means']]
        
        # Predicted score of each component (kriging mean)
        reskrig <- matrix(nrow=nrow(X_test),ncol=ncomp)        
        for (i in seq(1,ncomp)){
            m <- gpis[[i]]
            predi <- predict(m,newdata=X_test,type="UK")
            moy <- predi$mean
            reskrig[,i] <- moy
        }
        
        colnames(reskrig) <- paste0("V",1:ncomp)
        # Reconstruction: scores x singular values x axes + column means
        Ypred <- reskrig[,1:ncomp,drop=FALSE] %*% diag(dsvd[1:ncomp]) %*%t(Vsvd[,1:ncomp]) + matrix(means,nrow(reskrig),length(means),byrow = T)
        Ypred <- as.data.frame(as.matrix(Ypred))
        # Outputs are non-negative
        Ypred[Ypred<0] <- 0
        """)

        # Bring the prediction back to pandas
        r_Y_pred = robjects.globalenv['Ypred']
        with localconverter(
                robjects.default_converter +
                pandas2ri.converter):
            Y_pred = robjects.conversion.rpy2py(r_Y_pred)
    elif method == "PCE":
        X_test_array = np.asarray(X_test, dtype=float).copy()
        if redim == False:
            # chaospy polynomials take one argument per input variable
            Y_pred = model(*X_test_array.T)
        else:
            mods = model['mods']
            U_pred = np.zeros((X_test.shape[0], model['ncomp']))
            for i in range(0, model['ncomp']):
                mod = mods[i]
                U_pred[:, i] = mod(*X_test_array.T)
            Y_pred = inverse_reduction(model, U_pred)
            Y_pred = pd.DataFrame(Y_pred)
    else:
        # Generic scikit-learn-like models exposing a .predict method
        if redim == False:
            Y_pred = model.predict(X_test)
        else:
            mods = model['mods']
            U_pred = np.zeros((X_test.shape[0], model['ncomp']))
            for i in range(0, model['ncomp']):
                mod = mods[i]
                U_pred[:, i] = mod.predict(X_test)
            Y_pred = inverse_reduction(model, U_pred)
            Y_pred = pd.DataFrame(Y_pred)
    return (Y_pred)


def cross_validation_surrogate(X, Y, kfold, method, redim):
    """Evaluate a surrogate method by k-fold cross-validation.

    The data set is split into ``kfold`` consecutive blocks (no shuffling).
    For each block, the surrogate is trained on the remaining blocks and
    evaluated on the held-out block, output by output (e.g. day by day).

    Parameters
    ----------
    X : pandas.DataFrame of shape (n_samples, n_features)
        Inputs (model parameters). Must have a default ``RangeIndex``, since
        the folds are selected by position and used as labels in ``drop``.
    Y : pandas.DataFrame of shape (n_samples, n_outputs)
        Outputs, one column per output (e.g. per day).
    kfold : int
        Number of folds.
    method : str
        Surrogate type. One of ``'LinearRegression'``, ``'GaussianProcesses'``,
        ``'GaussianProcessesR'``, ``'RandomForest'``, ``'GradientBoosting'``,
        ``'MultiLayerPerceptron'``, ``'PolynomialRegression'``, ``'PCE'`` or
        ``'GAM'``.
    redim : bool
        Whether to apply PCA dimension reduction before fitting.

    Returns
    -------
    pandas.DataFrame
        One row per fold and per output, with the columns:

        - ``DAS`` : index of the output (e.g. day after sowing).
        - ``k`` : fold number (starting at 1).
        - ``Method`` : name of the surrogate method.
        - ``RMSE`` : root mean squared error.
        - ``RRMSE`` : mean absolute relative error,
          ``mean(|y_pred - y_test| / y_test)``.

    Notes
    -----
    ``n_samples`` is assumed to be divisible by ``kfold``.
    """
    # Select the model-building function matching the method name
    if method == 'LinearRegression':
        surrogate_function = LinearRegression_surrogate
    elif method == 'GaussianProcesses':
        surrogate_function = GaussianProcesses_surrogate
    elif method == 'RandomForest':
        surrogate_function = RandomForest_surrogate
    elif method == 'GradientBoosting':
        surrogate_function = GradientBoosting_surrogate
    elif method == 'MultiLayerPerceptron':
        surrogate_function = MultiLayerPerceptron_surrogate
    elif method == 'GaussianProcessesR':
        surrogate_function = GaussianProcessesR_surrogate
    elif method == "PolynomialRegression":
        surrogate_function = PolynomialRegression_surrogate
    elif method == "PCE":
        surrogate_function = PCE_surrogate
    elif method == "GAM":
        surrogate_function = GAM_surrogate

    Nit = np.shape(Y)[0]
    ndays = np.shape(Y)[1]
    # Stacked predictions of all folds (last column = fold number)
    output_dat = np.empty((0, ndays + 1))
    df2 = pd.DataFrame(columns=["DAS", "k", "Method", "RMSE", "RRMSE"])
    nsimk = Nit / kfold  # number of simulations per fold
    for k in range(1, kfold + 1):
        print(k)
        # Positions of the held-out block for this fold
        kstart = int(nsimk * (k - 1))
        kend = int(nsimk * k)
        idx_k = range(kstart, kend)
        X_train = X.drop(idx_k)
        Y_train = Y.drop(idx_k)

        X_test = X.iloc[idx_k, :]
        Y_test = Y.iloc[idx_k, :]

        model = surrogate_function(X_train, Y_train, redim)
        Y_pred = predict_surrogate(method, model, X_test, redim)

        Y_pred = pd.DataFrame(Y_pred)
        # Align indices so that predictions and observations match row by row
        Y_test.index = Y_pred.index
        rmse_vec = []
        relmse_vec = []
        # Compute the error metrics for each output (column) separately
        for j in range(0, Y_test.shape[1]):
            ypred = Y_pred.iloc[:, j]
            ytest = Y_test.iloc[:, j]
            rmsej = np.sqrt(np.mean((ypred - ytest) ** 2))
            rel_msej = np.mean(abs((ypred - ytest) / ytest))
            rmse_vec.append(rmsej)
            relmse_vec.append(rel_msej)

        k_vec = [k for i in range(0, int(nsimk))]
        Y_pred2 = np.c_[Y_pred, k_vec]
        output_dat = np.vstack((output_dat, Y_pred2))

        output_dat2 = pd.DataFrame({"DAS": range(0, Y_test.shape[1]),
                                    "k": [k for i in range(0, Y_test.shape[1])],
                                    "Method": [method for i in range(0, Y_test.shape[1])],
                                    "RMSE": rmse_vec,
                                    "RRMSE": relmse_vec})
        df2 = pd.concat([df2, output_dat2])
    return df2