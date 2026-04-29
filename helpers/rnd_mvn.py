"""
rnd_mvn.py
----------
Translated from rnd_mvn.m (Korteweg & Sorensen, 2017).

Draw one sample from a multivariate Normal distribution using
Cholesky decomposition.  Equivalent to numpy.random.multivariate_normal
but avoids redundant checks (faster for repeated small-dim draws).

MATLAB original:
    [C, err] = cholcov(S)   ->  upper triangular, so C'*C = S
    x = C' * randn(N,1) + mu

numpy.linalg.cholesky returns the *lower* triangular L  (L @ L.T = S),
which is exactly C' from MATLAB, so the formula is identical:
    x = L @ z + mu,   z ~ N(0, I)
"""

import numpy as np


def rnd_mvn(mu: np.ndarray, S: np.ndarray) -> np.ndarray:
    """
    Return one draw from N(mu, S).

    Parameters
    ----------
    mu : (N,) array  — mean vector
    S  : (N, N) array — covariance matrix (must be positive definite)

    Returns
    -------
    x : (N,) array
    """
    L = np.linalg.cholesky(S)          # lower triangular: L @ L.T = S
    z = np.random.randn(len(mu))
    return L @ z + mu
