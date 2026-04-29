"""
rnd_dirichlet.py
----------------
Translated from rnd_Dirichlet.m (Korteweg & Sorensen, 2017).

MATLAB original:
    X = gaminv(rand(size(delta)), delta, 1);   % K independent Gamma(delta_k, 1) draws
    p = X / sum(X);                            % normalize -> Dirichlet

numpy.random.dirichlet(delta) does exactly this internally.
We wrap it to preserve the same interface and 1-D output shape.
"""

import numpy as np


def rnd_dirichlet(delta: np.ndarray) -> np.ndarray:
    """
    Draw one sample from Dirichlet(delta).

    Parameters
    ----------
    delta : (K,) concentration parameter vector (all entries > 0)

    Returns
    -------
    p : (K,) probability vector summing to 1
    """
    return np.random.dirichlet(delta)
