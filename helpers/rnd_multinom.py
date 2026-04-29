"""
rnd_multinom.py
---------------
Translated from rnd_multinom.m (Korteweg & Sorensen, 2017).

Draw one integer in {0, 1, ..., K-1} from a discrete distribution
given a vector of *cumulative* probabilities.

Note: MATLAB version returns 1..K (1-indexed).
      Python version returns 0..K-1 (0-indexed).

The original uses a bidirectional linear search from an initial guess
based on the equal-probability position (efficient for K <= 10).
We replicate that logic exactly, then subtract 1 to convert to 0-indexing.
"""

import numpy as np


def rnd_multinom(cumulp: np.ndarray) -> int:
    """
    Draw one index from a discrete distribution.

    Parameters
    ----------
    cumulp : (K,) array of cumulative probabilities, cumulp[-1] should be ~1.

    Returns
    -------
    int in {0, ..., K-1}
    """
    N = len(cumulp)
    r = np.random.rand()

    # Initial guess: assume equal probability bins
    bin_ = int(np.ceil(N * r)) - 1   # 0-indexed guess (MATLAB: ceil(N*r))
    bin_ = max(0, min(bin_, N - 1))  # clamp to valid range

    cumulp_bin = cumulp[bin_]

    if r > cumulp_bin:
        while r > cumulp_bin:
            bin_ += 1
            if bin_ >= N - 1:
                break
            cumulp_bin = cumulp[bin_]
    elif r < cumulp_bin:
        while r < cumulp_bin:
            bin_ -= 1
            if bin_ <= 0:
                break
            cumulp_bin = cumulp[bin_]
        bin_ += 1

    return int(bin_)
