"""
histplot.py
-----------
Translated from histplot.m (Korteweg & Sorensen, 2017).

Plots a histogram of posterior draws with a fitted kernel density
and (optionally) a red vertical line at the true parameter value.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde


def histplot(ax: plt.Axes, x: np.ndarray, n_bins: int, true_x: float = None) -> None:
    """
    Plot posterior histogram + KDE on a given Axes, optionally marking the true value.

    Parameters
    ----------
    ax      : matplotlib Axes to draw on
    x       : (G_est,) array of posterior draws
    n_bins  : number of histogram bins
    true_x  : true parameter value (draws a red vertical line if provided)
    """
    # Histogram with empty (outline-only) bars — matches MATLAB 'none' FaceColor
    counts, bin_edges, patches = ax.hist(x, bins=n_bins, histtype='step', color='black', linewidth=0.8)

    # Kernel density estimate, scaled to histogram height
    kde = gaussian_kde(x)
    x_grid = np.linspace(x.min(), x.max(), 400)
    kde_vals = kde(x_grid)
    # Scale so peak of KDE aligns with peak bar height (same as MATLAB scaling)
    scale = counts.max() / kde_vals.max()
    ax.plot(x_grid, kde_vals * scale, color='blue', linewidth=0.8)

    # Red vertical line at true value
    if true_x is not None:
        y_top = (ax.get_ylim()[1] + counts.max()) / 2
        ax.axvline(true_x, color='red', linewidth=2, zorder=3)

    ax.set_xlabel('')
