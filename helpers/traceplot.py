"""
traceplot.py
------------
Translated from traceplot.m (Korteweg & Sorensen, 2017).

Draws an MCMC chain trace plot with an optional horizontal red line
at the true parameter value.
"""

import numpy as np
import matplotlib.pyplot as plt


def traceplot(ax: plt.Axes, x: np.ndarray, true_x: float = None) -> None:
    """
    Plot an MCMC chain trace on a given Axes.

    Parameters
    ----------
    ax     : matplotlib Axes to draw on
    x      : (G_est,) array of posterior draws (post burn-in)
    true_x : true parameter value (draws a red horizontal line if provided)
    """
    G = len(x)
    ax.plot(np.arange(1, G + 1), x, linewidth=0.5, color='black')
    ax.set_xlabel('Iteration')
    ax.set_xlim(1, G + 1)

    # Set x-ticks at 5 evenly spaced positions (same as MATLAB set(gca,'XTick',0:G/5:G))
    ax.set_xticks(np.linspace(0, G, 6))

    if true_x is not None:
        ax.axhline(true_x, color='red', linewidth=2, zorder=3)
        # Expand y-limits to ensure true value is visible (mirrors MATLAB axis adjustment)
        y_lo, y_hi = ax.get_ylim()
        ax.set_ylim(min(y_lo, true_x) - 0.01, max(y_hi, true_x) + 0.01)
