# BUSI524 Replication: Korteweg & Sorensen (2017)

Replication of the Bayesian MCMC estimation algorithm from **"Skill and Luck in Private Equity Performance"** (Korteweg & Sorensen, *Journal of Financial Economics*, 2017).

Since the Preqin dataset requires a commercial subscription, we validate the algorithm on simulated data following the authors' own README: *"illustrate how the algorithm works [...] straightforward to apply to real-world data."*

---

## Main Scripts

There are three versions of the main script, each serving a different purpose.

### `persistence_example_paper.py`
Parameters calibrated to match the paper's Buyout (BO) fund estimates (Table 4):
- `sigma_eps = [2.0, 0.5]` — matching the paper's BO noise estimates
- `N_firms = 831`, `U ~ Uniform{1, ..., 5}` — matching paper sample structure
- Outputs: posterior histograms, trace plots, epsilon distribution

This version demonstrates the **identification failure** documented in the report: with large `sigma_eps`, the GLS weights are too small for the sampler to learn `sigma_eta` from the data, causing it to collapse to ~0.12 against a true value of 0.20.

---

### `persistence_example_paperfit.py`
Adjusted parameters to resolve the identification failure:
- `sigma_eps = [0.6, 0.2]` — reduced to lower epsilon's share of total variance from 65% to ~30%
- `U ~ Uniform{3, ..., 8}` — raised floor to ensure within-firm fund overlap
- `prior_b_eta` recentred so that prior mean of `sigma_eta` equals the true value 0.20
- Outputs: posterior histograms, trace plots, epsilon distribution

This version demonstrates **successful parameter recovery**: all three key parameters (`beta`, `sigma_gamma`, `sigma_eta`) are recovered with posterior distributions centred on their true values.

---

### `persistence_example_paperfit2.py`
Extends `persistence_example_paper.py` (BO-calibrated parameters) with two additional output figures that replicate the paper's Figure 3 and Figure 4:
- **Signal-to-noise ratio** posterior distribution (analog of paper Figure 4):
$$s_\gamma = \frac{\sigma^2_\gamma}{\sigma^2_\gamma + \sigma^2_\eta / T_{\text{life}} + \bar\sigma^2_\varepsilon / T^2_{\text{life}}}$$
- **Overlap-covariance decomposition** (analog of paper Figure 3):
$$\text{Cov}(y_{iu}, y_{iu'}) = T^2_{\text{life}} \cdot \sigma^2_\gamma + k \cdot \sigma^2_\eta$$
- Outputs: all previous figures plus `output_snr.png` and `output_overlap_cov.png`

---

## Summary of Differences

| | `_paper` | `_paperfit` | `_paperfit2` |
|---|---|---|---|
| `sigma_eps` | `[2.0, 0.5]` (BO estimates) | `[0.6, 0.2]` (adjusted) | `[2.0, 0.5]` (BO estimates) |
| `U` per firm | `{1, ..., 5}` | `{3, ..., 8}` | `{1, ..., 5}` |
| Prior on `sigma_eta` | Paper original | Recentred | Paper original |
| SNR + overlap plots | ✗ | ✗ | ✓ |
| Parameter recovery | ✗ (sigma_eta fails) | ✓ | ✗ (sigma_eta fails) |

---

## Helper Functions (`helpers/`)

All three main scripts import from the `helpers/` package:

| File | Description |
|---|---|
| `rnd_mvn.py` | Draw one sample from a multivariate normal via Cholesky decomposition |
| `rnd_multinom.py` | Draw one index from a discrete distribution given cumulative probabilities |
| `rnd_dirichlet.py` | Draw one sample from a Dirichlet distribution |
| `histplot.py` | Posterior histogram with kernel density overlay and true-value red line |
| `traceplot.py` | MCMC chain trace plot with true-value red line |
| `__init__.py` | Package init; imports all helpers for convenient use |

---

## Output Figures

All figures are saved to the `figures/` folder with a timestamp suffix (`YYYYMMDD_HHMMSS`):

| File | Description |
|---|---|
| `output_histograms_{ts}.png` | Posterior distributions of `beta`, `sigma_gamma`, `sigma_eta` |
| `output_traceplots_{ts}.png` | MCMC chain traces for the same three parameters |
| `output_epsilon_dist_{ts}.png` | Estimated vs. true epsilon mixture pdf |
| `output_snr_{ts}.png` | Posterior of signal-to-noise ratio (paperfit2 only) |
| `output_overlap_cov_{ts}.png` | Overlap-covariance decomposition plot (paperfit2 only) |

---

## Usage

```bash
# Install dependencies
pip install numpy scipy matplotlib

# Run fast mode (~10–20 min depending on version)
python persistence_example_paper.py
python persistence_example_paperfit.py
python persistence_example_paperfit2.py

# Run full MCMC (110,000 raw iterations, several hours)
python persistence_example_paper.py --full
```

---

## Reference

Korteweg, A., & Sorensen, M. (2017). Skill and luck in private equity performance. *Journal of Financial Economics*, 124(3), 535–562.
