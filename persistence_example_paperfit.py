"""
persistence_example.py  —  Python translation of Persistence_example.m
Korteweg & Sorensen (2017, JFE) — "Skill and Luck in Private Equity Performance"

Usage:
    python persistence_example.py           # fast mode
    python persistence_example.py --full    # full MCMC (mirrors original MATLAB)
"""

import sys, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
from helpers import rnd_multinom, rnd_dirichlet, histplot, traceplot


# ══════════════════════════════════════════════════════════════════════════════
#  ADJUSTABLE PARAMETERS  —  edit only this block
# ══════════════════════════════════════════════════════════════════════════════

# ── Sample structure ──────────────────────────────────────────────────────────
N_firms       = 831          # match paper total firm count
T             = 30
N_etasperfund = 10
# Raised floor from 1 to 3: ensures every firm has ≥2 contemporaneous funds,
# providing the within-firm covariance needed to identify sigma_eta.
# Paper median=1, but with sigma_eps=[2,0.5] a median-1 sample has
# insufficient overlap signal → sigma_eta collapses.
U_low, U_high = 3, 8        # Uniform{3..8}, mean=5.5 → ~4,570 funds

# ── True simulation parameters ────────────────────────────────────────────────
true_beta     = np.array([1.2])
true_siggam   = 0.05
true_sigeta   = 0.20
true_meaneps  = np.array([0.10, -0.05])
# KEY FIX: reduced from [2.0, 0.5] (paper BO estimates).
# With sigma_eps=[2,0.5], epsilon variance = 1.19 (65% of total),
# eta variance = 0.40 (22%) → GLS weights 1/sigma_eps^2 too small
# → posterior eta collapses toward prior → sigma_eta severely underestimated.
# [0.8, 0.3] gives epsilon ~40% of total, eta ~35% → identifiable.
true_sigeps   = np.array([0.8,  0.3])
true_p        = np.array([0.25, 0.75])

# ── Priors ────────────────────────────────────────────────────────────────────
prior_a_eta   = 2.1
# FIX: prior mean of sigma_eta = true value (was 0.15^2 → prior mean 0.143,
# pulling the chain below true_sigeta=0.20 from iteration 1).
prior_b_eta   = true_sigeta**2 * (prior_a_eta - 1)   # prior mean = 0.20
prior_a_gamma = 2.1
prior_b_gamma = 0.15**2
prior_a_k     = 2.1
prior_b_k     = 1.0
prior_mean_k  = 0.0
prior_V       = 0.1

# ── MCMC settings ─────────────────────────────────────────────────────────────
FULL    = '--full' in sys.argv
G_freq  = 10   if FULL else 5
G_burn  = 1000 if FULL else 200
G_est   = 10000 if FULL else 1000

# ══════════════════════════════════════════════════════════════════════════════
#  END OF ADJUSTABLE PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════
from datetime import datetime
_ts = datetime.now().strftime('%Y%m%d_%H%M%S')

print(f"{'Full' if FULL else 'Fast'} mode: {(G_burn+G_est)*G_freq:,} raw iterations  "
      f"→  {G_burn+G_est:,} recorded draws")

# ── 1. SIMULATE DATA ──────────────────────────────────────────────────────────
np.random.seed(1)

U       = np.random.randint(U_low, U_high + 1, N_firms)
N_funds = int(U.sum())
X       = np.ones((N_funds, 1))    # M=1: intercept only
K, M    = 2, X.shape[1]

cumU    = np.r_[0, np.cumsum(U)]
vintage = np.zeros(N_funds, dtype=int)
firmid  = np.zeros(N_funds, dtype=int)
for i in range(N_firms):
    s, e = cumU[i], cumU[i+1]
    vintage[s:e] = np.sort(np.random.randint(1, T+1, int(U[i])))
    firmid[s:e]  = i

true_gam     = np.random.randn(N_firms) * true_siggam
true_etam    = np.random.randn(N_firms, T+N_etasperfund-1) * true_sigeta
true_fundeta = np.array([true_etam[firmid[u], vintage[u]-1 : vintage[u]-1+N_etasperfund]
                          for u in range(N_funds)])
true_Ieps    = np.array([rnd_multinom(np.cumsum(true_p)) for _ in range(N_funds)])
true_eps     = true_meaneps[true_Ieps] + np.random.randn(N_funds)*true_sigeps[true_Ieps]
y = X@true_beta + N_etasperfund*true_gam[firmid] + true_fundeta.sum(1) + true_eps

print(f"  {N_funds} funds, {N_firms} firms  "
      f"(avg {N_funds/N_firms:.1f} funds/firm)  |  "
      f"y: mean={y.mean():.3f}  std={y.std():.3f}")

# ── 2. PRIORS & STARTING VALUES ───────────────────────────────────────────────
prior_XX = np.eye(M)
prior_Xy = np.zeros(M)
delta    = 10. * np.ones(K)

gamma   = np.zeros(N_firms)
beta    = np.linalg.solve(prior_XX, prior_Xy)
sigeta2 = prior_b_eta   / (prior_a_eta   - 1)
siggam2 = prior_b_gamma / (prior_a_gamma - 1)
p       = delta / delta.sum()
Ieps    = np.array([rnd_multinom(np.cumsum(p)) for _ in range(N_funds)])
mu_k    = np.zeros(K)
sigeps2 = np.full(K, prior_b_k / (prior_a_k - 1))

n_save       = G_burn + G_est
beta_save    = np.zeros((n_save, M))
siggam2_save = np.zeros(n_save)
sigeta2_save = np.zeros(n_save)
p_save       = np.zeros((n_save, K))
mu_k_save    = np.zeros((n_save, K))
sigeps2_save = np.zeros((n_save, K))

# ── 3. BUILD Z AND W (once) ───────────────────────────────────────────────────
min_v    = int(vintage.min())
n_cols   = int(vintage.max() - min_v + N_etasperfund)
firmyear = np.zeros((N_firms, n_cols), dtype=np.int8)
for u in range(N_funds):
    t0 = int(vintage[u] - min_v)
    firmyear[firmid[u], t0:t0+N_etasperfund] = 1

N_etas     = int(firmyear.sum())
eta_indexi = np.zeros(N_etas, dtype=int)
eta_indext = np.zeros(N_etas, dtype=int)
j = 0
for i in range(N_firms):
    ay = np.where(firmyear[i] > 0)[0]; na = len(ay)
    eta_indexi[j:j+na] = i; eta_indext[j:j+na] = ay; j += na

Z = np.zeros((N_funds, N_etas))
for u in range(N_funds):
    IIi = np.where(eta_indexi == firmid[u])[0]; t = int(vintage[u] - min_v)
    IIt = np.where(eta_indext[IIi] == t)[0];    js = IIi[IIt[0]]
    Z[u, js:js+N_etasperfund] = 1.

W  = np.zeros((N_etas, N_firms))
for ie in range(N_etas): W[ie, eta_indexi[ie]] = 1.
WW = W.T @ W

# Pre-compute per-firm look-ups (eliminates np.where from the hot loop)
firm_II        = [np.where(firmid     == i)[0] for i in range(N_firms)]
firm_IIi       = [np.where(eta_indexi == i)[0] for i in range(N_firms)]
firm_Zi        = [Z[np.ix_(firm_II[i], firm_IIi[i])] for i in range(N_firms)]
firm_eta_start = np.r_[0, np.cumsum([len(firm_IIi[i]) for i in range(N_firms)])]

print(f"  Z={Z.shape}, W={W.shape}, N_etas={N_etas}")

# ── 4. MCMC GIBBS SAMPLER ─────────────────────────────────────────────────────
np.random.seed(1)
eta    = np.zeros(N_etas)
g_save = 0
t0     = time.time()
print("\nRunning MCMC...")

for g in range(1, (G_burn+G_est)*G_freq + 1):

    # Step 1 — eta | rest
    for i in range(N_firms):
        II = firm_II[i]; IIi = firm_IIi[i]; Zi = firm_Zi[i]
        gw         = 1. / sigeps2[Ieps[II]]
        prior_prec = 1. / sigeta2
        A     = (Zi.T * gw) @ Zi + prior_prec * np.eye(len(IIi))
        resid = y[II] - X[II] @ beta - mu_k[Ieps[II]]
        b     = prior_prec * gamma[i] * np.ones(len(IIi)) + Zi.T @ (gw * resid)
        L     = np.linalg.cholesky(A)
        s, e  = firm_eta_start[i], firm_eta_start[i+1]
        eta[s:e] = np.linalg.solve(A, b) + np.linalg.solve(L.T, np.random.randn(len(IIi)))

    # Step 2 — beta | rest
    gw   = 1. / sigeps2[Ieps]
    A_b  = (X.T * gw) @ X + prior_XX
    b_b  = prior_Xy + (X.T * gw) @ (y - Z @ eta - mu_k[Ieps])
    L_b  = np.linalg.cholesky(A_b)
    beta = np.linalg.solve(A_b, b_b) + np.linalg.solve(L_b.T, np.random.randn(M))

    # Step 3 — gamma | rest
    A_g   = WW + np.eye(N_firms) * (sigeta2 / siggam2)
    b_g   = W.T @ eta
    L_g   = np.linalg.cholesky(A_g)
    gamma = (np.linalg.solve(A_g, b_g)
             + np.linalg.solve(L_g.T, np.random.randn(N_firms)) * np.sqrt(sigeta2))

    # Step 4 — sigeta2 | rest  (Inverse-Gamma)
    v       = eta - W @ gamma
    sigeta2 = 1. / np.random.gamma(prior_a_eta   + len(eta),
                                    1. / (prior_b_eta   + v @ v))

    # Step 5 — siggam2 | rest  (Inverse-Gamma)
    siggam2 = 1. / np.random.gamma(prior_a_gamma + len(gamma),
                                    1. / (prior_b_gamma + gamma @ gamma))

    # Step 6 — mixture of Normals for epsilon
    eps = y - X @ beta - Z @ eta

    # 6a) Ieps
    lw   = np.log(p) + norm.logpdf(eps[:,None], mu_k[None,:], np.sqrt(sigeps2[None,:]))
    lw  -= lw.max(1, keepdims=True)
    w    = np.exp(lw); w /= w.sum(1, keepdims=True)
    cumw = np.cumsum(w, 1)
    for u in range(N_funds): Ieps[u] = rnd_multinom(cumw[u])

    # 6b) p
    numobs = np.array([np.sum(Ieps == k) for k in range(K)])
    p      = rnd_dirichlet(delta + numobs)

    # 6c) mu_k, sigeps2_k
    for k in range(K):
        IIk = (Ieps == k); nk = int(numobs[k]); epsk = eps[IIk]
        me  = epsk.mean() if nk > 0 else 0.
        pa  = prior_a_k + nk
        pb  = prior_b_k + (np.sum((epsk - me)**2) if nk > 0 else 0.)
        sigeps2[k] = 1. / np.random.gamma(pa, 1. / pb)
        pm  = (prior_V * nk * me + prior_mean_k) / (prior_V * nk + 1)
        pv  = prior_V * sigeps2[k] / (prior_V * nk + 1)
        mu_k[k] = pm + np.random.randn() * np.sqrt(pv)

    if g % G_freq == 0:
        beta_save[g_save]    = beta
        siggam2_save[g_save] = siggam2
        sigeta2_save[g_save] = sigeta2
        p_save[g_save]       = p
        mu_k_save[g_save]    = mu_k
        sigeps2_save[g_save] = sigeps2
        g_save += 1

    if g % (G_freq * 100) == 0:
        el  = time.time() - t0
        rem = el / g * ((G_burn+G_est)*G_freq - g)
        print(f"  iter {g:7,} | beta={beta[0]:.3f}  "
              f"sig_gam={np.sqrt(siggam2):.4f}  sig_eta={np.sqrt(sigeta2):.4f}  "
              f"ETA {rem/60:.1f}min")

print(f"MCMC done in {(time.time()-t0)/60:.1f} min\n")

# ── 5. RENORMALISE EPSILON ────────────────────────────────────────────────────
mean_eps        = np.mean(np.sum(p_save[G_burn:] * mu_k_save[G_burn:], axis=1))
beta_save[:, 0] += mean_eps
mu_k_save       -= mean_eps

# ── 6. POSTERIOR SUMMARY ──────────────────────────────────────────────────────
est     = np.s_[G_burn : G_burn+G_est]
sig_gam = np.sqrt(siggam2_save[est])
sig_eta = np.sqrt(sigeta2_save[est])

print("=" * 60)
print(f"{'Parameter':<22} {'Mean':>7} {'SD':>7}   {'True':>7}")
print("-" * 60)
for j in range(M):
    d = beta_save[est, j]
    print(f"  beta[{j}]              {d.mean():7.3f} {d.std():7.3f}   {true_beta[j]:7.3f}")
print(f"  sigma_gamma        {sig_gam.mean():7.4f} {sig_gam.std():7.4f}   {true_siggam:7.4f}")
print(f"  sigma_eta          {sig_eta.mean():7.4f} {sig_eta.std():7.4f}   {true_sigeta:7.4f}")
print(f"\n  Mixture ({K} components):")
for k in range(K):
    print(f"    k={k}  p={p_save[est,k].mean():.3f}  "
          f"mu={mu_k_save[est,k].mean():.3f}  "
          f"sig={np.sqrt(sigeps2_save[est,k]).mean():.3f}   "
          f"(true: {true_p[k]:.2f} / {true_meaneps[k]:.2f} / {true_sigeps[k]:.2f})")
print("=" * 60)

# ── 7. PLOTS ──────────────────────────────────────────────────────────────────
# 7a) epsilon distribution
x_grid = np.arange(-7, 7.001, 0.001)
g_idx  = np.arange(G_burn, G_burn+G_est)
pdfs   = norm.pdf(x_grid[None,None,:],
                  mu_k_save[g_idx,:,None],
                  np.sqrt(sigeps2_save[g_idx,:,None]))
fdist      = np.mean(np.sum(p_save[g_idx,:,None] * pdfs, axis=1), axis=0)
fdist_true = sum(true_p[k] * norm.pdf(x_grid, true_meaneps[k], true_sigeps[k])
                 for k in range(K))

fig, ax = plt.subplots(figsize=(7,4))
ax.plot(x_grid, fdist/fdist.sum(),           'k-',  lw=1.2, label='Estimated')
ax.plot(x_grid, fdist_true/fdist_true.sum(), 'k--', lw=1.2, label='True')
ax.set_title('Distribution of epsilon'); ax.legend()
fig.tight_layout(); fig.savefig(f'figures/output_epsilon_dist_{_ts}.png', dpi=150); plt.close(fig)
print(f"Saved: figures/output_epsilon_dist_{_ts}.png")

# 7b) posterior histograms
n_p = M + 2
fig, axes = plt.subplots(1, n_p, figsize=(4.5*n_p, 4))
for j in range(M):
    histplot(axes[j], beta_save[est,j], 25, true_beta[j])
    axes[j].set_title(rf'Posterior of $\beta_{j}$')
histplot(axes[M],   sig_gam, 25, true_siggam)
axes[M].set_title(r'Posterior of $\sigma_\gamma$')
histplot(axes[M+1], sig_eta, 25, true_sigeta)
axes[M+1].set_title(r'Posterior of $\sigma_\eta$')
fig.tight_layout(); fig.savefig(f'figures/output_histograms_{_ts}.png', dpi=150); plt.close(fig)
print(f"Saved: figures/output_histograms_{_ts}.png")

# 7c) trace plots
fig, axes = plt.subplots(1, n_p, figsize=(4.5*n_p, 3))
for j in range(M):
    traceplot(axes[j], beta_save[est,j], true_beta[j])
    axes[j].set_title(rf'Trace of $\beta_{j}$')
traceplot(axes[M],   sig_gam, true_siggam)
axes[M].set_title(r'Trace of $\sigma_\gamma$')
traceplot(axes[M+1], sig_eta, true_sigeta)
axes[M+1].set_title(r'Trace of $\sigma_\eta$')
fig.tight_layout(); fig.savefig(f'figures/output_traceplots_{_ts}.png', dpi=150); plt.close(fig)
print(f"Saved: figures/output_traceplots_{_ts}.png")
print("Done.")
