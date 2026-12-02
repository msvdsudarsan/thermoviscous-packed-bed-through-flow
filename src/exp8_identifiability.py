"""Identifiability of K and Pr: Fisher information (Cramer-Rao bound), profile likelihood and a
Monte-Carlo check, with and without wall heat-flux data. The forward model is the P2 FEM solver."""
import time
import numpy as np
from dataclasses import replace
from scipy.optimize import least_squares
from common import *
from model import Params
from fem import solve_fem, evaluate

NE = 16
base = Params()
TRUE = np.array([base.K, base.Pr])
NPTS = 20
rng0 = np.random.default_rng(2026)


def forward(theta_log, p0, y, with_flux):
    p = replace(p0, K=float(np.exp(theta_log[0])), Pr=float(np.exp(theta_log[1])))
    f = solve_fem(p, NE)
    u, th = evaluate(f, y)
    out = [u, th]
    if with_flux:
        h = 1.0 / NE
        T = f['theta']
        out.append([(-3 * T[0] + 4 * T[1] - T[2]) / h, (T[-3] - 4 * T[-2] + 3 * T[-1]) / h])
    return np.concatenate([np.ravel(o) for o in out])


def noise_sd(clean, y, with_flux, pct):
    n = len(y)
    su = pct * np.max(np.abs(clean[:n])); st = pct * np.max(np.abs(clean[n:2 * n]))
    sd = np.r_[np.full(n, su), np.full(n, st)]
    if with_flux:
        sd = np.r_[sd, pct * np.abs(clean[2 * n:])]     # 3 % of each wall value
    return sd


def fisher(p0, y, with_flux, pct, eps=1e-4):
    th0 = np.log(np.array([p0.K, p0.Pr]))
    clean = forward(th0, p0, y, with_flux)
    sd = noise_sd(clean, y, with_flux, pct)
    J = np.zeros((len(clean), 2))
    for j in range(2):
        d = np.zeros(2); d[j] = eps
        J[:, j] = (forward(th0 + d, p0, y, with_flux) - forward(th0 - d, p0, y, with_flux)) / (2 * eps)
    Jw = J / sd[:, None]
    F = Jw.T @ Jw
    cov = np.linalg.inv(F)
    ev = np.linalg.eigvalsh(F)
    return dict(sd_logK=float(np.sqrt(cov[0, 0])), sd_logPr=float(np.sqrt(cov[1, 1])),
                corr=float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])), cond=float(ev[-1] / ev[0]))


def fit(data, sd, p0, y, with_flux, start=(0.0, 0.4), fixed_Pr=None):
    if fixed_Pr is None:
        fun = lambda t: (forward(t, p0, y, with_flux) - data) / sd
        r = least_squares(fun, np.array(start), method='lm' if False else 'trf', x_scale=1.0, xtol=1e-8, ftol=1e-8)
        return r.x, 2 * r.cost
    fun = lambda t: (forward(np.array([t[0], np.log(fixed_Pr)]), p0, y, with_flux) - data) / sd
    r = least_squares(fun, np.array([start[0]]), xtol=1e-8, ftol=1e-8)
    return r.x, 2 * r.cost


res = {}
y_eq = np.linspace(0, 1, NPTS + 2)[1:-1]
# ---- (1) Cramer-Rao bounds at the base case, equispaced design
for pct in (0.01, 0.03):
    for flux in (False, True):
        res[f'crb_noise{int(pct*100)}_{"flux" if flux else "fields"}'] = fisher(base, y_eq, flux, pct)
print({k: (round(v['sd_logK'], 4), round(v['sd_logPr'], 4), round(v['corr'], 2)) for k, v in res.items()}, flush=True)

# ---- (2) how identifiability of Pr depends on the through-flow parameter S (3 % noise)
sweepS = {}
for S in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
    p = replace(base, S=S)
    try:
        sweepS[str(S)] = dict(fields=fisher(p, y_eq, False, 0.03), flux=fisher(p, y_eq, True, 0.03))
    except np.linalg.LinAlgError:
        sweepS[str(S)] = None
res['crb_vs_S'] = sweepS
print({k: (None if v is None else (round(v['fields']['sd_logPr'], 3), round(v['flux']['sd_logPr'], 3))) for k, v in sweepS.items()}, flush=True)

# ---- (3) profile likelihood on one noisy data set (3 %)
rng = np.random.default_rng(7)
y_d = np.sort(rng.uniform(0.02, 0.98, NPTS))
profiles = {}
th_true = np.log(TRUE)
for flux in (False, True):
    clean = forward(th_true, base, y_d, flux)
    sd = noise_sd(clean, y_d, flux, 0.03)
    data = clean + sd * rng.standard_normal(len(clean))
    x_hat, chi_min = fit(data, sd, base, y_d, flux)
    grid = np.exp(np.linspace(np.log(0.25), np.log(3.0), 25))
    prof = []
    for Pr in grid:
        _, chi = fit(data, sd, base, y_d, flux, start=(x_hat[0], 0.0), fixed_Pr=Pr)
        prof.append(chi - chi_min)
    prof = np.array(prof)
    ok = grid[prof < 3.84]
    profiles['flux' if flux else 'fields'] = dict(Pr_hat=float(np.exp(x_hat[1])), K_hat=float(np.exp(x_hat[0])),
        grid=grid.tolist(), dchi2=prof.tolist(), ci95=[float(ok.min()), float(ok.max())])
    print('profile', flux, profiles['flux' if flux else 'fields']['Pr_hat'], profiles['flux' if flux else 'fields']['ci95'], flush=True)
res['profile'] = profiles

# ---- (4) Monte Carlo at 3 % noise
NMC = 200
mc = {}
for flux in (False, True):
    errs = []
    t0 = time.time()
    for k in range(NMC):
        r = np.random.default_rng(1000 + k)
        yk = np.sort(r.uniform(0.02, 0.98, NPTS))
        clean = forward(th_true, base, yk, flux)
        sd = noise_sd(clean, yk, flux, 0.03)
        data = clean + sd * r.standard_normal(len(clean))
        x, _ = fit(data, sd, base, yk, flux, start=(np.log(1.0), np.log(1.5)))
        errs.append(np.abs(np.exp(x) / TRUE - 1))
    errs = np.array(errs)
    mc['flux' if flux else 'fields'] = dict(K_mean=float(errs[:, 0].mean()), K_max=float(errs[:, 0].max()),
        Pr_mean=float(errs[:, 1].mean()), Pr_max=float(errs[:, 1].max()), n=NMC, seconds=time.time() - t0)
    print('mc', flux, mc['flux' if flux else 'fields'], flush=True)
res['monte_carlo'] = mc
save_json('identifiability.json', res)

# ---- figure
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
for key, lab, st in (('fields', '$u,\\theta$ data', 'k-'), ('flux', '$u,\\theta$ + wall flux', 'r--')):
    ax[0].plot(profiles[key]['grid'], profiles[key]['dchi2'], st, label=lab)
ax[0].axhline(3.84, color='gray', lw=0.7); ax[0].axvline(TRUE[1], color='b', lw=0.7, ls=':')
ax[0].set_xscale('log'); ax[0].set_ylim(0, 12); ax[0].set_xlabel('Pr'); ax[0].set_ylabel('profile $\\Delta\\chi^2$'); ax[0].legend(fontsize=6)
Ss = [float(s) for s, v in sweepS.items() if v]
ax[1].semilogy(Ss, [sweepS[str(s)]['fields']['sd_logPr'] for s in Ss], 'k-o', ms=3, label='$u,\\theta$')
ax[1].semilogy(Ss, [sweepS[str(s)]['flux']['sd_logPr'] for s in Ss], 'r--s', ms=3, label='+ wall flux')
ax[1].set_xlabel('$S$'); ax[1].set_ylabel('Cram\\\'er-Rao s.d. of ln Pr'); ax[1].legend(fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'identifiability.pdf'))
