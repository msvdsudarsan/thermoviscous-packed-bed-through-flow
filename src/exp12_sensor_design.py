"""Information-guided measurement design for the identification of K and Pr.
Compares equispaced, random and greedy D- and c-optimal placements of 20 (u, theta) sensor locations
through the Cramer-Rao bound, and checks the best design by Monte Carlo (FEM forward model)."""
import numpy as np
from dataclasses import replace
from scipy.optimize import least_squares
from common import *
from model import Params
from fem import solve_fem, evaluate

NE, NPTS, PCT = 16, 20, 0.03
base = Params(); TRUE = np.array([base.K, base.Pr]); th0 = np.log(TRUE)
cand = np.linspace(0.01, 0.99, 99)


def fwd(t, y):
    p = replace(base, K=float(np.exp(t[0])), Pr=float(np.exp(t[1])))
    u, th = evaluate(solve_fem(p, NE), y)
    return np.concatenate([u, th])


clean = fwd(th0, cand)
su, st = PCT * np.abs(clean[:len(cand)]).max(), PCT * np.abs(clean[len(cand):]).max()
J = np.zeros((2 * len(cand), 2)); eps = 1e-4
for j in range(2):
    d = np.zeros(2); d[j] = eps
    J[:, j] = (fwd(th0 + d, cand) - fwd(th0 - d, cand)) / (2 * eps)
Ju, Jt = J[:len(cand)] / su, J[len(cand):] / st
fc = [np.outer(Ju[i], Ju[i]) + np.outer(Jt[i], Jt[i]) for i in range(len(cand))]     # information of one sensor


def crb(idx):
    F = sum(fc[i] for i in idx); C = np.linalg.inv(F)
    return float(np.sqrt(C[0, 0])), float(np.sqrt(C[1, 1])), float(np.linalg.det(F))


def greedy(kind, cap=None):
    idx, F = [], 1e-9 * np.eye(2)
    for _ in range(NPTS):
        best, bi = None, None
        for i in range(len(cand)):
            if cap is not None and idx.count(i) >= cap:
                continue
            G = F + fc[i]
            score = np.linalg.slogdet(G)[1] if kind == 'D' else -np.linalg.inv(G)[1, 1]
            if best is None or score > best: best, bi = score, i
        idx.append(bi); F = F + fc[bi]
    return idx


res = {}
eq = [int(round(x)) for x in np.linspace(0, len(cand) - 1, NPTS + 2)[1:-1]]
res['equispaced'] = dict(zip(['sd_logK', 'sd_logPr', 'det'], crb(eq)))
rng = np.random.default_rng(0)
rd = np.array([crb(rng.integers(0, len(cand), NPTS))[:2] for _ in range(1000)])
res['random'] = dict(sd_logK_median=float(np.median(rd[:, 0])), sd_logPr_median=float(np.median(rd[:, 1])),
                     sd_logPr_p05=float(np.percentile(rd[:, 1], 5)), sd_logPr_p95=float(np.percentile(rd[:, 1], 95)))
designs = {}
for kind, cap in (('D', None), ('c', None), ('c_cap2', 2)):
    idx = greedy(kind[0], cap)
    res[f'{kind}_optimal'] = dict(zip(['sd_logK', 'sd_logPr', 'det'], crb(idx)))
    res[f'{kind}_optimal']['locations'] = sorted(float(cand[i]) for i in set(idx))
    res[f'{kind}_optimal']['replicates'] = {f'{cand[i]:.2f}': idx.count(i) for i in set(idx)}
    designs[kind] = idx
print({k: {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a in ('sd_logK', 'sd_logPr', 'sd_logPr_median')} for k, v in res.items()}, flush=True)

# ---- Monte Carlo check: equispaced vs c-optimal (3 % noise); c-optimal = minimum variance of ln Pr
def mc(y, n=60):
    errs = []
    for k in range(n):
        r = np.random.default_rng(500 + k)
        c0 = fwd(th0, y)
        sd = np.r_[np.full(len(y), su), np.full(len(y), st)]
        data = c0 + sd * r.standard_normal(len(c0))
        f = lambda t: (fwd(t, y) - data) / sd
        x = least_squares(f, np.array([0.0, 0.4]), xtol=1e-8, ftol=1e-8).x
        errs.append(np.abs(np.exp(x) / TRUE - 1))
    e = np.array(errs); return dict(K_mean=float(e[:, 0].mean()), Pr_mean=float(e[:, 1].mean()), Pr_max=float(e[:, 1].max()), n=n)

y_eq = cand[eq]; y_A = np.array([cand[i] for i in designs['c_cap2']])
res['monte_carlo'] = dict(equispaced=mc(y_eq), c_optimal_cap2=mc(y_A))
print(res['monte_carlo'], flush=True)
save_json('sensor_design.json', res)
