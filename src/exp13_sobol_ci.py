"""Sobol indices with independent seeds and bootstrap confidence intervals.
Surrogate: N = 16384, five independent seeds. Reference solver: N = 1024 (one seed), same estimators.
First-order index: Saltelli (2010) estimator; total index: Jansen estimator."""
import sys, time
import numpy as np
from common import *
src = open(os.path.join(os.path.dirname(__file__), 'exp10_surrogate_uq.py')).read().split('lo = np.array([-1.8')[0]
exec(src)       # defines net, qoi_surrogate, qoi_reference, QOI, NAMES
lo = np.array([-1.8, 0.6, 0.7, 0.1]); hi = np.array([1.8, 2.9, 9.5, 3.9])
MODE = os.environ.get('MODE', 'sur')

def arrays(fun, N, seed):
    rng = np.random.default_rng(seed)
    A = lo + (hi - lo) * rng.random((N, 4)); B = lo + (hi - lo) * rng.random((N, 4))
    fA, fB = fun(A), fun(B); fAB = []
    for i in range(4):
        ABi = A.copy(); ABi[:, i] = B[:, i]; fAB.append(fun(ABi))
    return fA, fB, np.array(fAB)

def indices(fA, fB, fAB, idx=None):
    if idx is not None: fA, fB, fAB = fA[idx], fB[idx], fAB[:, idx]
    var = np.var(np.concatenate([fA, fB]), axis=0)
    S1 = np.mean(fB[None] * (fAB - fA[None]), axis=1) / var
    ST = 0.5 * np.mean((fA[None] - fAB) ** 2, axis=1) / var
    return S1, ST

def boot(fA, fB, fAB, nb=300, seed=0):
    r = np.random.default_rng(seed); N = len(fA); res = []
    for _ in range(nb): res.append(indices(fA, fB, fAB, r.integers(0, N, N)))
    S1 = np.array([x[0] for x in res]); ST = np.array([x[1] for x in res])
    return np.percentile(S1, [2.5, 97.5], axis=0), np.percentile(ST, [2.5, 97.5], axis=0)

if MODE == 'sur':
    out = dict(qoi=QOI, names=NAMES, N=16384, seeds=[], S1=[], ST=[], ci=None)
    for seed in range(5):
        fA, fB, fAB = arrays(qoi_surrogate, 16384, 100 + seed)
        S1, ST = indices(fA, fB, fAB); out['S1'].append(S1.tolist()); out['ST'].append(ST.tolist()); out['seeds'].append(100 + seed)
        if seed == 0:
            c1, cT = boot(fA, fB, fAB); out['ci'] = dict(S1=c1.tolist(), ST=cT.tolist())
        print('seed', seed, 'done', flush=True)
    S1a, STa = np.array(out['S1']), np.array(out['ST'])
    out['summary'] = dict(S1_mean=S1a.mean(0).tolist(), S1_sd=S1a.std(0, ddof=1).tolist(), ST_mean=STa.mean(0).tolist(), ST_sd=STa.std(0, ddof=1).tolist(),
                          sumS1_mean=S1a.sum(1).mean(0).tolist(), sumST_mean=STa.sum(1).mean(0).tolist())
    save_json('sobol_surrogate_ci.json', out)
else:
    t0 = time.time(); fA, fB, fAB = arrays(qoi_reference, 1024, 7)
    S1, ST = indices(fA, fB, fAB); c1, cT = boot(fA, fB, fAB)
    out = dict(qoi=QOI, names=NAMES, N=1024, seconds=time.time() - t0, S1=S1.tolist(), ST=ST.tolist(), ci=dict(S1=c1.tolist(), ST=cT.tolist()),
               sumS1=S1.sum(0).tolist(), sumST=ST.sum(0).tolist())
    save_json('sobol_reference_ci.json', out)
print('done', MODE)
