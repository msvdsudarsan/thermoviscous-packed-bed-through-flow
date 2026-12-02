"""Where does the four-parameter surrogate lose accuracy in the hot-wall heat flux theta'(1)?
Relative and absolute errors against the reference solver, binned by a = Pr*S (thermal Peclet number)."""
import numpy as np
from common import *
src = open(os.path.join(os.path.dirname(__file__), 'exp10_surrogate_uq.py')).read().split('lo = np.array([-1.8')[0]
exec(src)
lo = np.array([-1.8, 0.6, 0.7, 0.1]); hi = np.array([1.8, 2.9, 9.5, 3.9])
rng = np.random.default_rng(21); Q = lo + (hi - lo) * rng.random((4000, 4))
fs = qoi_surrogate(Q)[:, 2]; fr = qoi_reference(Q)[:, 2]
a = Q[:, 1] * Q[:, 0]; rel = np.abs(fs - fr) / np.abs(fr); ab = np.abs(fs - fr)
bins = [(-6, -3), (-3, -1), (-1, 0), (0, 1), (1, 2), (2, 3), (3, 5), (5, 11)]
rows = []
for lo_, hi_ in bins:
    m = (a >= lo_) & (a < hi_)
    if m.sum(): rows.append(dict(a_lo=lo_, a_hi=hi_, n=int(m.sum()), flux_median=float(np.median(fr[m])), rel_mean=float(rel[m].mean()),
                                  rel_p95=float(np.percentile(rel[m], 95)), rel_max=float(rel[m].max()), abs_mean=float(ab[m].mean())))
res = dict(n=len(Q), rows=rows, rel_mean=float(rel.mean()), rel_median=float(np.median(rel)), rel_p95=float(np.percentile(rel, 95)),
           rel_max=float(rel.max()), frac_above_10pct=float((rel > 0.1).mean()), abs_max=float(ab.max()),
           worst=dict(params=Q[np.argmax(rel)].tolist(), a=float(a[np.argmax(rel)]), flux_ref=float(fr[np.argmax(rel)]), flux_sur=float(fs[np.argmax(rel)])),
           corr_abs_err_with_a=float(np.corrcoef(ab, np.abs(a))[0, 1]))
save_json('heatflux_error.json', res)
for r in rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
print({k: v for k, v in res.items() if k not in ('rows',)})
