"""FEM (P2) errors for the regime-map cases, 128 and 512 elements, against the reference solver."""
import time
from common import *
from model import Params, reference_solution
from fem import solve_fem, evaluate
from pinn import rel_l2
from exp11b_regime_seeds import Ks, As, PR

rows = []
for K in Ks:
    for a in As:
        p = Params(S=a / PR, K=K, F=2.26 * K, G=K, beta=0.0675 * K, Pr=PR, Ec=0.0, alpha=0.2, lam=0.0)
        ref = reference_solution(p, n=4001)
        r = dict(K=K, a=a)
        for ne in (128, 512):
            t0 = time.time(); f = solve_fem(p, ne); t = time.time() - t0
            u, th = evaluate(f, ref['y'])
            r[f'fem{ne}'] = dict(err_u=rel_l2(u, ref['u']), err_t=rel_l2(th, ref['theta']), seconds=t)
        rows.append(r); print(r, flush=True)
save_json('regime_fem.json', rows)
