"""Sensitivity of the application to the viscosity used in the Darcy term:
dm = 0 (reference viscosity mu0, as in the main text) against dm = 1 (K mu(theta) u)."""
import numpy as np
from scipy.optimize import brentq
from common import *
from model import Params, reference_solution
from fem import solve_fem, evaluate
from pinn import rel_l2
from application import to_dimensionless, dimensional_results

def case(S, dm):
    p, info = to_dimensionless(S); p = p.but(dm=dm)
    s = reference_solution(p, n=4001, tol=1e-8)
    return p, info, s, dimensional_results(s, p, info)

out = {}
S0 = json.load(open(os.path.join(RES, 'application.json')))['S_star']
for dm in (0.0, 1.0):
    p, info, s, d = case(S0, dm)
    f = evaluate(solve_fem(p, 128), s['y'])
    Sst = brentq(lambda S: case(S, dm)[3]['q_hot'] - 5000.0, 0.5, 8.0, xtol=1e-6)
    out[f'dm{int(dm)}'] = dict(at_S0={k: float(v) for k, v in d.items()}, S_star=float(Sst),
                              fem128_err_u=rel_l2(f[0], s['u']), fem128_err_t=rel_l2(f[1], s['theta']))
a, b = out['dm0']['at_S0'], out['dm1']['at_S0']
out['relative_change'] = {k: b[k] / a[k] - 1 for k in ('U_mean', 'u_max', 'q_hot', 'v0', 'power', 'Nu_hot', 'Re_p')}
out['S_star_change'] = out['dm1']['S_star'] / out['dm0']['S_star'] - 1
# base-case effect (K = 2) for reference
bs = [reference_solution(Params(dm=dm)) for dm in (0.0, 1.0)]
out['base_case'] = dict(umax_dm0=float(bs[0]['u'].max()), umax_dm1=float(bs[1]['u'].max()),
                       relative_change=float(bs[1]['u'].max() / bs[0]['u'].max() - 1))
save_json('darcy_viscosity.json', out)
print(json.dumps({k: v for k, v in out.items() if k != 'dm0' and k != 'dm1'}, indent=1))
print({k: round(v, 5) for k, v in out['dm0']['at_S0'].items()}); print({k: round(v, 5) for k, v in out['dm1']['at_S0'].items()})
print(out['dm0']['S_star'], out['dm1']['S_star'], out['dm1']['fem128_err_u'], out['dm1']['fem128_err_t'])
