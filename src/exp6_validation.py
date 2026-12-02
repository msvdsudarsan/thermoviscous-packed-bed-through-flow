"""Verification against closed-form and manufactured solutions (reference solver, P2 FEM, PINN)."""
import time
import numpy as np
from common import *
from model import Params, reference_solution
from fem import solve_fem, evaluate
from pinn import train_forward, predict, rel_l2
from exact import exact_solution, exact_velocity_no_coupling, make_mms_source, mms_reference

N_SEEDS = 3
cases = {}

# case 1: alpha = F = lambda = Ec = 0, beta != 0 -> closed form for u and theta
p1 = Params(alpha=0, F=0, lam=0, Ec=0)
ex1 = exact_solution(p1)
# case 2: alpha = beta = F = 0 (lambda, Ec kept) -> closed form for u only
p2 = Params(alpha=0, beta=0, F=0)
ex2 = exact_velocity_no_coupling(p2)
# case 3: manufactured solution of the full nonlinear model
p3 = Params()
src3 = make_mms_source(p3)
y = np.linspace(0, 1, 2001)
u3, t3 = mms_reference(y)

def run(name, p, y, u_ex, t_ex, src=None):
    ref = reference_solution(p, src=src)
    r = dict(ref_err_u=rel_l2(ref['u'], u_ex), ref_err_t=rel_l2(ref['theta'], t_ex) if t_ex is not None else None)
    fem = []
    for ne in (4, 8, 16, 32, 64):
        f = solve_fem(p, ne, src=src)
        u, t = evaluate(f, ref['y'])
        fem.append(dict(ne=ne, err_u=rel_l2(u, u_ex), err_t=rel_l2(t, t_ex) if t_ex is not None else None))
    for i in range(1, len(fem)):
        fem[i]['rate_u'] = float(np.log2(fem[i - 1]['err_u'] / fem[i]['err_u']))
    r['fem'] = fem
    pin = []
    for seed in range(N_SEEDS):
        t0 = time.time()
        net, h, _ = train_forward(p, hard=True, rar=False, adam_iters=3000, lbfgs_iters=1000, seed=seed, src=src)
        u, t = predict(net, ref['y'])
        pin.append(dict(seed=seed, err_u=rel_l2(u, u_ex), err_t=rel_l2(t, t_ex) if t_ex is not None else None,
                        seconds=time.time() - t0))
        print(name, pin[-1], flush=True)
    r['pinn'] = pin
    cases[name] = r

run('closed_form_u_theta', p1, y, ex1['u'], ex1['theta'])
run('closed_form_u_only', p2, y, ex2['u'], None)
run('manufactured', p3, y, u3, t3, src=src3)
save_json('validation.json', cases)
for k, v in cases.items():
    print(k, 'ref', v['ref_err_u'], v['ref_err_t'], 'fem', [(d['ne'], round(d['err_u'], 10), round(d.get('rate_u', 0), 2)) for d in v['fem']])
