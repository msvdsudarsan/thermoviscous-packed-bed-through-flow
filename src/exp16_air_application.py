"""Second application: air through a bed of glass spheres between two plates (h/d_p = 10, 30-50 C),
and a hand-checkable worked example for both applications.

Air properties come from CoolProp (Helmholtz-energy formulation of Lemmon et al. for air) at 1 atm; the bed
geometry and the driving pressure gradient are ASSUMED design inputs. The model keeps the density constant
(Boussinesq), which restricts the plate temperature difference to a few tens of kelvin for air."""
import time
import numpy as np
from scipy.optimize import brentq
from common import *
import application as app
from model import reference_solution
from fem import solve_fem, evaluate
from pinn import train_forward, predict, rel_l2

app.use_fluid('Air')
D = dict(Tc=30.0, Th=50.0, h=0.050, d_p=0.005, eps=0.38, dpdx=50.0, k_s=1.0, km='nominal', kfac=1.0, bfac=1.0)
Q_REQ = 200.0
N_SEEDS = 3

p0, info = app.to_dimensionless(0.0, D)
w = info['w']
out = dict(design=D, air_properties=w,
           derived=dict(k_m=info['k_m'], k_p=info['k_p'], c_F=info['c_F'], U_ref=info['U_ref'], alpha_fit_maxdev=info['alpha_fit_maxdev']),
           dimensionless={k: float(v) for k, v in p0.__dict__.items()})


def qhot(S):
    p, _ = app.to_dimensionless(S, D)
    return app.dimensional_results(reference_solution(p, n=4001), p, info, D)['q_hot']


sweep = []
for S in (0, 5, 10, 15, 20, 25, 30):
    p, _ = app.to_dimensionless(float(S), D)
    d = app.dimensional_results(reference_solution(p, n=4001), p, info, D)
    sweep.append(dict(S=float(S), **{k: float(v) for k, v in d.items()}))
out['sweep'] = sweep
S_star = brentq(lambda S: qhot(S) - Q_REQ, 0.5, 30.0, xtol=1e-6)
p, _ = app.to_dimensionless(S_star, D)
ref = reference_solution(p, n=4001)
dref = app.dimensional_results(ref, p, info, D)
out['S_star'] = S_star
out['params_star'] = {k: float(v) for k, v in p.__dict__.items()}
out['reference'] = {k: float(v) for k, v in dref.items()}
a = p.Pr * S_star
out['closed_form'] = dict(a=a, Nu=a / (1 - np.exp(-a)), rel_dev=abs(dref['Nu_hot'] / (a / (1 - np.exp(-a))) - 1))
print('S*', S_star, dref, out['closed_form'], flush=True)

fem_rows = []
for ne in (64, 128, 256, 512, 1024):
    t0 = time.time()
    f = solve_fem(p, ne)
    t = time.time() - t0
    u, th = evaluate(f, ref['y'])
    h_ = 1.0 / ne
    thn = f['theta'][-3:]
    dth = (thn[0] - 4 * thn[1] + 3 * thn[2]) / h_
    fem_rows.append(dict(ne=ne, err_u=rel_l2(u, ref['u']), err_theta=rel_l2(th, ref['theta']),
                         q_hot=float(info['k_m'] * info['dT'] / info['h'] * dth), seconds=t))
    print(fem_rows[-1], flush=True)
out['fem'] = fem_rows

import torch
torch.set_num_threads(1)
variants = {'plain': dict(), 'scaled': dict(scale_res=True),
            'scaled + exp. base': dict(scale_res=True, theta_a=float(p.Pr * p.S))}
pin = []
for vname, kw in variants.items():
    for seed in range(N_SEEDS):
        t0 = time.time()
        net, hist, _ = train_forward(p, hard=True, rar=False, n_col=300, adam_iters=4000, lbfgs_iters=1500, seed=seed, **kw)
        sec = time.time() - t0
        u, th = predict(net, ref['y'])
        dth = (th[-1] - th[-2]) / (ref['y'][-1] - ref['y'][-2])
        pin.append(dict(variant=vname, seed=seed, err_u=rel_l2(u, ref['u']), err_theta=rel_l2(th, ref['theta']),
                        q_hot=float(info['k_m'] * info['dT'] / info['h'] * dth), seconds=sec))
        print(pin[-1], flush=True)
out['pinn'] = pin

# ---- hand-checkable worked example (closed-form route) for both fluids
def worked(fluid, D_, q_req):
    app.use_fluid(fluid)
    p_, inf = app.to_dimensionless(0.0, D_)
    w_ = inf['w']
    dT = D_['Th'] - D_['Tc']
    km = inf['k_m']
    v00 = q_req / (w_['rho'] * w_['cp'] * dT)                 # step 1: sensible-heat estimate (a >> 1)
    # step 2: exact rule q = rho cp v0 dT / (1 - exp(-a)), a = rho cp v0 h / k_m, solved for v0
    v0 = brentq(lambda v: w_['rho'] * w_['cp'] * v * dT / (1 - np.exp(-w_['rho'] * w_['cp'] * v * D_['h'] / km)) - q_req,
                1e-3 * v00, v00, xtol=1e-14)
    S_ = w_['rho'] * v0 * D_['h'] / w_['mu']                  # step 3: through-flow parameter
    a_ = w_['mu'] * w_['cp'] / km * S_                        # step 4: Peclet number a = Pr_m S
    Nu_ = a_ / (1 - np.exp(-a_))                              # step 5: closed-form Nusselt number
    q_ = Nu_ * km * dT / D_['h']                              # step 6: heat flux back from Nu
    return dict(fluid=fluid, q_req=q_req, dT=dT, rho=w_['rho'], cp=w_['cp'], mu=w_['mu'], k=w_['k'], k_m=km, h=D_['h'],
                v0_estimate=v00, v0=v0, S=S_, Pr=w_['mu'] * w_['cp'] / km, a=a_, Nu=Nu_, q_check=q_)

import application as app2
out['worked'] = [worked('Water', app2.DESIGN, 5000.0), worked('Air', D, Q_REQ)]
save_json('air_application.json', out)
print(out['worked'])
