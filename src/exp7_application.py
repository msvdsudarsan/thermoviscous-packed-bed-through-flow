"""Application: heat removal by through-flow in a water-saturated bed of glass spheres (h/d_p = 10).
Dimensional inputs -> dimensionless parameters -> reference / FEM / PINN -> design answer."""
import time
import numpy as np
from scipy.optimize import brentq
from common import *
from model import Params, reference_solution
from fem import solve_fem, evaluate
from pinn import train_forward, predict, rel_l2
from application import DESIGN, to_dimensionless, dimensional_results

Q_REQ = 5000.0          # required hot-plate heat flux, W/m^2 (design target chosen for the example)
N_SEEDS = 3

p0, info = to_dimensionless(0.0)
w = info['w']
out = dict(design=DESIGN, water_properties=w,
           derived=dict(k_m=info['k_m'], k_p=info['k_p'], c_F=info['c_F'], U_ref=info['U_ref'], alpha_fit_maxdev=info['alpha_fit_maxdev']),
           dimensionless={k: float(v) for k, v in p0.__dict__.items()})

def qhot(S):
    p, _ = to_dimensionless(S)
    s = reference_solution(p, n=4001)
    return dimensional_results(s, p, info)['q_hot']

# ---- sweep over S
sweep = []
for S in np.arange(0, 8.5, 0.5):
    p, _ = to_dimensionless(float(S))
    s = reference_solution(p, n=4001)
    d = dimensional_results(s, p, info)
    sweep.append(dict(S=float(S), **{k: float(v) for k, v in d.items()}))
out['sweep'] = sweep

# ---- design question: smallest S giving q_hot >= Q_REQ
S_star = brentq(lambda S: qhot(S) - Q_REQ, 0.5, 8.0, xtol=1e-6)
p, _ = to_dimensionless(S_star)
ref = reference_solution(p, n=4001)
dref = dimensional_results(ref, p, info)
out['S_star'] = S_star
out['params_star'] = {k: float(v) for k, v in p.__dict__.items()}
out['reference'] = {k: float(v) for k, v in dref.items()}
print('S*', S_star, dref, flush=True)

# ---- FEM
fem_rows = []
for ne in (64, 128, 256, 512, 1024):
    t0 = time.time()
    f = solve_fem(p, ne)
    t = time.time() - t0
    u, th = evaluate(f, ref['y'])
    # wall heat flux from the FEM solution: derivative of the quadratic interpolant at y = 1
    h_ = 1.0 / ne
    thn = f['theta'][-3:]
    dth = (thn[0] - 4 * thn[1] + 3 * thn[2]) / h_   # P2 derivative at the right end node
    fem_rows.append(dict(ne=ne, ndof=f['ndof'], err_u=rel_l2(u, ref['u']), err_theta=rel_l2(th, ref['theta']),
                         q_hot=float(info['k_m'] * info['dT'] / info['h'] * dth), seconds=t))
    print(fem_rows[-1], flush=True)
out['fem'] = fem_rows

# ---- PINN (three variants, three seeds each)
variants = {'plain': dict(), 'scaled': dict(scale_res=True),
            'scaled + exp. base': dict(scale_res=True, theta_a=float(p.Pr * p.S))}
pin = []
best = None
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
        if vname == 'scaled + exp. base' and seed == 0:
            best = (u, th)
out['pinn'] = pin
save_json('application.json', out)

# ---- figure
Sv = np.array([r['S'] for r in sweep])
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
yy = ref['y'] * info['h'] * 1e3
ax[0].plot(yy, info['U_ref'] * ref['u'] * 1e3, 'k-', label='reference')
ax[0].plot(yy[::200], info['U_ref'] * best[0][::200] * 1e3, 'ro', ms=3, label='PINN')
f = solve_fem(p, 256); uf, tf = evaluate(f, ref['y'])
ax[0].plot(yy[::200], info['U_ref'] * uf[::200] * 1e3, 'b^', ms=3, mfc='none', label='FEM (256)')
ax[0].set_xlabel('$y$ (mm)'); ax[0].set_ylabel('velocity (mm/s)'); ax[0].legend(fontsize=6)
ax[1].plot(yy, DESIGN['Tc'] + info['dT'] * ref['theta'], 'k-')
ax[1].plot(yy[::200], DESIGN['Tc'] + info['dT'] * best[1][::200], 'ro', ms=3)
ax[1].plot(yy[::200], DESIGN['Tc'] + info['dT'] * tf[::200], 'b^', ms=3, mfc='none')
ax[1].set_xlabel('$y$ (mm)'); ax[1].set_ylabel('temperature ($^\\circ$C)')
ax[2].plot(Sv, [r['q_hot'] for r in sweep], 'k-o', ms=3)
ax[2].axhline(Q_REQ, color='r', ls='--', lw=0.8); ax[2].axvline(S_star, color='r', ls=':', lw=0.8)
ax[2].set_xlabel('$S$'); ax[2].set_ylabel('hot-plate heat flux (W/m$^2$)')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'application.pdf'))
