import numpy as np, time
from common import *
from model import Params, reference_solution
from fem import solve_fem, evaluate
from pinn import train_forward, predict, rel_l2, residuals, pdict
import torch

N_SEEDS = 10

p = Params()
ref = reference_solution(p)
variants = {'Soft BC': dict(hard=False, rar=False), 'Hard BC': dict(hard=True, rar=False),
            'Hard BC + RAR': dict(hard=True, rar=True),
            'Hard BC, 180 uniform points': dict(hard=True, rar=False, n_col=180)}  # same point budget as RAR
import sys
CACHE = os.path.join(RES, 'forward10_cache.json')       # resumable: one entry per (variant, seed)
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
BUDGET = float(os.environ.get('BUDGET', '1e12')); T0 = time.time()
out, hists, best = {}, {}, {}
for name, kw in variants.items():
    eu, et, secs, ratios = [], [], [], []
    for seed in range(N_SEEDS):
        key = f'{name}|{seed}'
        if key not in cache:
            if time.time() - T0 > BUDGET:
                print('PARTIAL', len(cache), 'of', len(variants) * N_SEEDS, flush=True); sys.exit(0)
            t0 = time.time()
            net, h, yc = train_forward(p, adam_iters=3000, lbfgs_iters=1000, seed=seed, **kw)
            sec = time.time() - t0
            yy = torch.linspace(0, 1, 2001).reshape(-1, 1)
            ru, rt, _, _ = residuals(net, yy, pdict(p))
            rr = torch.sqrt(ru**2 + rt**2).detach().numpy().ravel()
            u, t = predict(net, ref['y'])
            rec = dict(eu=rel_l2(u, ref['u']), et=rel_l2(t, ref['theta']), sec=sec, ratio=float(rr.max() / rr.mean()))
            if seed == 0:
                rec.update(hist=[float(v) for v in h], u=u.tolist(), t=t.tolist())
            cache[key] = rec
            json.dump(cache, open(CACHE, 'w'))
            print(key, rec['eu'], rec['et'], sec, flush=True)
        r = cache[key]
        eu.append(r['eu']); et.append(r['et']); secs.append(r['sec']); ratios.append(r['ratio'])
        if seed == 0:
            hists[name] = r['hist']; best[name] = (np.array(r['u']), np.array(r['t']))
    out[name] = dict(err_u_mean=float(np.mean(eu)), err_u_std=float(np.std(eu)), err_u_all=eu,
                     err_t_mean=float(np.mean(et)), err_t_std=float(np.std(et)), err_t_all=et,
                     seconds_mean=float(np.mean(secs)), residual_max_over_mean=float(np.mean(ratios)),
                     residual_ratio_all=ratios)
f = solve_fem(p, 16)
u, t = evaluate(f, ref['y'])
out['FEM P2 (16 elements)'] = dict(err_u_mean=rel_l2(u, ref['u']), err_t_mean=rel_l2(t, ref['theta']), ndof=f['ndof'])
save_json('forward_pinn.json', out)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
ax[0].plot(ref['y'], ref['u'], 'k-', label='reference')
ax[0].plot(ref['y'][::100], best['Hard BC + RAR'][0][::100], 'ro', ms=3, label='PINN')
ax[0].plot(ref['y'][::100], u[::100], 'b^', ms=3, mfc='none', label='FEM')
ax[0].set_xlabel('$y$'); ax[0].set_ylabel('$u$'); ax[0].legend()
ax[1].plot(ref['y'], ref['theta'], 'k-')
ax[1].plot(ref['y'][::100], best['Hard BC + RAR'][1][::100], 'ro', ms=3)
ax[1].plot(ref['y'][::100], t[::100], 'b^', ms=3, mfc='none')
ax[1].set_xlabel('$y$'); ax[1].set_ylabel(r'$\theta$')
for name, h in hists.items():
    ax[2].semilogy(h, label=name)
ax[2].set_xlabel('Adam iteration'); ax[2].set_ylabel('loss'); ax[2].legend(fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'forward_pinn.pdf'))
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for name, (uu, tt) in best.items():
    ax.semilogy(ref['y'], np.abs(uu - ref['u']) + 1e-16, label=name)
ax.set_xlabel('$y$'); ax.set_ylabel(r'$|u_{PINN}-u_{ref}|$'); ax.legend(fontsize=6)
fig.savefig(os.path.join(FIG, 'pinn_abs_error.pdf'))
