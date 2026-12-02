"""Journal figures (Fig1-Fig7): vector PDF/EPS, 8.5 or 17 cm wide, no grids, colour, colour-blind-safe palette, panel letters.
Cheap data are recomputed or read from results/; the neural-network predictions of Figs. 2 and 3 are retrained
(seed 0) and cached in results/figure_cache.npz so that the script can be resumed."""
import time
import numpy as np
import torch
from common import *
from model import Params, reference_solution
from fem import solve_fem, evaluate
from pinn import train_forward, predict

OUT = os.path.join(FIG, 'journal'); os.makedirs(OUT, exist_ok=True)
CM = 1 / 2.54; W1, W2 = 8.1 * CM, 16.9 * CM
CACHE = os.path.join(RES, 'figure_cache.npz')
cache = dict(np.load(CACHE, allow_pickle=True)) if os.path.exists(CACHE) else {}
def save_cache(): np.savez(CACHE, **cache)
def tag(ax, c, x=None, y=None): ax.set_title(f'({c})', loc='left', fontweight='bold', fontsize=8, pad=3)
def finish(fig, name):
    for ext in ('pdf', 'eps'): fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches=None)
    plt.close(fig)

# ---------------- Fig1: FEM convergence
rows = json.load(open(os.path.join(RES, 'fem_convergence.json')))
h = np.array([1.0 / r['ne'] for r in rows])
fig, ax = plt.subplots(figsize=(W1, 2.4), layout='constrained')
ax.loglog(h, [r['err_u'] for r in rows], 'o-', color='#0072B2', ms=3.5, label=r'$u$')
ax.loglog(h, [r['err_theta'] for r in rows], 's--', color='#D55E00', mfc='white', ms=3.5, label=r'$\theta$')
ax.loglog(h, 3e1 * h**3, 'k:', lw=0.8, label=r'$O(h^3)$')
ax.set_xlabel('Mesh size $h$'); ax.set_ylabel('Relative $L^2$ error'); ax.legend(loc='lower right')
finish(fig, 'Fig1')

# ---------------- Fig2: application
a = json.load(open(os.path.join(RES, 'application.json')))
from application import to_dimensionless
Sst = a['S_star']; p, info = to_dimensionless(Sst); ref = reference_solution(p, n=4001)
if 'fig2_u' not in cache:
    net, hist, _ = train_forward(p, hard=True, rar=False, n_col=300, adam_iters=4000, lbfgs_iters=1500, seed=0,
                                 scale_res=True, theta_a=float(p.Pr * p.S))
    u, th = predict(net, ref['y']); cache['fig2_u'], cache['fig2_t'] = u, th; save_cache()
uf, tf = evaluate(solve_fem(p, 256), ref['y'])
yy = ref['y'] * info['h'] * 1e3; sk = slice(0, None, 200)
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.4), layout='constrained')
ax[0].plot(yy, info['U_ref'] * ref['u'] * 1e3, 'k-', label='Reference')
ax[0].plot(yy[sk], info['U_ref'] * cache['fig2_u'][sk] * 1e3, 'o', color='#D55E00', mfc='white', ms=3.5, label='PINN')
ax[0].plot(yy[sk], info['U_ref'] * uf[sk] * 1e3, '^', color='#0072B2', ms=3.5, label='FEM 256')
ax[0].set_xlabel('$y$ (mm)'); ax[0].set_ylabel('Velocity (mm s$^{-1}$)'); ax[0].legend(loc='lower center'); tag(ax[0], 'a')
Tc, dT = 30.0, info['dT']
ax[1].plot(yy, Tc + dT * ref['theta'], 'k-'); ax[1].plot(yy[sk], Tc + dT * cache['fig2_t'][sk], 'o', color='#D55E00', mfc='white', ms=3.5)
ax[1].plot(yy[sk], Tc + dT * tf[sk], '^', color='#0072B2', ms=3.5); ax[1].set_xlabel('$y$ (mm)'); ax[1].set_ylabel('Temperature ($^\\circ$C)'); tag(ax[1], 'b', y=0.9)
Sv = [r['S'] for r in a['sweep']]; qh = [r['q_hot'] for r in a['sweep']]
ax[2].plot(Sv, qh, '-o', color='#009E73', ms=3); ax[2].axhline(5000, color='#D55E00', ls='--', lw=0.8); ax[2].axvline(Sst, color='k', ls=':', lw=0.8)
ax[2].set_xlabel('$S$'); ax[2].set_ylabel('Hot-plate heat flux (W m$^{-2}$)'); tag(ax[2], 'c')
finish(fig, 'Fig2')

# ---------------- Fig3: forward problem
p0 = Params(); r0 = reference_solution(p0)
variants = {'Soft BC': dict(hard=False, rar=False), 'Hard BC': dict(hard=True, rar=False), 'Hard BC + RAR': dict(hard=True, rar=True)}
for name, kw in variants.items():
    if f'fig3_{name}_u' not in cache:
        net, hist, _ = train_forward(p0, adam_iters=3000, lbfgs_iters=1000, seed=0, **kw)
        u, th = predict(net, r0['y']); cache[f'fig3_{name}_u'], cache[f'fig3_{name}_t'], cache[f'fig3_{name}_h'] = u, th, np.array(hist); save_cache()
f16 = solve_fem(p0, 16); uf, tf = evaluate(f16, r0['y']); sk = slice(0, None, 100)
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.4), layout='constrained')
ax[0].plot(r0['y'], r0['u'], 'k-', label='Reference'); ax[0].plot(r0['y'][sk], cache['fig3_Hard BC + RAR_u'][sk], 'o', color='#D55E00', mfc='white', ms=3.5, label='PINN')
ax[0].plot(r0['y'][sk], uf[sk], '^', color='#0072B2', ms=3, label='FEM 16'); ax[0].set_xlabel('$y$'); ax[0].set_ylabel('$u$'); ax[0].legend(loc='lower center'); tag(ax[0], 'a')
ax[1].plot(r0['y'], r0['theta'], 'k-'); ax[1].plot(r0['y'][sk], cache['fig3_Hard BC + RAR_t'][sk], 'o', color='#D55E00', mfc='white', ms=3.5)
ax[1].plot(r0['y'][sk], tf[sk], '^', color='#0072B2', ms=3); ax[1].set_xlabel('$y$'); ax[1].set_ylabel(r'$\theta$'); tag(ax[1], 'b')
for name in variants: ax[2].semilogy(cache[f'fig3_{name}_h'], label=name)
ax[2].set_xlabel('Adam iteration'); ax[2].set_ylabel('Loss'); ax[2].legend(loc='upper right', fontsize=7); tag(ax[2], 'c', y=0.05)
finish(fig, 'Fig3')

# ---------------- Fig4: parameter study (reference solver)
studies = {'S': [-2, -1, 0, 1, 2], 'K': [0, 2, 5, 10], 'F': [0, 0.5, 1, 2], 'Pr': [0.71, 3.0, 7.0],
           'Ec': [0, 0.1, 0.5, 1.0], 'alpha': [0, 0.2, 0.5, 1.0], 'lam': [0, 0.2, 0.5, 1.0], 'beta': [0, 1, 2, 4]}
lab = {'S': 'S', 'K': 'K', 'F': 'F', 'Pr': r'\mathrm{Pr}', 'Ec': r'\mathrm{Ec}', 'alpha': r'\alpha', 'lam': r'\lambda', 'beta': r'\beta'}
fig, axes = plt.subplots(4, 4, figsize=(W2, 6.9), layout='constrained'); letters = 'abcdefghijklmnop'
for i, (k, vals) in enumerate(studies.items()):
    au, at = axes[i // 2][(i % 2) * 2], axes[i // 2][(i % 2) * 2 + 1]
    for v in vals:
        s = reference_solution(p0.but(**{k: float(v)}), n=401)
        au.plot(s['y'], s['u'], label=f'${lab[k]}={v}$'); at.plot(s['y'], s['theta'])
    au.set_ylabel('$u$'); at.set_ylabel(r'$\theta$'); au.legend(fontsize=7, handlelength=1.6, labelspacing=0.2, loc='best')
    for ax_, c in ((au, letters[2 * i]), (at, letters[2 * i + 1])): ax_.set_xlabel('$y$'); tag(ax_, c, y=0.88, x=0.78 if ax_ is at else 0.78)
finish(fig, 'Fig4')

# ---------------- Fig5: identifiability
d = json.load(open(os.path.join(RES, 'identifiability.json')))
fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5), layout='constrained')
for key, lab_, st in (('fields', 'Fields only', '-'), ('flux', 'Fields + wall flux', '--')):
    ax[0].plot(d['profile'][key]['grid'], d['profile'][key]['dchi2'], st, label=lab_)
ax[0].axhline(3.84, color='#009E73', lw=0.8); ax[0].axvline(0.71, color='k', ls=':', lw=0.8)
ax[0].set_xscale('log'); ax[0].set_xticks([0.3, 1, 3]); ax[0].set_xticklabels(['0.3', '1', '3']); ax[0].minorticks_off(); ax[0].set_ylim(0, 12); ax[0].set_xlabel('Pr'); ax[0].set_ylabel(r'Profile $\Delta\chi^2$'); ax[0].legend(loc='lower right'); tag(ax[0], 'a')
Ss = [float(s) for s, v in d['crb_vs_S'].items() if v]
ax[1].semilogy(Ss, [d['crb_vs_S'][str(s)]['fields']['sd_logPr'] for s in Ss], 'o-', color='#0072B2', ms=3.5, label='Fields only')
ax[1].semilogy(Ss, [d['crb_vs_S'][str(s)]['flux']['sd_logPr'] for s in Ss], 's--', color='#D55E00', mfc='white', ms=3.5, label='Fields + wall flux')
ax[1].set_xlabel('$S$'); ax[1].set_ylabel(r'Cram\'er-Rao s.d. of $\ln\mathrm{Pr}$'.replace("\\'", "\u00e9") if False else 'Cram\u00e9r\u2013Rao s.d. of ln Pr'); ax[1].legend(loc='upper right'); tag(ax[1], 'b')
finish(fig, 'Fig5')

# ---------------- Fig6: two-parameter surrogate error
q = json.load(open(os.path.join(RES, 'parametric_pinn.json')))['rows']
E = np.array([[r['err_u'] for r in q[i * 5:(i + 1) * 5]] for i in range(5)]); Sg = np.linspace(-1.8, 1.8, 5); Pg = np.linspace(0.7, 2.8, 5)
fig, ax = plt.subplots(figsize=(W1, 2.6), layout='constrained')
dP, dS = (Pg[1] - Pg[0]) / 2, (Sg[1] - Sg[0]) / 2
im = ax.pcolormesh(np.r_[Pg - dP, Pg[-1] + dP], np.r_[Sg - dS, Sg[-1] + dS], E, cmap='viridis', edgecolors='face', linewidth=0)
ax.set_xlabel('Pr'); ax.set_ylabel('$S$'); cb = fig.colorbar(im, ax=ax); cb.set_label('Relative $L^2$ error in $u$')
finish(fig, 'Fig6')

# ---------------- Fig7: surrogate analysis
src = open(os.path.join(os.path.dirname(__file__), 'exp10_surrogate_uq.py')).read().split('lo = np.array([-1.8')[0]
exec(src)      # defines net, qoi_surrogate, QOI, ...
u10 = json.load(open(os.path.join(RES, 'uq_surrogate.json')))
ST = np.array(u10['sobol']['surrogate_N16384']['ST'])
rng = np.random.default_rng(9); nd = 20000
D = np.stack([rng.uniform(-1.8, 1.8, nd), np.full(nd, 0.71), rng.uniform(0.7, 9.5, nd), np.full(nd, 1.0)], 1); fd = qoi_surrogate(D)
idx = np.argsort(-fd[:, 2]); best = np.inf; keep = []
for i in idx:
    if fd[i, 3] < best: best = fd[i, 3]; keep.append(i)
rng = np.random.default_rng(3)
ulo = np.array([0.5, 0.6, 1.5, 0.7]); uhi = np.array([1.5, 0.9, 2.5, 1.3]); fu = qoi_surrogate(ulo + (uhi - ulo) * rng.random((20000, 4)))
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.6), layout='constrained')
hatch = ['', '', '', '']; shade = ['#0072B2', '#E69F00', '#D55E00', '#009E73']; names = ['Peak velocity', 'Flow rate', 'Heat flux', 'Wall shear']
for j in range(4): ax[0].bar(np.arange(4) + (j - 1.5) * 0.2, ST[:, j], 0.2, color=shade[j], edgecolor='k', hatch=hatch[j], lw=0.6, label=names[j])
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(['$S$', 'Pr', '$K$', r'$\beta$']); ax[0].set_ylabel('Total Sobol index'); ax[0].legend(fontsize=7, loc='upper right'); tag(ax[0], 'a', x=0.03)
sub = np.random.default_rng(1).choice(nd, 3000, replace=False)
sc = ax[1].scatter(fd[sub, 3], fd[sub, 2], c=D[sub, 0], s=2, cmap='viridis'); ax[1].plot(fd[keep, 3], fd[keep, 2], '-', color='#D55E00', lw=1.4)
ax[1].set_xlabel('Maximum wall shear'); ax[1].set_ylabel(r"Hot-wall heat flux $\theta\prime(1)$"); cb = fig.colorbar(sc, ax=ax[1]); cb.set_label('$S$'); tag(ax[1], 'b', x=0.03)
ax[2].hist(fu[:, 2], bins=40, density=True, color='#56B4E9', edgecolor='#0072B2', lw=0.4); ax[2].set_xlabel(r"Hot-wall heat flux $\theta\prime(1)$"); ax[2].set_ylabel('Probability density'); tag(ax[2], 'c', x=0.03)
finish(fig, 'Fig7')
print('figures written to', OUT)
