"""Use the 4-parameter parametric PINN for Sobol sensitivity, uncertainty propagation and a
heat-flux / wall-shear / pumping-power trade-off; verify against the reference solver and report
the break-even number of evaluations."""
import time
import numpy as np, torch
from common import *
from model import Params, reference_solution
from pinn import load_parametric

p0 = Params()
net = load_parametric(os.path.join(RES, 'parametric4.pt'))
train_seconds = json.load(open(os.path.join(RES, 'parametric_pinn_4d.json')))['train_seconds']
NAMES = net.names                      # ['S', 'Pr', 'K', 'beta']
QOI = ['u_max', 'flow_rate', 'heat_flux_hot', 'wall_shear_max']
YG = np.linspace(0, 1, 101)


def qoi_surrogate(Q, chunk=2000):
    """Q: (n, 4) parameter rows -> (n, 4) quantities of interest."""
    out = []
    ygt = torch.tensor(YG)
    for i in range(0, len(Q), chunk):
        q = torch.tensor(Q[i:i + chunk]); n = len(q)
        yy = ygt.repeat(n).reshape(-1, 1)
        qq = q.repeat_interleave(len(YG), 0)
        with torch.no_grad():
            u, th = net(torch.cat([yy, qq], 1))
        u = u.reshape(n, -1).numpy()
        # wall derivatives by autograd
        yw = torch.tensor([[0.0], [1.0]]).repeat(n, 1).requires_grad_(True)
        qw = q.repeat_interleave(2, 0)
        uw, tw = net(torch.cat([yw, qw], 1))
        du = torch.autograd.grad(uw.sum(), yw, retain_graph=True)[0].reshape(n, 2).detach().numpy()
        dt = torch.autograd.grad(tw.sum(), yw)[0].reshape(n, 2).detach().numpy()
        tw = tw.reshape(n, 2).detach().numpy()
        alpha = p0.alpha
        tau = np.maximum(np.abs(np.exp(-alpha * tw[:, 0]) * du[:, 0]), np.abs(np.exp(-alpha * tw[:, 1]) * du[:, 1]))
        out.append(np.stack([u.max(1), np.trapezoid(u, YG, axis=1), dt[:, 1], tau], 1))
    return np.concatenate(out)


def qoi_reference(Q):
    out = np.zeros((len(Q), 4))
    for i, row in enumerate(Q):
        p = p0.but(**dict(zip(NAMES, map(float, row))))
        s = reference_solution(p, n=101)
        m = np.exp(-p.alpha * s['theta'])
        tau = m * s['up']
        out[i] = [s['u'].max(), np.trapezoid(s['u'], s['y']), s['thp'][-1], max(abs(tau[0]), abs(tau[-1]))]
    return out


def sobol(fun, lo, hi, N, seed=0, Q_cache=None):
    rng = np.random.default_rng(seed)
    d = len(lo)
    A = lo + (hi - lo) * rng.random((N, d)); B = lo + (hi - lo) * rng.random((N, d))
    fA, fB = fun(A), fun(B)
    var = np.var(np.concatenate([fA, fB]), axis=0)
    S1, ST = np.zeros((d, fA.shape[1])), np.zeros((d, fA.shape[1]))
    for i in range(d):
        ABi = A.copy(); ABi[:, i] = B[:, i]
        f = fun(ABi)
        S1[i] = np.mean(fB * (f - fA), axis=0) / var          # Saltelli (2010)
        ST[i] = 0.5 * np.mean((fA - f)**2, axis=0) / var       # Jansen
    return S1, ST


lo = np.array([-1.8, 0.6, 0.7, 0.1]); hi = np.array([1.8, 2.9, 9.5, 3.9])
res = dict(names=NAMES, qoi=QOI, box=dict(lo=lo.tolist(), hi=hi.tolist()))

# ---- timing
Qt = lo + (hi - lo) * np.random.default_rng(5).random((2000, 4))
t0 = time.time(); fs = qoi_surrogate(Qt); t_sur = (time.time() - t0) / len(Qt)
t0 = time.time(); fr = qoi_reference(Qt[:200]); t_ref = (time.time() - t0) / 200
rel = np.abs(fs[:200] - fr) / np.abs(fr).clip(1e-9)
res['accuracy_qoi'] = {q: dict(mean_rel=float(rel[:, j].mean()), max_rel=float(rel[:, j].max())) for j, q in enumerate(QOI)}
res['timing'] = dict(surrogate_per_eval=t_sur, reference_per_eval=t_ref, train_seconds=train_seconds,
                     break_even_evals=float(train_seconds / (t_ref - t_sur)))
print(res['accuracy_qoi'], res['timing'], flush=True)

# ---- Sobol: reference vs surrogate on the same N = 1024 design, then surrogate with N = 16384
t0 = time.time(); S1r, STr = sobol(qoi_reference, lo, hi, 1024); t_sob_ref = time.time() - t0
S1s, STs = sobol(qoi_surrogate, lo, hi, 1024)
t0 = time.time(); S1b, STb = sobol(qoi_surrogate, lo, hi, 16384, seed=1); t_sob_big = time.time() - t0
res['sobol'] = dict(reference_N1024=dict(S1=S1r.tolist(), ST=STr.tolist(), seconds=t_sob_ref),
                    surrogate_N1024=dict(S1=S1s.tolist(), ST=STs.tolist()),
                    surrogate_N16384=dict(S1=S1b.tolist(), ST=STb.tolist(), seconds=t_sob_big),
                    max_abs_diff_ST_surrogate_vs_reference=float(np.abs(STs - STr).max()))
print('sobol ref ST\n', np.round(STr, 3), '\nsurr ST\n', np.round(STs, 3), flush=True)

# ---- uncertainty propagation around the base case (illustrative input ranges, independent uniform)
ulo = np.array([0.5, 0.6, 1.5, 0.7]); uhi = np.array([1.5, 0.9, 2.5, 1.3])
rng = np.random.default_rng(3)
Qu = ulo + (uhi - ulo) * rng.random((20000, 4))
fu = qoi_surrogate(Qu)
fr_u = qoi_reference(Qu[:1000])
stat = lambda f: dict(mean=f.mean(0).tolist(), sd=f.std(0).tolist(), p05=np.percentile(f, 5, 0).tolist(), p95=np.percentile(f, 95, 0).tolist())
res['uq'] = dict(input_lo=ulo.tolist(), input_hi=uhi.tolist(), surrogate_20000=stat(fu), reference_1000=stat(fr_u),
                 surrogate_same_1000=stat(fu[:1000]))

# ---- design trade-off (S and K are design variables, Pr and beta at base values)
rng = np.random.default_rng(9)
nd = 20000
D = np.stack([rng.uniform(-1.8, 1.8, nd), np.full(nd, 0.71), rng.uniform(0.7, 9.5, nd), np.full(nd, 1.0)], 1)
fd = qoi_surrogate(D)
def pareto(maximise, minimise):
    idx = np.argsort(-maximise); best = np.inf; keep = []
    for i in idx:
        if minimise[i] < best:
            best = minimise[i]; keep.append(i)
    return np.array(keep)
front_shear = pareto(fd[:, 2], fd[:, 3]); front_flow = pareto(fd[:, 2], fd[:, 1])
sel = lambda f: f[np.linspace(0, len(f) - 1, 8).astype(int)]
chk = {}
for name, f in (('shear', front_shear), ('flow', front_flow)):
    pick = sel(f); ref_f = qoi_reference(D[pick])
    chk[name] = dict(S=D[pick, 0].tolist(), K=D[pick, 2].tolist(), surrogate=fd[pick].tolist(), reference=ref_f.tolist(),
                     max_rel_err_heat_flux=float(np.max(np.abs(fd[pick, 2] - ref_f[:, 2]) / np.abs(ref_f[:, 2]))))
res['tradeoff'] = dict(n_designs=nd, front_shear_size=len(front_shear), front_flow_size=len(front_flow), check=chk)
save_json('uq_surrogate.json', res)

# ---- figure
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
w = 0.2; x = np.arange(4)
for j, q in enumerate(QOI):
    ax[0].bar(x + (j - 1.5) * w, STb[:, j], w, label=q.replace('_', ' '))
ax[0].set_xticks(x); ax[0].set_xticklabels(['$S$', 'Pr', '$K$', r'$\beta$']); ax[0].set_ylabel('total Sobol index'); ax[0].legend(fontsize=5)
sc = ax[1].scatter(fd[:, 3], fd[:, 2], c=D[:, 0], s=2, cmap='coolwarm')
ax[1].plot(fd[front_shear, 3], fd[front_shear, 2], 'k-', lw=1)
ax[1].set_xlabel('max wall shear'); ax[1].set_ylabel(r'hot-wall flux $\theta^\prime(1)$'); fig.colorbar(sc, ax=ax[1], label='$S$')
ax[2].hist(fu[:, 2], bins=40, density=True, color='gray'); ax[2].set_xlabel(r'hot-wall flux $\theta^\prime(1)$'); ax[2].set_ylabel('density')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'surrogate_uq.pdf'))
