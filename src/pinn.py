"""Physics-informed neural network (PINN) for the extended thermo-viscous channel flow.

Three things are implemented here:
  * forward PINN with soft or hard boundary conditions, optional residual based
    adaptive refinement (RAR) of collocation points and an L-BFGS polishing stage;
  * inverse PINN that recovers K and Pr from sparse noisy measurements;
  * a parametric PINN taking (y, S, Pr) as input, used as a surrogate model.
"""
import numpy as np
import torch
import torch.nn as nn
from model import Params

torch.set_default_dtype(torch.float64)


class Net(nn.Module):
    def __init__(self, in_dim=1, width=40, depth=4, hard=True, theta_a=None):
        super().__init__()
        self.theta_a = theta_a   # optional exponential base profile for thin thermal layers
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers.append(nn.Linear(d, 2))
        self.f = nn.Sequential(*layers)
        self.hard = hard
        for m in self.f:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        y = x[:, :1]
        out = self.f(x)
        if self.hard:   # satisfies u(0)=u(1)=0, theta(0)=0, theta(1)=1 exactly
            b = y * (1 - y)
            base = torch.expm1(self.theta_a * y) / float(np.expm1(self.theta_a)) if self.theta_a else y
            return b * out[:, :1], base + b * out[:, 1:]
        return out[:, :1], out[:, 1:]


def _d(f, x):
    return torch.autograd.grad(f, x, torch.ones_like(f), create_graph=True)[0][:, :1]


def residuals(net, x, P):
    """Strong form residuals. P maps names to python floats or tensors (per-sample or trainable)."""
    x = x.clone().requires_grad_(True)
    u, th = net(x)
    up = _d(u, x)
    thp = _d(th, x)
    m = torch.exp(-P['alpha'] * th)
    k = 1 + P['lam'] * up**2
    ru = _d(m * up, x) - P['S'] * up - P['K'] * m**P.get('dm', 0.0) * u - P['F'] * torch.abs(u) * u + P['G'] + P['beta'] * th
    rt = _d(k * thp, x) - P['Pr'] * P['S'] * thp + P['Pr'] * P['Ec'] * m * up**2
    if P.get('src') is not None:   # manufactured-solution forcing (test only)
        fu, ft = P['src'](x.detach()[:, :1])
        ru, rt = ru - fu, rt - ft
    if P.get('scale') is not None:   # optional residual normalisation for stiff parameter sets
        ru, rt = ru * P['scale'][0], rt * P['scale'][1]
    return ru, rt, u, th


def pdict(p: Params):
    return {k: float(v) for k, v in p.__dict__.items()}


def _lbfgs(net, closure_loss, iters):
    opt = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=iters, max_eval=int(iters * 1.25),
                            tolerance_grad=1e-14, tolerance_change=1e-16,
                            history_size=50, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        l = closure_loss()
        l.backward()
        return l
    opt.step(closure)


def train_forward(p: Params, hard=True, rar=False, lbfgs=True, n_col=100, adam_iters=4000,
                  lbfgs_iters=1500, seed=0, bc_weight=10.0, verbose=False, src=None, theta_a=None, scale_res=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(hard=hard, theta_a=theta_a)
    P = pdict(p)
    P['src'] = src
    if scale_res:
        P['scale'] = (1.0 / max(P['K'], 1.0), 1.0 / max(1.0, (P['Pr'] * P['S'])**2))
    y = torch.linspace(0, 1, n_col).reshape(-1, 1)
    state = {'y': y}
    bc_y = torch.tensor([[0.0], [1.0]])

    def loss_fn():
        ru, rt, _, _ = residuals(net, state['y'], P)
        loss = (ru**2).mean() + (rt**2).mean()
        if not hard:
            u, th = net(bc_y)
            loss = loss + bc_weight * ((u**2).mean() + ((th - bc_y)**2).mean())
        return loss

    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.0005 ** (1.0 / adam_iters))
    hist = []
    n_rounds = 4 if rar else 0
    refine_at = {int(adam_iters * (i + 1) / (n_rounds + 1)) for i in range(n_rounds)}
    for it in range(1, adam_iters + 1):
        opt.zero_grad()
        l = loss_fn()
        l.backward()
        opt.step()
        sched.step()
        hist.append(l.item())
        if it in refine_at:
            cand = torch.rand(4000, 1)
            ru, rt, _, _ = residuals(net, cand, P)
            score = (ru**2 + rt**2).detach().flatten()
            top = torch.topk(score, 20).indices
            state['y'] = torch.cat([state['y'], cand[top]]).detach()
        if verbose and it % 500 == 0:
            print(it, l.item())
    if lbfgs:
        _lbfgs(net, loss_fn, lbfgs_iters)
    return net, hist, state['y']


def predict(net, y):
    yt = torch.as_tensor(y, dtype=torch.float64).reshape(-1, 1)
    with torch.no_grad():
        u, th = net(yt)
    return u.numpy().ravel(), th.numpy().ravel()


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# ---------------------------------------------------------------- inverse problem
def train_inverse(p_true: Params, ref, noise=0.01, n_data=20, K0=1.0, Pr0=1.5, seed=0,
                  adam_iters=5000, lbfgs_iters=800):
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(np.arange(20, ref['y'].size - 20), n_data, replace=False))
    yd = torch.tensor(ref['y'][idx]).reshape(-1, 1)
    ud = ref['u'][idx] + noise * ref['u'].max() * rng.standard_normal(n_data)
    td = ref['theta'][idx] + noise * 1.0 * rng.standard_normal(n_data)
    ud, td = torch.tensor(ud).reshape(-1, 1), torch.tensor(td).reshape(-1, 1)
    scale_u = float(ref['u'].max())

    torch.manual_seed(seed)
    net = Net(hard=True)
    logK = nn.Parameter(torch.tensor(float(np.log(K0))))
    logPr = nn.Parameter(torch.tensor(float(np.log(Pr0))))
    P = pdict(p_true)
    ycol = torch.linspace(0, 1, 100).reshape(-1, 1)

    def loss_fn():
        P['K'], P['Pr'] = torch.exp(logK), torch.exp(logPr)
        ru, rt, _, _ = residuals(net, ycol, P)
        u, th = net(yd)
        data = (((u - ud) / scale_u)**2).mean() + ((th - td)**2).mean()
        return (ru**2).mean() + (rt**2).mean() + 50.0 * data

    params = list(net.parameters()) + [logK, logPr]
    opt = torch.optim.Adam(params, lr=3e-3)
    for it in range(adam_iters):
        opt.zero_grad()
        loss_fn().backward()
        opt.step()
    lb = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_iters, tolerance_grad=1e-14,
                           tolerance_change=1e-16, history_size=50, line_search_fn='strong_wolfe')

    def closure():
        lb.zero_grad()
        l = loss_fn()
        l.backward()
        return l
    lb.step(closure)
    return float(torch.exp(logK)), float(torch.exp(logPr)), net


# ---------------------------------------------------------------- parametric surrogate
def train_parametric(p: Params, S_range=(-2.0, 2.0), Pr_range=(0.5, 3.0), n_col=4000,
                     adam_iters=12000, seed=0, verbose=False):
    torch.manual_seed(seed)
    net = Net(in_dim=3, width=64, depth=4, hard=True)
    P = pdict(p)

    def norm(S, Pr):
        return (S - S_range[0]) / (S_range[1] - S_range[0]), (Pr - Pr_range[0]) / (Pr_range[1] - Pr_range[0])

    class Wrap(nn.Module):  # map raw (y,S,Pr) to the normalised network input
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.hard = True
            self.theta_a = None

        def forward(self, x):
            Sn, Pn = norm(x[:, 1:2], x[:, 2:3])
            z = torch.cat([x[:, :1], 2 * Sn - 1, 2 * Pn - 1], 1)
            y = x[:, :1]
            out = self.inner.f(z)
            b = y * (1 - y)
            base = torch.expm1(self.theta_a * y) / float(np.expm1(self.theta_a)) if self.theta_a else y
            return b * out[:, :1], base + b * out[:, 1:]

    wnet = Wrap(net)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.01 ** (1.0 / adam_iters))
    for it in range(1, adam_iters + 1):
        y = torch.rand(n_col, 1)
        S = S_range[0] + (S_range[1] - S_range[0]) * torch.rand(n_col, 1)
        Pr = Pr_range[0] + (Pr_range[1] - Pr_range[0]) * torch.rand(n_col, 1)
        Pd = dict(P)
        Pd['S'], Pd['Pr'] = S.detach(), Pr.detach()
        x = torch.cat([y, S, Pr], 1)
        # residuals() clones x and differentiates w.r.t. all columns; only d/dy is used
        ru, rt, _, _ = residuals(wnet, x, Pd)
        loss = (ru**2).mean() + (rt**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if verbose and it % 1000 == 0:
            print(it, loss.item())
    return wnet


# ---------------------------------------------------------------- n-parameter surrogate
class ParamNet(nn.Module):
    """Network (y, q_1..q_m) -> (u, theta) with hard boundary conditions; q are physical parameters."""
    def __init__(self, names, lo, hi, width=64, depth=4):
        super().__init__()
        self.names = list(names)
        self.register_buffer('lo', torch.tensor(lo, dtype=torch.get_default_dtype()))
        self.register_buffer('hi', torch.tensor(hi, dtype=torch.get_default_dtype()))
        self.inner = Net(in_dim=1 + len(self.names), width=width, depth=depth, hard=True)

    def forward(self, x):
        y = x[:, :1]
        z = torch.cat([y, 2 * (x[:, 1:] - self.lo) / (self.hi - self.lo) - 1], 1)
        out = self.inner.f(z)
        b = y * (1 - y)
        return b * out[:, :1], y + b * out[:, 1:]


def train_parametric_nd(p: Params, ranges: dict, n_col=2000, adam_iters=8000, lbfgs_iters=0, n_fix=8000, hist=50,
                        width=64, depth=4, seed=0, lr=2e-3, verbose=False, eval_fn=None):
    torch.manual_seed(seed)
    names = list(ranges)
    lo = [ranges[n][0] for n in names]
    hi = [ranges[n][1] for n in names]
    net = ParamNet(names, lo, hi, width, depth)
    P = pdict(p)
    lo_t, hi_t = net.lo, net.hi

    def loss_on(y, q):
        Pd = dict(P)
        for i, nm in enumerate(names):
            Pd[nm] = q[:, i:i + 1].detach()
        ru, rt, _, _ = residuals(net, torch.cat([y, q], 1), Pd)
        return (ru**2).mean() + (rt**2).mean()

    def draw(n):
        return torch.rand(n, 1), lo_t + (hi_t - lo_t) * torch.rand(n, len(names))

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.01 ** (1.0 / adam_iters))
    for it in range(1, adam_iters + 1):
        y, q = draw(n_col)
        loss = loss_on(y, q)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if verbose and it % 1000 == 0:
            print(it, loss.item(), flush=True)
    net.pre_eval = eval_fn(net) if eval_fn else None   # accuracy before the L-BFGS stage
    if lbfgs_iters:
        yf, qf = draw(n_fix)
        lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=lbfgs_iters, max_eval=int(lbfgs_iters * 1.25),
                               tolerance_grad=1e-14, tolerance_change=1e-16, history_size=hist,
                               line_search_fn='strong_wolfe')

        def closure():
            lb.zero_grad(); l = loss_on(yf, qf); l.backward(); return l
        lb.step(closure)
    return net


def save_parametric(net, path):
    torch.save(dict(state=net.state_dict(), names=net.names, lo=net.lo.tolist(), hi=net.hi.tolist(),
                    width=net.inner.f[0].out_features, depth=sum(isinstance(m, nn.Linear) for m in net.inner.f) - 1), path)


def load_parametric(path):
    d = torch.load(path)
    net = ParamNet(d['names'], d['lo'], d['hi'], d['width'], d['depth'])
    net.load_state_dict(d['state'])
    return net
