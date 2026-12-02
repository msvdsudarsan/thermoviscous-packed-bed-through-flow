"""4-parameter parametric PINN (S, Pr, K, beta), trained in resumable chunks (checkpoint file)."""
import time, sys
import numpy as np, torch
from common import *
from model import Params, reference_solution
from pinn import ParamNet, residuals, pdict, save_parametric, rel_l2

ITERS, NCOL, LR = 6000, 2000, 2e-3
BUDGET = float(os.environ.get('BUDGET', '1e12'))
p = Params(); P = pdict(p)
ranges = dict(S=(-2.0, 2.0), Pr=(0.5, 3.0), K=(0.5, 10.0), beta=(0.0, 4.0))
names = list(ranges)
torch.manual_seed(0)
net = ParamNet(names, [ranges[n][0] for n in names], [ranges[n][1] for n in names], 64, 4)
opt = torch.optim.Adam(net.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.01 ** (1.0 / ITERS))
CK = os.path.join(RES, 'parametric4_ckpt.pt')
it, spent = 0, 0.0
if os.path.exists(CK):
    c = torch.load(CK)
    net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched']); it, spent = c['it'], c['spent']
T0 = time.time()
while it < ITERS and time.time() - T0 < BUDGET:
    y = torch.rand(NCOL, 1); q = net.lo + (net.hi - net.lo) * torch.rand(NCOL, 4)
    Pd = dict(P)
    for i, nm in enumerate(names):
        Pd[nm] = q[:, i:i + 1]
    ru, rt, _, _ = residuals(net, torch.cat([y, q], 1), Pd)
    loss = (ru**2).mean() + (rt**2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step(); it += 1
    if it % 500 == 0:
        print(it, loss.item(), flush=True)
spent += time.time() - T0
torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), it=it, spent=spent), CK)
if it < ITERS:
    print('PARTIAL', it, 'of', ITERS); sys.exit(0)

save_parametric(net, os.path.join(RES, 'parametric4.pt'))
if os.path.exists(CK):
    os.remove(CK)
y = np.linspace(0, 1, 401)
rng = np.random.default_rng(11)
test = [dict(S=float(rng.uniform(-1.8, 1.8)), Pr=float(rng.uniform(0.6, 2.9)), K=float(rng.uniform(0.7, 9.5)),
             beta=float(rng.uniform(0.1, 3.9))) for _ in range(100)]
eu, et = [], []
for q in test:
    ref = reference_solution(p.but(**q), n=401)
    x = torch.tensor(np.stack([y] + [np.full_like(y, q[n]) for n in names], 1))
    with torch.no_grad():
        u, th = net(x)
    eu.append(rel_l2(u.numpy().ravel(), ref['u'])); et.append(rel_l2(th.numpy().ravel(), ref['theta']))
eu, et = np.array(eu), np.array(et)
res = dict(train_seconds=spent, iterations=ITERS, points_per_step=NCOL, ranges=ranges, n_test=len(test),
           mean_err_u=float(eu.mean()), median_err_u=float(np.median(eu)), max_err_u=float(eu.max()),
           mean_err_theta=float(et.mean()), max_err_theta=float(et.max()))
save_json('parametric_pinn_4d.json', res)
print(res)
