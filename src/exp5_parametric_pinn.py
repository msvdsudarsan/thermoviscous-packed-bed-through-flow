import numpy as np, time, torch
from common import *
from model import Params, reference_solution
from pinn import train_parametric, rel_l2

p = Params()
t0 = time.time()
net = train_parametric(p, n_col=1500, adam_iters=6000, verbose=True)
train_time = time.time() - t0
Ss = np.linspace(-1.8, 1.8, 5)
Prs = np.linspace(0.7, 2.8, 5)
y = np.linspace(0, 1, 401)
errs, rows = [], []
t_ref = 0.0
for S in Ss:
    for Pr in Prs:
        t1 = time.time(); ref = reference_solution(p.but(S=float(S), Pr=float(Pr)), n=401); t_ref += time.time() - t1
        x = torch.tensor(np.stack([y, np.full_like(y, S), np.full_like(y, Pr)], 1))
        with torch.no_grad():
            u, th = net(x)
        eu, et = rel_l2(u.numpy().ravel(), ref['u']), rel_l2(th.numpy().ravel(), ref['theta'])
        rows.append(dict(S=float(S), Pr=float(Pr), err_u=eu, err_theta=et))
t2 = time.time()
with torch.no_grad():
    net(x)
t_inf = time.time() - t2
res = dict(train_seconds=train_time, mean_err_u=float(np.mean([r['err_u'] for r in rows])),
           max_err_u=float(np.max([r['err_u'] for r in rows])),
           mean_err_theta=float(np.mean([r['err_theta'] for r in rows])),
           max_err_theta=float(np.max([r['err_theta'] for r in rows])),
           ref_seconds_per_solve=t_ref / len(rows), pinn_seconds_per_eval=t_inf, rows=rows)
save_json('parametric_pinn.json', res)
print({k: v for k, v in res.items() if k != 'rows'})
E=np.array([[r['err_u'] for r in rows[i*5:(i+1)*5]] for i in range(5)])
fig, ax = plt.subplots(figsize=(3.4, 2.8))
im = ax.imshow(E, origin='lower', extent=[Prs[0], Prs[-1], Ss[0], Ss[-1]], aspect='auto', cmap='viridis')
ax.set_xlabel('Pr'); ax.set_ylabel('S'); fig.colorbar(im, label=r'rel. $L^2$ error in $u$'); ax.grid(False)
fig.savefig(os.path.join(FIG, 'parametric_pinn_error.pdf'))
