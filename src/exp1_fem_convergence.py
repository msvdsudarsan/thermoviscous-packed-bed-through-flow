import numpy as np, time
from common import *
from model import Params, reference_solution
from fem import solve_fem, evaluate

p = Params()
ref = reference_solution(p)
rows = []
for ne in (2, 4, 8, 16, 32, 64, 128):
    t0 = time.time()
    f = solve_fem(p, ne)
    dt = time.time() - t0
    u, t = evaluate(f, ref['y'])
    eu = np.linalg.norm(u - ref['u']) / np.linalg.norm(ref['u'])
    et = np.linalg.norm(t - ref['theta']) / np.linalg.norm(ref['theta'])
    rows.append(dict(ne=ne, ndof=f['ndof'], err_u=eu, err_theta=et, newton_iters=f['iters'], seconds=dt))
    print(rows[-1])
save_json('fem_convergence.json', rows)
h = np.array([1.0 / r['ne'] for r in rows])
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.loglog(h, [r['err_u'] for r in rows], 'o-', label=r'$u$')
ax.loglog(h, [r['err_theta'] for r in rows], 's-', label=r'$\theta$')
ax.loglog(h, 3e1 * h**3, 'k--', lw=0.8, label=r'$O(h^3)$')
ax.set_xlabel('mesh size $h$'); ax.set_ylabel('relative $L^2$ error'); ax.legend()
fig.savefig(os.path.join(FIG, 'fem_convergence.pdf'))
