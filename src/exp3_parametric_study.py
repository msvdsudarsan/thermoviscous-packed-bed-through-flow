import numpy as np
from common import *
from model import Params, reference_solution, wall_quantities

base = Params()
studies = {'S': [-2, -1, 0, 1, 2], 'K': [0, 2, 5, 10], 'F': [0, 0.5, 1, 2], 'Pr': [0.71, 3.0, 7.0],
           'Ec': [0, 0.1, 0.5, 1.0], 'alpha': [0, 0.2, 0.5, 1.0], 'lam': [0, 0.2, 0.5, 1.0], 'beta': [0, 1, 2, 4]}
labels = {'S': 'S', 'K': 'K', 'F': 'F', 'Pr': r'\mathrm{Pr}', 'Ec': r'\mathrm{Ec}', 'alpha': r'\alpha',
          'lam': r'\lambda', 'beta': r'\beta'}
table = {}
fig, axes = plt.subplots(4, 4, figsize=(7.4, 7.4))
for i, (k, vals) in enumerate(studies.items()):
    ax_u, ax_t = axes[(i // 2)][(i % 2) * 2], axes[(i // 2)][(i % 2) * 2 + 1]
    table[k] = []
    for v in vals:
        p = base.but(**{k: float(v)})
        s = reference_solution(p, n=401)
        w = wall_quantities(s, p)
        table[k].append(dict(value=v, **w))
        ax_u.plot(s['y'], s['u'], label=f'${labels[k]}={v}$')
        ax_t.plot(s['y'], s['theta'])
    ax_u.set_ylabel('$u$'); ax_t.set_ylabel(r'$\theta$')
    ax_u.legend(fontsize=5)
    for a in (ax_u, ax_t): a.set_xlabel('$y$')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'parametric_study.pdf'))
save_json('parametric_study.json', table)
for k, rows in table.items():
    print(k, [(r['value'], round(r['u_max'], 4), round(r['Nu_lower'], 3), round(r['Nu_upper'], 3)) for r in rows])
