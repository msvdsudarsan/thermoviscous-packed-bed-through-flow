"""Compare the numerical hot-plate Nusselt number of the application with the closed form
Nu = a / (1 - exp(-a)), a = Pr*S, valid when lambda = 0 and Ec is negligible."""
import numpy as np
from common import *

a = json.load(open(os.path.join(RES, 'application.json')))
Pr = a['dimensionless']['Pr']
rows = []
for r in a['sweep']:
    if r['S'] <= 0:
        continue
    x = Pr * r['S']
    rows.append(dict(S=r['S'], a=x, Nu_numerical=r['Nu_hot'], Nu_formula=x / (1 - np.exp(-x)),
                     rel_dev=abs(r['Nu_hot'] / (x / (1 - np.exp(-x))) - 1)))
save_json('nu_formula.json', dict(rows=rows, max_rel_dev=max(r['rel_dev'] for r in rows)))
print('max relative deviation', max(r['rel_dev'] for r in rows))
