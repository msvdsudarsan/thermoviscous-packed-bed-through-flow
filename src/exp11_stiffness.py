"""Stiffness map: plain PINN against the residual-scaled PINN with exponential base profile, for a grid
of Darcy parameters K and thermal Peclet numbers a = Pr*S. G, F and beta scale with K as in the packed-bed
application, so the velocity stays of order one. Runs are cached so that the script can be resumed."""
import sys, time
import numpy as np
from common import *
from model import Params, reference_solution
from fem import solve_fem, evaluate
from pinn import train_forward, predict, rel_l2

BUDGET = float(os.environ.get('BUDGET', '1e12')); T0 = time.time()
CACHE = os.path.join(RES, 'stiffness_cache.json')
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
Ks, As = (10.0, 300.0, 10000.0), (2.0, 10.0, 40.0)
PR = 5.42
variants = {'plain': dict(), 'scaled': dict(scale_res=True), 'proposed': dict(scale_res=True, expo=True)}
rows = []
for K in Ks:
    for a in As:
        p = Params(S=a / PR, K=K, F=2.26 * K, G=K, beta=0.0675 * K, Pr=PR, Ec=0.0, alpha=0.2, lam=0.0)
        ref = reference_solution(p, n=4001)
        fem = {}
        for ne in (32, 128):
            u, th = evaluate(solve_fem(p, ne), ref['y'])
            fem[ne] = (rel_l2(u, ref['u']), rel_l2(th, ref['theta']))
        row = dict(K=K, a=a, fem32_u=fem[32][0], fem32_t=fem[32][1], fem128_u=fem[128][0], fem128_t=fem[128][1])
        for name, kw in variants.items():
            key = f'{K}|{a}|{name}'
            if key not in cache:
                if time.time() - T0 > BUDGET:
                    print('PARTIAL', len(cache), 'of', len(Ks) * len(As) * len(variants), flush=True); sys.exit(0)
                kk = dict(kw)
                if kk.pop('expo', False):
                    kk['theta_a'] = float(a)
                t0 = time.time()
                net, h, _ = train_forward(p, hard=True, rar=False, n_col=300, adam_iters=3000, lbfgs_iters=1000, seed=0, **kk)
                u, th = predict(net, ref['y'])
                cache[key] = dict(err_u=rel_l2(u, ref['u']), err_t=rel_l2(th, ref['theta']), seconds=time.time() - t0)
                json.dump(cache, open(CACHE, 'w'))
                print(key, cache[key], flush=True)
            row[name + '_u'] = cache[key]['err_u']; row[name + '_t'] = cache[key]['err_t']; row[name + '_s'] = cache[key]['seconds']
        rows.append(row)
save_json('stiffness.json', rows)
print('done')
