"""Regime map repeated over several random seeds (companion of exp11_stiffness.py).
Usage: SEEDS=0,2,4 python exp11b_regime_seeds.py   (one cache file per seed, resumable)
       python exp11b_regime_seeds.py aggregate     (writes results/regime_seeds.json)"""
import sys, time
import numpy as np
from common import *
from model import Params, reference_solution
from pinn import train_forward, predict, rel_l2

Ks, As = (10.0, 300.0, 10000.0, 100000.0), (2.0, 10.0, 40.0)
PR = 5.42
VARIANTS = {'plain': dict(), 'scaled': dict(scale_res=True), 'proposed': dict(scale_res=True, expo=True)}
ALL_SEEDS = (0, 1, 2, 3, 4)
FAIL = 0.1   # a run counts as failed when the relative L2 error of theta exceeds 10 per cent


def cache_path(seed):
    return os.path.join(RES, f'regime_seed{seed}.json')


def run(seeds):
    import torch
    torch.set_num_threads(1)
    for seed in seeds:
        cache = json.load(open(cache_path(seed))) if os.path.exists(cache_path(seed)) else {}
        for K in Ks:
            for a in As:
                p = Params(S=a / PR, K=K, F=2.26 * K, G=K, beta=0.0675 * K, Pr=PR, Ec=0.0, alpha=0.2, lam=0.0)
                ref = reference_solution(p, n=4001)
                for name, kw in VARIANTS.items():
                    key = f'{K}|{a}|{name}'
                    if key in cache:
                        continue
                    kk = dict(kw)
                    if kk.pop('expo', False):
                        kk['theta_a'] = float(a)
                    t0 = time.time()
                    net, h, _ = train_forward(p, hard=True, rar=False, n_col=300, adam_iters=3000, lbfgs_iters=1000, seed=seed, **kk)
                    u, th = predict(net, ref['y'])
                    cache[key] = dict(err_u=rel_l2(u, ref['u']), err_t=rel_l2(th, ref['theta']), seconds=time.time() - t0)
                    json.dump(cache, open(cache_path(seed), 'w'))
                    print(seed, key, cache[key], flush=True)


def aggregate():
    caches = {s: json.load(open(cache_path(s))) for s in ALL_SEEDS if os.path.exists(cache_path(s))}
    rows = []
    for K in Ks:
        for a in As:
            row = dict(K=K, a=a, n_seeds=len(caches))
            for name in VARIANTS:
                eu = np.array([c[f'{K}|{a}|{name}']['err_u'] for c in caches.values()])
                et = np.array([c[f'{K}|{a}|{name}']['err_t'] for c in caches.values()])
                row[name] = dict(med_u=float(np.median(eu)), med_t=float(np.median(et)), max_t=float(et.max()),
                                 n_fail=int((et > FAIL).sum()), all_t=[float(x) for x in et])
            rows.append(row)
    save_json('regime_seeds.json', rows)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'aggregate':
        aggregate()
    else:
        run([int(s) for s in os.environ.get('SEEDS', '0').split(',')])
