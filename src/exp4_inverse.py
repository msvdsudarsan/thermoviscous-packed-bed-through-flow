import sys, time
import numpy as np
from common import *
from model import Params, reference_solution
from pinn import train_inverse

N_SEEDS = 10
BUDGET = float(os.environ.get('BUDGET', '1e12')); T0 = time.time()
CACHE = os.path.join(RES, 'inverse_cache.json')      # resumable: one entry per (noise, seed)
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
p = Params()
ref = reference_solution(p)
out = []
for noise in (0.0, 0.01, 0.03):
    for seed in range(N_SEEDS):
        key = f'{noise}|{seed}'
        if key not in cache:
            if time.time() - T0 > BUDGET:
                print('PARTIAL', len(cache), 'of', 3 * N_SEEDS, flush=True); sys.exit(0)
            K, Pr, _ = train_inverse(p, ref, noise=noise, seed=seed)
            cache[key] = dict(noise=noise, seed=seed, K=K, Pr=Pr, err_K=abs(K - p.K) / p.K, err_Pr=abs(Pr - p.Pr) / p.Pr)
            json.dump(cache, open(CACHE, 'w'))
            print(cache[key], flush=True)
        out.append(cache[key])
save_json('inverse.json', out)
