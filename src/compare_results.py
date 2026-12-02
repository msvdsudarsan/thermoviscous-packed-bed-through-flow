"""Compare regenerated results/*.json with the archived copies in results_reference/.
Deterministic results (reference solver, FEM, closed forms, Fisher information) must agree to a
relative tolerance of 1e-6; results that depend on network training or on machine-specific random
streams must agree within a factor of 5 (|log10 ratio| < 0.7). Timings are ignored."""
import json, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW, REF = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'results_reference')
DETERMINISTIC = {'fem_convergence.json', 'parametric_study.json', 'nu_formula.json', 'darcy_viscosity.json', 'sensor_design.json'}
SKIP_KEYS = ('seconds', 'time', 'per_eval', 'break_even')
bad = 0

def walk(a, b, path, tol_rel, factor, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b and not any(s in k for s in SKIP_KEYS): walk(a[k], b[k], f'{path}/{k}', tol_rel, factor, out)
    elif isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f'{path}[{i}]', tol_rel, factor, out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if a == b: return
        if tol_rel is not None:
            if abs(a - b) > tol_rel * max(abs(a), abs(b), 1e-300): out.append((path, a, b))
        elif a != 0 and b != 0 and a * b > 0:
            if abs(math.log10(abs(a) / abs(b))) > math.log10(factor): out.append((path, a, b))

for f in sorted(os.listdir(REF)):
    if not f.endswith('.json') or not os.path.exists(os.path.join(NEW, f)):
        print('missing', f); bad += 1; continue
    a, b = json.load(open(os.path.join(NEW, f))), json.load(open(os.path.join(REF, f)))
    out = []
    if f in DETERMINISTIC: walk(a, b, '', 1e-6, None, out)
    else: walk(a, b, '', None, 5.0, out)
    print(('OK   ' if not out else 'DIFF ') + f + ('' if not out else f'  ({len(out)} values, first: {out[0]})'))
    bad += bool(out)
sys.exit(1 if bad else 0)
