import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from model import Params, reference_solution
from fem import solve_fem, evaluate
from exact import exact_solution, exact_velocity_no_coupling, make_mms_source, mms_reference


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


CASE_B = [Params(alpha=0, F=0, lam=0, Ec=0, beta=1.0),
          Params(alpha=0, F=0, lam=0, Ec=0, beta=2.0, S=-1.5, K=3.0, Pr=2.0)]


def test_reference_matches_closed_form():
    for p in CASE_B:
        ex, ref = exact_solution(p), reference_solution(p)
        assert rel(ref['u'], ex['u']) < 1e-8 and rel(ref['theta'], ex['theta']) < 1e-8


def test_velocity_without_coupling_ignores_energy_equation():
    p = Params(alpha=0, beta=0, F=0)          # lambda and Ec stay non-zero
    assert rel(reference_solution(p)['u'], exact_velocity_no_coupling(p)['u']) < 1e-8


def test_fem_third_order_on_closed_form():
    p = CASE_B[0]
    ex = exact_solution(p)
    e = []
    for ne in (4, 8, 16):
        u, t = evaluate(solve_fem(p, ne), ex['y'])
        e.append(rel(u, ex['u']))
    rates = [np.log2(e[i] / e[i + 1]) for i in range(2)]
    assert min(rates) > 2.7


def test_manufactured_solution_reference_and_fem():
    p = Params()
    src = make_mms_source(p)
    ref = reference_solution(p, src=src)
    u_ex, t_ex = mms_reference(ref['y'])
    assert rel(ref['u'], u_ex) < 1e-8 and rel(ref['theta'], t_ex) < 1e-8
    e = []
    for ne in (8, 16, 32):
        u, t = evaluate(solve_fem(p, ne, src=src), ref['y'])
        e.append(rel(u, u_ex))
    assert min(np.log2(e[0] / e[1]), np.log2(e[1] / e[2])) > 2.7
