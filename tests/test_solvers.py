import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from model import Params, reference_solution
from fem import solve_fem, evaluate


def test_boundary_conditions():
    s = reference_solution(Params(), n=201)
    assert abs(s['u'][0]) < 1e-9 and abs(s['u'][-1]) < 1e-9
    assert abs(s['theta'][0]) < 1e-9 and abs(s['theta'][-1] - 1) < 1e-9


def test_fem_matches_reference():
    p = Params()
    ref = reference_solution(p)
    f = solve_fem(p, 32)
    u, t = evaluate(f, ref['y'])
    assert np.linalg.norm(u - ref['u']) / np.linalg.norm(ref['u']) < 1e-4
    assert np.linalg.norm(t - ref['theta']) / np.linalg.norm(ref['theta']) < 1e-5


def test_pure_conduction_limit():
    # no flow forcing, no dissipation, no suction: theta must be linear
    p = Params(G=0.0, beta=0.0, Ec=0.0, S=0.0)
    s = reference_solution(p, n=101)
    assert np.allclose(s['theta'], s['y'], atol=1e-8)
