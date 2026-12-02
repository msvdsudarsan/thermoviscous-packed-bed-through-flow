import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np
from model import Params, reference_solution
from fem import solve_fem, evaluate


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def test_variable_viscosity_darcy_term_fem_matches_reference():
    p = Params(K=50.0, F=5.0, G=50.0, alpha=0.5, dm=1.0)
    ref = reference_solution(p)
    u, t = evaluate(solve_fem(p, 64), ref['y'])
    assert rel(u, ref['u']) < 1e-4 and rel(t, ref['theta']) < 1e-5


def test_option_is_inactive_without_viscosity_variation():
    a = reference_solution(Params(alpha=0.0, dm=0.0)); b = reference_solution(Params(alpha=0.0, dm=1.0))
    assert rel(b['u'], a['u']) < 1e-9


def test_option_changes_the_solution_when_alpha_is_nonzero():
    a = reference_solution(Params(K=20.0, alpha=0.5, dm=0.0)); b = reference_solution(Params(K=20.0, alpha=0.5, dm=1.0))
    assert rel(b['u'], a['u']) > 1e-3
