"""Checks of the packed-bed mapping: conductivity bounds, Darcy-Forchheimer arithmetic of the Liu et al.
(2024) worked example, and the closed-form sizing rule against the reference solver."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import application as app
from model import reference_solution


def test_conductivity_bounds():
    s, n, p = (app.bed_conductivity(0.6, 0.38, 1.0, m) for m in ('series', 'nominal', 'parallel'))
    assert s < n < p and abs(n - np.sqrt(s * p)) < 1e-12


def test_liu_worked_example():
    mu, rho, v = 1.9e-5, 1.2, 0.451
    assert abs(mu / 2.95e-7 * v + rho * 1.22e3 * v**2 - 326.83) < 0.01
    assert abs(mu / 9.82e-8 * v + rho * 3.04e3 * v**2 - 829.27) < 0.01


def test_sizing_rule_matches_solver():
    app.use_fluid('Water')
    p, info = app.to_dimensionless(3.0)
    sol = reference_solution(p, n=4001)
    a = p.Pr * p.S
    assert abs(sol['thp'][-1] / (a / (1 - np.exp(-a))) - 1) < 1e-5


def test_through_flow_dp_signed():
    dp_p, in_p = app.through_flow_dp(1e-3, 1000.0, 1e-9, 0.6, 1e-3, 0.02)
    dp_m, in_m = app.through_flow_dp(1e-3, 1000.0, 1e-9, 0.6, -1e-3, 0.02)
    assert dp_p > 0 and dp_m == -dp_p and in_m == -in_p        # resistance reverses with the flow
    assert dp_p * 1e-3 > 0 and dp_m * (-1e-3) > 0               # hydraulic power non-negative both ways
    assert abs(dp_p - (1e-3 / 1e-9 * 1e-3 + 1000 * 0.6 / np.sqrt(1e-9) * 1e-6) * 0.02) < 1e-9 * dp_p
