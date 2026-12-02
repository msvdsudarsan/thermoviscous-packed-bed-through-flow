"""Closed-form solutions and a manufactured solution used to verify the three solvers.

Exact case (alpha = F = lambda = Ec = 0): the energy equation reduces to
theta'' - Pr*S*theta' = 0, so theta = (exp(a y) - 1)/(exp(a) - 1) with a = Pr*S, and the
momentum equation becomes linear with an exponential forcing:
  u'' - S u' - K u = -G - beta*theta.
With beta = 0 as well (alpha = beta = F = 0) the velocity does not depend on theta at all.
"""
import numpy as np
import torch
from model import Params
from pinn import residuals, pdict


def exact_solution(p: Params, n=2001):
    assert p.alpha == 0 and p.F == 0 and p.lam == 0 and p.Ec == 0 and p.S != 0 and p.Pr != 0
    S, K, G, b = p.S, p.K, p.G, p.beta
    a = p.Pr * S
    E = np.expm1(a)
    y = np.linspace(0, 1, n)
    th = np.expm1(a * y) / E
    uc = (G - b / E) / K
    c = -b / (E * (a * a - S * a - K))
    d = np.sqrt(S * S + 4 * K)
    r1, r2 = (S + d) / 2, (S - d) / 2
    M = np.array([[1.0, 1.0], [np.exp(r1), np.exp(r2)]])
    A, B = np.linalg.solve(M, [-(uc + c), -(uc + c * np.exp(a))])
    u = uc + c * np.exp(a * y) + A * np.exp(r1 * y) + B * np.exp(r2 * y)
    return dict(y=y, u=u, theta=th)


def exact_velocity_no_coupling(p: Params, n=2001):
    """alpha = beta = F = 0: closed-form u, whatever lambda and Ec are."""
    assert p.alpha == 0 and p.beta == 0 and p.F == 0
    S, K, G = p.S, p.K, p.G
    y = np.linspace(0, 1, n)
    d = np.sqrt(S * S + 4 * K)
    r1, r2 = (S + d) / 2, (S - d) / 2
    M = np.array([[1.0, 1.0], [np.exp(r1), np.exp(r2)]])
    A, B = np.linalg.solve(M, [-G / K, -G / K])
    return dict(y=y, u=G / K + A * np.exp(r1 * y) + B * np.exp(r2 * y))


# ---------------------------------------------------------------- manufactured solution
def u_mms(y):
    return 0.20 * torch.sin(np.pi * y) + 0.05 * torch.sin(2 * np.pi * y)


def th_mms(y):
    return y + 0.10 * torch.sin(np.pi * y)


class _Exact(torch.nn.Module):
    def forward(self, x):
        return u_mms(x[:, :1]), th_mms(x[:, :1])


def make_mms_source(p: Params):
    """Forcing (f_u, f_theta) such that (u_mms, th_mms) solves the FULL nonlinear model exactly.
    The forcing is evaluated by automatic differentiation of the chosen functions."""
    P = pdict(p)
    ex = _Exact()

    def src(y):
        t = torch.as_tensor(np.asarray(y, dtype=float)).reshape(-1, 1)
        ru, rt, _, _ = residuals(ex, t, P)
        fu, ft = ru.detach().numpy().ravel(), rt.detach().numpy().ravel()
        return (fu, ft) if not isinstance(y, torch.Tensor) else (ru.detach(), rt.detach())
    return src


def mms_reference(y):
    t = torch.as_tensor(np.asarray(y, dtype=float))
    return u_mms(t).numpy(), th_mms(t).numpy()
