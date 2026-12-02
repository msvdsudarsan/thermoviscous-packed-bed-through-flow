"""Governing equations and reference solver for the extended thermo-viscous channel flow.

Non-dimensional boundary value problem on 0 <= y <= 1:

  (mu(theta) u')' - S u' - K mu(theta)^dm u - F |u| u + G + beta*theta = 0   (dm = 0 by default)
  (k(u') theta')' - Pr*S*theta' + Pr*Ec*mu(theta)*(u')^2   = 0

  mu(theta) = exp(-alpha*theta)      temperature dependent viscosity
  k(u')     = 1 + lam*(u')^2         strain dependent thermal conductivity
  u(0)=u(1)=0,  theta(0)=0, theta(1)=1

An optional source pair src(y) -> (f_u, f_theta) is added to the right-hand sides; it is used
only for the manufactured-solution test.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.integrate import solve_bvp


@dataclass(frozen=True)
class Params:
    S: float = 1.0       # through-flow: S>0 injection at y=0 and suction at y=1; S<0 the reverse
    K: float = 2.0       # inverse permeability (Darcy)
    F: float = 0.5       # Forchheimer inertia
    G: float = 1.0       # pressure gradient
    beta: float = 1.0    # thermal stress / buoyancy coupling
    Pr: float = 0.71
    Ec: float = 0.1
    alpha: float = 0.2   # viscosity-temperature parameter
    lam: float = 0.2     # strain conductivity parameter
    dm: float = 0.0      # 0: Darcy term with reference viscosity (default); 1: Darcy term K*mu(theta)*u

    def but(self, **kw):
        return replace(self, **kw)


def reference_solution(p: Params, n=2001, tol=1e-10, src=None):
    """High accuracy collocation solution (scipy solve_bvp) used as ground truth."""
    # unknowns: u, q=mu*u', theta, r=k*theta'
    def rhs(y, Y):
        u, q, th, r = Y
        m = np.exp(-p.alpha * th)
        up = q / m
        fu, ft = src(y) if src is not None else (0.0, 0.0)
        dq = p.S * up + p.K * m**p.dm * u + p.F * np.abs(u) * u - p.G - p.beta * th + fu
        thp = r / (1 + p.lam * up**2)
        dr = p.Pr * p.S * thp - p.Pr * p.Ec * m * up**2 + ft
        return np.vstack([up, dq, thp, dr])

    def bc(a, b):
        return np.array([a[0], b[0], a[2], b[2] - 1.0])

    y = np.linspace(0, 1, 201)
    Y0 = np.zeros((4, y.size))
    Y0[2] = y
    Y0[3] = 1.0
    if p.K > 1e4:
        # stiff (packed-bed) regime: start from a wall-clustered mesh and a Darcy-Forchheimer core profile
        # with Brinkman layers of thickness K^(-1/2); used only for K > 1e4, so earlier cases are unchanged
        xi = np.linspace(0, 1, 801)
        y = 0.5 * (1 - np.cos(np.pi * xi))
        rhs0 = p.G + 0.5 * p.beta
        uc = (2 * rhs0 / (p.K + np.sqrt(p.K**2 + 4 * p.F * rhs0))) if p.F > 0 else rhs0 / p.K
        sk = np.sqrt(p.K)
        ub = uc * (1 - np.exp(-sk * y)) * (1 - np.exp(-sk * (1 - y)))
        a = p.Pr * p.S
        th = y if abs(a) < 1e-8 else np.expm1(a * y) / np.expm1(a)
        thp = np.ones_like(y) if abs(a) < 1e-8 else a * np.exp(a * y) / np.expm1(a)
        dub = uc * sk * (np.exp(-sk * y) * (1 - np.exp(-sk * (1 - y))) - np.exp(-sk * (1 - y)) * (1 - np.exp(-sk * y)))
        Y0 = np.vstack([ub, np.exp(-p.alpha * th) * dub, th, thp])
        tol = max(tol, 1e-8)   # 1e-10 exceeds the node limit when the Brinkman layers are this thin
    sol = solve_bvp(rhs, bc, y, Y0, tol=tol, max_nodes=200000)
    if not sol.success:
        raise RuntimeError(sol.message)
    yy = np.linspace(0, 1, n)
    u, q, th, r = sol.sol(yy)
    up = q / np.exp(-p.alpha * th)
    thp = r / (1 + p.lam * up**2)
    return dict(y=yy, u=u, theta=th, up=up, thp=thp)


def wall_quantities(sol, p: Params):
    """Wall shear mu*u' and heat flux (Nusselt number) theta' at both plates."""
    m = np.exp(-p.alpha * sol['theta'])
    tau = m * sol['up']
    return dict(tau_lower=float(tau[0]), tau_upper=float(tau[-1]),
                Nu_lower=float(sol['thp'][0]), Nu_upper=float(sol['thp'][-1]),
                u_max=float(sol['u'].max()))
