"""Quadratic (P2) Galerkin finite element solver with Newton iteration.

The weak form of the coupled system is

  R_u = int mu u' v' + S u' v + (K mu^dm u + F|u|u - G - beta*theta + f_u) v  dy = 0
  R_t = int k theta' w' + Pr S theta' w - Pr Ec mu u'^2 w + f_theta w  dy = 0

Here dm = 0 (default) uses the reference viscosity in the Darcy term and dm = 1 the local
viscosity mu(theta); f_u and f_theta are optional manufactured-solution sources (zero by default).

Unknowns live on a 1D mesh with P2 nodes (vertices + midpoints). Dirichlet data is
imposed by elimination. The Jacobian is formed by forward differences on the
element-assembled residual, which is cheap for the 1D problem sizes used here.
"""
import numpy as np
from model import Params

_GP, _GW = np.polynomial.legendre.leggauss(5)
_GP = 0.5 * (_GP + 1.0)
_GW = 0.5 * _GW


def _shape(xi):
    N = np.array([(1 - xi) * (1 - 2 * xi), 4 * xi * (1 - xi), xi * (2 * xi - 1)])
    dN = np.array([-3 + 4 * xi, 4 - 8 * xi, 4 * xi - 1])
    return N, dN


def _residual(z, ne, h, p: Params, free_u, free_t, src=None):
    nn = 2 * ne + 1
    u = np.zeros(nn)
    t = np.zeros(nn)
    u[free_u] = z[:free_u.size]
    t[free_t] = z[free_u.size:]
    t[-1] = 1.0
    conn = np.stack([2 * np.arange(ne), 2 * np.arange(ne) + 1, 2 * np.arange(ne) + 2], 1)
    Ru = np.zeros(nn)
    Rt = np.zeros(nn)
    for xi, w in zip(_GP, _GW):
        N, dN = _shape(xi)
        ue, te = u[conn], t[conn]
        uq = ue @ N
        tq = te @ N
        upq = (ue @ dN) / h
        tpq = (te @ dN) / h
        m = np.exp(-p.alpha * tq)
        k = 1 + p.lam * upq**2
        fu = (w * h)
        yq = (np.arange(ne) + xi) * h
        sfu, sft = src(yq) if src is not None else (0.0, 0.0)
        # element contributions for each local test function a
        for a in range(3):
            ru = fu * (m * upq * dN[a] / h + (p.S * upq + p.K * m**p.dm * uq + p.F * np.abs(uq) * uq
                                              - p.G - p.beta * tq + sfu) * N[a])
            rt = fu * (k * tpq * dN[a] / h + (p.Pr * p.S * tpq - p.Pr * p.Ec * m * upq**2 + sft) * N[a])
            np.add.at(Ru, conn[:, a], ru)
            np.add.at(Rt, conn[:, a], rt)
    return np.concatenate([Ru[free_u], Rt[free_t]])


def solve_fem(p: Params, ne=32, tol=1e-12, maxit=40, src=None):
    nn = 2 * ne + 1
    h = 1.0 / ne
    free_u = np.arange(1, nn - 1)
    free_t = np.arange(1, nn - 1)
    y = np.linspace(0, 1, nn)
    z = np.concatenate([np.zeros(free_u.size), y[free_t]])
    for it in range(maxit):
        r0 = _residual(z, ne, h, p, free_u, free_t, src)
        if np.linalg.norm(r0, np.inf) < tol:
            break
        J = np.empty((z.size, z.size))
        for j in range(z.size):
            d = 1e-7
            zp = z.copy()
            zp[j] += d
            J[:, j] = (_residual(zp, ne, h, p, free_u, free_t, src) - r0) / d
        z = z - np.linalg.solve(J, r0)
    u = np.zeros(nn)
    t = np.zeros(nn)
    u[free_u] = z[:free_u.size]
    t[free_t] = z[free_u.size:]
    t[-1] = 1.0
    return dict(y=y, u=u, theta=t, iters=it, ne=ne, ndof=z.size)


def evaluate(fem, ypts):
    """Evaluate the P2 interpolant (cubic Lagrange is overkill; use element-wise quadratic)."""
    ne = (fem['y'].size - 1) // 2
    h = 1.0 / ne
    e = np.minimum((ypts / h).astype(int), ne - 1)
    xi = ypts / h - e
    out_u = np.empty_like(ypts)
    out_t = np.empty_like(ypts)
    for k, (ee, x) in enumerate(zip(e, xi)):
        N, _ = _shape(x)
        sl = slice(2 * ee, 2 * ee + 3)
        out_u[k] = fem['u'][sl] @ N
        out_t[k] = fem['theta'][sl] @ N
    return out_u, out_t
