"""Applications: water or air through a vertical channel filled with a packed bed of glass spheres,
mapping property data and an Ergun-type bed to the dimensionless parameters of the model.

Fluid properties come from the IAPWS (water) and Lemmon et al. (air) formulations through CoolProp.
The Ergun closure is checked against the glass-sphere measurements of Liu et al. (2024) in
exp17_physical_checks.py. The gap-to-particle ratio is h/d_p = 10, the bed is treated in local thermal
equilibrium, and the stagnant effective conductivity k_m of the saturated bed replaces the fluid
conductivity in the energy equation. The channel gap, particle size, porosity, pressure gradient and
solid conductivity are ASSUMED design inputs, not measurements.
"""
import numpy as np
import CoolProp.CoolProp as CP
from model import Params

P_ATM = 101325.0
G_GRAV = 9.80665


FLUID = 'Water'          # working fluid; exp16_air_application.py switches it to 'Air'


def use_fluid(name):
    global FLUID
    FLUID = name


def water(T_C):
    """Properties of the working fluid at 1 atm (named water for historical reasons)."""
    T = T_C + 273.15
    g = lambda q: CP.PropsSI(q, 'T', T, 'P', P_ATM, FLUID)
    return dict(rho=g('D'), cp=g('C'), k=g('L'), mu=g('V'), beta_T=g('ISOBARIC_EXPANSION_COEFFICIENT'))


DESIGN = dict(Tc=30.0, Th=40.0,      # plate temperatures, deg C (y=0 cold, y=1 hot)
              h=0.020,               # channel gap, m (assumed)
              d_p=0.002,             # glass-sphere diameter, m (assumed; h/d_p = 10)
              eps=0.38,              # bed porosity (assumed; close to random packing of spheres)
              dpdx=1000.0,           # effective driving pressure gradient (-dp/dx), Pa/m (assumed)
              k_s=1.0,               # conductivity of the glass spheres, W/(m K) (assumed nominal value)
              km='nominal',          # effective bed conductivity: 'nominal', 'series', 'parallel' or a number
              kfac=1.0, bfac=1.0)    # multipliers on the Ergun permeability and inertia coefficient (sensitivity)


def bed_conductivity(k_f, eps, k_s, mode='nominal'):
    """Stagnant effective conductivity of a fluid-saturated bed. 'series' and 'parallel' are the
    harmonic and arithmetic means (Wiener bounds); 'nominal' is their geometric mean, an assumed
    scenario value inside the bounds. A number is returned unchanged."""
    if not isinstance(mode, str):
        return float(mode)
    ser = 1.0 / (eps / k_f + (1 - eps) / k_s)
    par = eps * k_f + (1 - eps) * k_s
    return dict(series=ser, parallel=par, nominal=np.sqrt(ser * par))[mode]


def fit_alpha(Tc, Th, n=21):
    """Least-squares alpha in mu = mu0*exp(-alpha*theta), theta=(T-Tc)/(Th-Tc), fit on ln(mu)."""
    th = np.linspace(0, 1, n)
    mu = np.array([water(Tc + (Th - Tc) * t)['mu'] for t in th])
    m0 = mu[0]
    alpha = -np.sum(th * np.log(mu / m0)) / np.sum(th**2)
    dev = np.max(np.abs(m0 * np.exp(-alpha * th) / mu - 1))
    return float(alpha), float(dev)


def scales(D=DESIGN):
    w = water(D['Tc'])                       # reference (cold-wall) properties
    k_p = D.get('kfac', 1.0) * D['d_p']**2 * D['eps']**3 / (150 * (1 - D['eps'])**2)   # Ergun permeability
    c_F = D.get('bfac', 1.0) * 1.75 / np.sqrt(150 * D['eps']**3) * np.sqrt(D.get('kfac', 1.0))  # keeps rho*c_F/sqrt(k_p) = bfac * Ergun inertia
    U = k_p * D['dpdx'] / w['mu']            # Darcy velocity scale
    dT = D['Th'] - D['Tc']
    return w, k_p, c_F, U, dT


def to_dimensionless(S, D=DESIGN):
    w, k_p, c_F, U, dT = scales(D)
    h = D['h']
    alpha, dev = fit_alpha(D['Tc'], D['Th'])
    Tm = 0.5 * (D['Tc'] + D['Th'])
    wm = water(Tm)
    k_m = bed_conductivity(w['k'], D['eps'], D.get('k_s', 1.0), D.get('km', 'nominal'))
    p = Params(S=S, K=h**2 / k_p,
               F=w['rho'] * c_F * U * h**2 / (w['mu'] * np.sqrt(k_p)),
               G=D['dpdx'] * h**2 / (w['mu'] * U),
               beta=w['rho'] * G_GRAV * wm['beta_T'] * dT * h**2 / (w['mu'] * U),
               Pr=w['mu'] * w['cp'] / k_m, Ec=U**2 / (w['cp'] * dT),
               alpha=alpha, lam=0.0)
    return p, dict(alpha_fit_maxdev=dev, k_p=k_p, c_F=c_F, U_ref=U, dT=dT, w=w, h=h, k_m=k_m)


def through_flow_dp(mu, rho, k_p, c_F, v0, h):
    """Pressure difference (upstream minus downstream plate) that drives the through-flow v0 across a bed
    of thickness h: Darcy term plus the signed Forchheimer term |v0| v0. Returns (total, inertial part)."""
    inertial = rho * c_F / np.sqrt(k_p) * abs(v0) * v0 * h
    return mu / k_p * v0 * h + inertial, inertial


def dimensional_results(sol, p, info, D=DESIGN):
    """Dimensional quantities from a dimensionless profile (y, u, theta, up, thp)."""
    w, h, U, dT = info['w'], info['h'], info['U_ref'], info['dT']
    y = sol['y']
    Um = U * np.trapezoid(sol['u'], y)                    # mean (superficial) velocity, m/s
    k_m = info['k_m']
    q_hot = k_m * dT / h * sol['thp'][-1]                 # heat flux from the hot plate into the bed (y=1), W/m^2
    q_cold = k_m * dT / h * sol['thp'][0]
    v0 = p.S * w['mu'] / (w['rho'] * h)                   # through-flow (superficial) velocity, m/s
    power = D['dpdx'] * Um * h                            # axial pumping power per unit plate area, W/m^2
    # pressure difference needed to drive the through-flow across the bed (Darcy-Forchheimer, cold-plate properties)
    # signed: dp_n has the sign of v0 (pressure falls in the flow direction), so power_n = dp_n * v0 >= 0
    dp_n, dp_n_inertial = through_flow_dp(w['mu'], w['rho'], info['k_p'], info['c_F'], v0, h)
    power_n = dp_n * v0                                   # through-flow hydraulic power per unit plate area, W/m^2
    return dict(U_mean=Um, q_hot=q_hot, q_cold=q_cold, v0=v0, power=power,
                dp_n=dp_n, dp_n_inertial=dp_n_inertial, power_n=power_n, power_total=power + power_n,
                Nu_hot=float(sol['thp'][-1]), Nu_cold=float(sol['thp'][0]),
                u_max=U * float(sol['u'].max()), Re_p=w['rho'] * U * float(sol['u'].max()) * D['d_p'] / w['mu'])
