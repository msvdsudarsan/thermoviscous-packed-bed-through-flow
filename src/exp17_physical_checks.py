"""Physical checks of the two packed-bed applications (deterministic, reference solver only).

A  External hydraulic check: the Darcy-Forchheimer law with the coefficients fitted by Liu et al. (2024,
   Int. J. Heat Mass Transf. 235, 126229) to their air / glass-sphere and air / wood-pellet measurements,
   and the Ergun closure used in this paper evaluated for the same glass-sphere bed.
B  Effective bed conductivity: exact sizing rule for the through-flow velocity with the Wiener bounds.
C  Model-form sensitivity at the design points (permeability, inertia coefficient, porosity, bed
   conductivity, viscosity in the Darcy term).
D  Variable-property check of the Boussinesq / constant-property model (density, viscosity, specific heat
   and bed conductivity as functions of temperature, exact buoyancy, mass-flux based through-flow).
E  Particle-size design: through-flow pressure loss and hydraulic power at a fixed heat flux.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_bvp
from common import *
import application as app
from model import reference_solution

G_GRAV = app.G_GRAV
out = {}

# ------------------------------------------------------------------ A: Liu et al. (2024)
LIU = dict(mu=1.90e-5, rho=1.20,                                  # air at 293 K as used by Liu et al.
           glass=dict(K=2.95e-7, beta=1.22e3, d=0.016, label='glass spheres'),
           wood=dict(K=9.82e-8, beta=3.04e3, d=0.0065, label='wood pellets'))
V_LIU = (0.028, 0.10, 0.20, 0.30, 0.451)                         # m/s, inside the measured range 0.028-0.451
rows = []
for key in ('glass', 'wood'):
    c = LIU[key]
    for v in V_LIU:
        dar = LIU['mu'] / c['K'] * v
        forch = LIU['rho'] * c['beta'] * v**2
        rows.append(dict(medium=c['label'], v=v, Re=LIU['rho'] * v * c['d'] / LIU['mu'], darcy=dar, forch=forch,
                         total=dar + forch, forch_fraction=forch / (dar + forch)))
out['liu_law'] = rows


def ergun(d, eps):
    return d**2 * eps**3 / (150 * (1 - eps)**2), 1.75 * (1 - eps) / (eps**3 * d)   # k_p (m^2), beta (1/m)


eps_dem = 0.379        # global porosity of the DEM glass-sphere bed of Liu et al. (experimental value not reported)
kE, bE = ergun(0.016, eps_dem)
cmp = []
for v in V_LIU:
    fit = LIU['mu'] / LIU['glass']['K'] * v + LIU['rho'] * LIU['glass']['beta'] * v**2
    erg = LIU['mu'] / kE * v + LIU['rho'] * bE * v**2
    cmp.append(dict(v=v, fitted=fit, ergun=erg, rel_dev=erg / fit - 1))
eps_match_K = brentq(lambda e: ergun(0.016, e)[0] - LIU['glass']['K'], 0.30, 0.45)
eps_match_b = brentq(lambda e: ergun(0.016, e)[1] - LIU['glass']['beta'], 0.30, 0.45)
out['ergun_check'] = dict(eps=eps_dem, k_p=kE, beta=bE, dev_K=kE / LIU['glass']['K'] - 1, dev_beta=bE / LIU['glass']['beta'] - 1,
                          rows=cmp, eps_matching_K=eps_match_K, eps_matching_beta=eps_match_b,
                          ergun_at=[dict(eps=e, k_p=ergun(0.016, e)[0], beta=ergun(0.016, e)[1]) for e in (0.36, 0.37, 0.38, 0.39, 0.40)])
print('Ergun check', out['ergun_check']['dev_K'], out['ergun_check']['dev_beta'], eps_match_K, eps_match_b)

# ------------------------------------------------------------------ designs
WATER = dict(app.DESIGN)
AIR = dict(Tc=30.0, Th=50.0, h=0.050, d_p=0.005, eps=0.38, dpdx=50.0, k_s=1.0, km='nominal', kfac=1.0, bfac=1.0)
CASES = dict(water=('Water', WATER, 5000.0), air=('Air', AIR, 200.0))


def set_case(name):
    fluid, D, q = CASES[name]
    app.use_fluid(fluid)
    return D, q


def v0_exact(w, km, h, dT, q):
    """Through-flow velocity from q = rho cp v0 dT / (1 - exp(-a)), a = rho cp v0 h / k_m."""
    v00 = q / (w['rho'] * w['cp'] * dT)
    f = lambda v: w['rho'] * w['cp'] * v * dT / (-np.expm1(-w['rho'] * w['cp'] * v * h / km)) - q
    if km * dT / h >= q:            # conduction alone already carries the target flux
        return 0.0, v00
    return brentq(f, 1e-6 * v00, v00, xtol=1e-15), v00


def design_point(D, q):
    p0, info = app.to_dimensionless(0.0, D)
    w = info['w']
    v0, v00 = v0_exact(w, info['k_m'], D['h'], D['Th'] - D['Tc'], q)
    S = w['rho'] * v0 * D['h'] / w['mu']
    p, info = app.to_dimensionless(S, D)
    sol = reference_solution(p, n=4001)
    d = app.dimensional_results(sol, p, info, D)
    r = {k: float(v) for k, v in d.items()}
    r.update(S=S, v0=v0, v0_sensible=v00, a=p.Pr * S, k_m=info['k_m'], K=p.K)
    return r, p, info, sol


# ------------------------------------------------------------------ B: bed conductivity and sizing rule
out['conductivity'] = {}
for name in CASES:
    D, q = set_case(name)
    w = app.water(D['Tc'])
    rr = []
    for mode in ('series', 'nominal', 'parallel'):
        km = app.bed_conductivity(w['k'], D['eps'], D['k_s'], mode)
        v0, v00 = v0_exact(w, km, D['h'], D['Th'] - D['Tc'], q)
        a = w['rho'] * w['cp'] * v0 * D['h'] / km
        rr.append(dict(mode=mode, k_m=km, v0=v0, v0_sensible=v00, a=a, ratio=v0 / v00, conduction_flux=km * (D['Th'] - D['Tc']) / D['h'],
                       Pe_p=w['rho'] * w['cp'] * v0 * D['d_p'] / w['k']))
    out['conductivity'][name] = dict(k_f=w['k'], rows=rr)
    print(name, rr)

# ------------------------------------------------------------------ C: model-form sensitivity at the design point
out['sensitivity'] = {}
for name in CASES:
    D, q = set_case(name)
    base, p, info, _ = design_point(D, q)
    S0 = base['S']
    scen = [('baseline', {}),
            ('k_p x 0.80', dict(kfac=0.80)), ('k_p x 1.20', dict(kfac=1.20)),
            ('inertia x 0.80', dict(bfac=0.80)), ('inertia x 1.20', dict(bfac=1.20)),
            ('porosity 0.36', dict(eps=0.36)), ('porosity 0.40', dict(eps=0.40)),
            ('k_m series bound', dict(km='series')), ('k_m parallel bound', dict(km='parallel')),
            ('local viscosity in Darcy term', dict(dm=1.0))]
    rr = []
    for lab, mod in scen:
        Dm = dict(D)
        dm = mod.pop('dm', 0.0) if 'dm' in mod else 0.0
        Dm.update(mod)
        # same through-flow velocity v0 as the baseline design
        pm, im = app.to_dimensionless(S0, Dm)
        pm = pm.but(dm=dm)
        sol = reference_solution(pm, n=4001)
        d = app.dimensional_results(sol, pm, im, Dm)
        # design velocity for the target heat flux with this scenario
        v0s, _ = v0_exact(im['w'], im['k_m'], Dm['h'], Dm['Th'] - Dm['Tc'], q)
        rr.append(dict(scenario=lab, q_hot=float(d['q_hot']), U_mean=float(d['U_mean']), dp_n=float(d['dp_n']),
                       power=float(d['power']), power_n=float(d['power_n']), v0_star=v0s, K=pm.K))
    out['sensitivity'][name] = dict(baseline=base, rows=rr)
    print(name, [(r['scenario'], round(r['q_hot'], 2), round(1e3 * r['U_mean'], 4), round(1e3 * r['v0_star'], 5)) for r in rr])


# ------------------------------------------------------------------ D: variable-property model
def variable_property(D, S, n_tab=41):
    """Temperature-dependent rho, mu, cp and k_m; exact buoyancy (rho_c - rho(T)) g; Darcy term with the local
    viscosity; Forchheimer term with the local density; through-flow mass flux rho v = rho_c v0 constant."""
    p, info = app.to_dimensionless(S, D)
    w0, U, h, dT = info['w'], info['U_ref'], D['h'], D['Th'] - D['Tc']
    th_t = np.linspace(0, 1, n_tab)
    props = [app.water(D['Tc'] + dT * t) for t in th_t]
    km0 = info['k_m']
    tab = dict(mu=np.array([q['mu'] for q in props]) / w0['mu'], rho=np.array([q['rho'] for q in props]) / w0['rho'],
               cp=np.array([q['cp'] for q in props]) / w0['cp'],
               k=np.array([app.bed_conductivity(q['k'], D['eps'], D['k_s'], D['km']) for q in props]) / km0)
    buoy = (w0['rho'] - np.array([q['rho'] for q in props])) * G_GRAV * h**2 / (w0['mu'] * U)
    # smooth quartic fits in theta (largest fit error is stored); piecewise-linear tables stall the collocation solver
    cf = {k: np.polyfit(th_t, v, 4) for k, v in tab.items()}
    cb = np.polyfit(th_t, buoy, 4)
    fit_err = max(float(np.max(np.abs(np.polyval(cf[k], th_t) / tab[k] - 1))) for k in tab)
    f = lambda key, th: np.polyval(cf[key], th)
    B = lambda th: np.polyval(cb, th)
    Prm = p.Pr

    def rhs(y, Y):
        u, qq, th, r = Y
        mu = f('mu', th)
        up = qq / mu
        dq = p.S * up + p.K * mu * u + p.F * f('rho', th) * np.abs(u) * u - p.G - B(th)
        thp = r / f('k', th)
        dr = Prm * p.S * f('cp', th) * thp
        return np.vstack([up, dq, thp, dr])

    bc = lambda a, b: np.array([a[0], b[0], a[2], b[2] - 1.0])
    ref = reference_solution(p, n=40001)
    y = 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, 801)))
    I = lambda a: np.interp(y, ref['y'], a)
    Y0 = np.vstack([I(ref['u']), I(np.exp(-p.alpha * ref['theta']) * ref['up']), I(ref['theta']), I(ref['thp'])])
    sol = solve_bvp(rhs, bc, y, Y0, tol=1e-8, max_nodes=300000)
    if not sol.success:
        raise RuntimeError(sol.message)
    yy = np.linspace(0, 1, 4001)
    u, qq, th, r = sol.sol(yy)
    q_hot = km0 * dT / h * r[-1]                     # k_m(T_h) theta'(1) = r(1) * k_m(T_c)
    d_const = app.dimensional_results(ref, p, info, D)
    return dict(q_hot_var=float(q_hot), q_hot_const=float(d_const['q_hot']),
                U_mean_var=float(U * np.trapezoid(u, yy)), U_mean_const=float(d_const['U_mean']),
                rho_change=float(1 - tab['rho'][-1]), mu_change=float(tab['mu'][-1] - 1), k_change=float(tab['k'][-1] - 1),
                cp_change=float(tab['cp'][-1] - 1), fit_err=fit_err)


out['variable_property'] = {}
for name in CASES:
    D, q = set_case(name)
    base = out['sensitivity'][name]['baseline']
    vp = variable_property(D, base['S'])
    vp['rel_q'] = vp['q_hot_var'] / vp['q_hot_const'] - 1
    vp['rel_U'] = vp['U_mean_var'] / vp['U_mean_const'] - 1
    out['variable_property'][name] = vp
    print(name, vp)
# air with the larger temperature difference of the earlier draft (30-70 C)
D, q = set_case('air')
D70 = dict(D, Th=70.0)
w = app.water(30.0)
_, i70 = app.to_dimensionless(0.0, D70)
v0_70, _ = v0_exact(w, i70['k_m'], D70['h'], 40.0, 400.0)
vp = variable_property(D70, w['rho'] * v0_70 * D70['h'] / w['mu'])
vp['rel_q'] = vp['q_hot_var'] / vp['q_hot_const'] - 1
vp['rel_U'] = vp['U_mean_var'] / vp['U_mean_const'] - 1
out['variable_property']['air_30_70C'] = vp
print('air 30-70', vp)

# ------------------------------------------------------------------ E: particle size at fixed heat flux
out['particle_size'] = {}
for name, dps in (('water', (1e-3, 1.25e-3, 2e-3, 2.5e-3, 4e-3)),
                  ('air', (2.5e-3, 3.125e-3, 5e-3, 6.25e-3, 10e-3))):
    D, q = set_case(name)
    rr = []
    for dp in dps:
        Dd = dict(D, d_p=dp)
        b, pp, ii, _ = design_point(Dd, q)
        rr.append(dict(d_p=dp, ratio=D['h'] / dp, K=b['K'], v0=b['v0'], dp_n=b['dp_n'], dp_n_inertial=b['dp_n_inertial'],
                       power_n=b['power_n'], U_mean=b['U_mean'], power=b['power'], q_per_power_n=q / b['power_n'],
                       Re_p=b['Re_p'], feasible=bool(D['h'] / dp >= 10 - 1e-9)))
    out['particle_size'][name] = rr
    print(name, [(r['ratio'], r['dp_n'], r['power_n']) for r in rr])

# ------------------------------------------------------------------ F: local thermal equilibrium check
def ltne(D, S, Nu_p):
    """Steady two-temperature model with the same total conductivity k_m: fluid share eps*k_f, solid share
    k_m - eps*k_f, interphase coefficient h_sf = Nu_p k_f / d_p on the specific area 6(1-eps)/d_p; both phases
    at the plate temperatures. Returns the hot-plate flux relative to the one-temperature model and the largest
    phase-temperature difference."""
    p, info = app.to_dimensionless(S, D)
    w, km, h = info['w'], info['k_m'], D['h']
    kf = D['eps'] * w['k'] / km; ks = 1.0 - kf
    hsa = Nu_p * w['k'] / D['d_p'] * 6 * (1 - D['eps']) / D['d_p']
    N = hsa * h**2 / km
    a = p.Pr * p.S
    def rhs(y, Y):
        tf, qf, ts, qs = Y            # q = conductivity share * theta'
        dtf, dts = qf / kf, qs / ks
        return np.vstack([dtf, a * dtf + N * (tf - ts), dts, -N * (tf - ts)])
    bc = lambda A, B: np.array([A[0], B[0] - 1, A[2], B[2] - 1])
    y = 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, 801)))
    th = np.expm1(a * y) / np.expm1(a); dth = a * np.exp(a * y) / np.expm1(a)
    sol = solve_bvp(rhs, bc, y, np.vstack([th, kf * dth, th, ks * dth]), tol=1e-8, max_nodes=200000)
    yy = np.linspace(0, 1, 20001); tf, qf, ts, qs = sol.sol(yy)
    q_ltne = (qf[-1] + qs[-1]); q_lte = a / (-np.expm1(-a))
    return dict(Nu_p=Nu_p, N=N, a=a, NTU=N / a, Bi_s=Nu_p * w['k'] / D['d_p'] * D['d_p'] / 6 / D['k_s'],
                success=bool(sol.success), q_rel=float(q_ltne / q_lte - 1), max_dtheta=float(np.max(np.abs(tf - ts))),
                thermal_layer_over_dp=float(h / a / D['d_p']))

out['ltne'] = {}
for name in CASES:
    D, q = set_case(name)
    S = out['sensitivity'][name]['baseline']['S']
    out['ltne'][name] = [ltne(D, S, Nu) for Nu in (0.5, 2.0, 10.0)]
    print('LTNE', name, out['ltne'][name])

save_json('physical_checks.json', out)
print('done')
