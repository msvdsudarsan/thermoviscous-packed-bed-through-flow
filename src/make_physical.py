"""Tables and Fig8 for the physical checks (exp17), the revised applications (exp7, exp16) and the
extended regime map (exp11b, exp11c). Writes LaTeX table bodies to ../paper_tables and Fig8 to figures/journal."""
import numpy as np
from common import *

TAB = os.path.join(ROOT, 'paper_tables'); os.makedirs(TAB, exist_ok=True)
JF = os.path.join(FIG, 'journal'); os.makedirs(JF, exist_ok=True)
L = lambda n: json.load(open(os.path.join(RES, n)))
def w(name, s):
    open(os.path.join(TAB, name), 'w').write(s.rstrip('\n').rstrip('\\').rstrip('\\') + '\n')
def num(x, d=1):
    if x == 0: return '0'
    if 0.1 <= abs(x) < 100: return f'{x:.{d+1}g}'
    e = int(np.floor(np.log10(abs(x)))); m = x / 10**e
    return f'{m:.{d}f}$\\times10^{{{e}}}$'
def sci(x, d=1):
    if x == 0: return '0'
    e = int(np.floor(np.log10(abs(x)))); m = x / 10**e
    return f'{m:.{d}f}$\\times10^{{{e}}}$'

pc = L('physical_checks.json')

# ---- Liu et al. law
s = ''
for r in pc['liu_law']:
    if r['v'] in (0.028, 0.2, 0.451):
        s += f"{r['medium']} & {r['v']:.3f} & {r['Re']:.1f} & {r['darcy']:.2f} & {r['forch']:.2f} & {r['total']:.2f} & {100*r['forch_fraction']:.0f}\\\\\n"
w('liu.tex', s)
ec = pc['ergun_check']; s = ''
for r in ec['rows']:
    s += f"{r['v']:.3f} & {r['fitted']:.2f} & {r['ergun']:.2f} & {100*r['rel_dev']:+.1f}\\\\\n"
w('ergun.tex', s)

# ---- bed conductivity
s = ''
lab = {'series': 'lower bound (series)', 'nominal': 'nominal (geometric mean)', 'parallel': 'upper bound (parallel)'}
for fl, nm in (('water', 'Water'), ('air', 'Air')):
    for r in pc['conductivity'][fl]['rows']:
        v0 = f"{1e3*r['v0']:.4f}" if r['v0'] > 0 else '0 (conduction suffices)'
        s += f"{nm} & {lab[r['mode']]} & {r['k_m']:.3f} & {r['conduction_flux']:.0f} & {v0} & {r['a']:.2f}\\\\\n"
w('km.tex', s)

# ---- model-form sensitivity
s = ''
for fl, nm in (('water', 'Water'), ('air', 'Air')):
    rows = pc['sensitivity'][fl]['rows']; b = rows[0]
    for r in rows:
        sc = {'baseline': 'baseline', 'k_p x 0.80': '$k_p\\times0.80$', 'k_p x 1.20': '$k_p\\times1.20$',
              'inertia x 0.80': 'inertia $\\times0.80$', 'inertia x 1.20': 'inertia $\\times1.20$',
              'porosity 0.36': '$\\varepsilon=0.36$', 'porosity 0.40': '$\\varepsilon=0.40$',
              'k_m series bound': '$k_m$ series bound', 'k_m parallel bound': '$k_m$ parallel bound',
              'local viscosity in Darcy term': 'local viscosity in Darcy term'}[r['scenario']]
        s += (f"{nm} & {sc} & {r['q_hot']:.1f} & {1e3*r['v0_star']:.4f} & {1e3*r['U_mean']:.3f} ({100*(r['U_mean']/b['U_mean']-1):+.1f}\\%)"
              f" & {r['dp_n']:.3f}\\\\\n")
w('sens.tex', s)

# ---- variable properties
vp = pc['variable_property']; s = ''
for key, nm in (('water', 'Water, 30--40\\,$^\\circ$C'), ('air', 'Air, 30--50\\,$^\\circ$C'), ('air_30_70C', 'Air, 30--70\\,$^\\circ$C')):
    r = vp[key]
    s += (f"{nm} & {100*r['rho_change']:.1f} & {100*r['mu_change']:+.1f} & {100*r['k_change']:+.1f} & {r['q_hot_const']:.1f} & {r['q_hot_var']:.1f} ({100*r['rel_q']:+.2f}\\%)"
          f" & {1e3*r['U_mean_const']:.3f} & {1e3*r['U_mean_var']:.3f} ({100*r['rel_U']:+.2f}\\%)\\\\\n")
w('varprop.tex', s)

# ---- local thermal equilibrium check
s = ''
for fl, nm in (('water', 'Water'), ('air', 'Air')):
    for r in pc['ltne'][fl]:
        s += f"{nm} & {r['Nu_p']:.1f} & {r['N']:.0f} & {r['NTU']:.1f} & {r['Bi_s']:.3f} & {100*r['max_dtheta']:.1f} & {100*r['q_rel']:+.2f}\\\\\n"
w('ltne.tex', s)

# ---- particle size design
s = ''
for fl, nm in (('water', 'Water'), ('air', 'Air')):
    for r in pc['particle_size'][fl]:
        s += (f"{nm} & {1e3*r['d_p']:.2f} & {r['ratio']:.0f} & {sci(r['K'], 2)} & {r['dp_n']:.3f} & {100*r['dp_n_inertial']/r['dp_n']:.1f}"
              f" & {sci(r['power_n'], 2)} & {r['power']:.4f} & {'yes' if r['feasible'] else 'no'}\\\\\n")
w('dpdesign.tex', s)

# ---- applications: inputs (water and air side by side)
aw, aa = L('application.json'), L('air_application.json')
def inputs(a, fluid):
    D, wp, der = a['design'], a['water_properties'] if 'water_properties' in a else a['air_properties'], a['derived']
    return D, wp, der
Dw, ww, dw = aw['design'], aw['water_properties'], aw['derived']
Da, wa, da = aa['design'], aa['air_properties'], aa['derived']
rows = [
    ('Plate temperatures (cold, hot), $^\\circ$C', f"{Dw['Tc']:.0f}, {Dw['Th']:.0f}", f"{Da['Tc']:.0f}, {Da['Th']:.0f}", 'assumed'),
    ('Gap $h$ (mm)', f"{1e3*Dw['h']:.0f}", f"{1e3*Da['h']:.0f}", 'assumed'),
    ('Glass-sphere diameter $d_p$ (mm)', f"{1e3*Dw['d_p']:.1f}", f"{1e3*Da['d_p']:.1f}", 'assumed ($h/d_p=10$)'),
    ('Porosity $\\varepsilon$', f"{Dw['eps']:.2f}", f"{Da['eps']:.2f}", 'assumed'),
    ('Solid conductivity $k_s$ (W\\,m$^{-1}$\\,K$^{-1}$)', f"{Dw['k_s']:.1f}", f"{Da['k_s']:.1f}", 'assumed'),
    ('Pressure gradient $-\\mathrm{d}p/\\mathrm{d}x$ (Pa\\,m$^{-1}$)', f"{Dw['dpdx']:.0f}", f"{Da['dpdx']:.0f}", 'assumed'),
    ('Density $\\rho$ at $T_c$ (kg\\,m$^{-3}$)', f"{ww['rho']:.1f}", f"{wa['rho']:.4f}", 'CoolProp'),
    ('Viscosity $\\mu_0$ at $T_c$ (mPa\\,s)', f"{1e3*ww['mu']:.4f}", f"{1e3*wa['mu']:.5f}", 'CoolProp'),
    ('Specific heat $c_p$ (J\\,kg$^{-1}$\\,K$^{-1}$)', f"{ww['cp']:.1f}", f"{wa['cp']:.1f}", 'CoolProp'),
    ('Fluid conductivity $k_f$ (W\\,m$^{-1}$\\,K$^{-1}$)', f"{ww['k']:.4f}", f"{wa['k']:.5f}", 'CoolProp'),
    ('Bed conductivity $k_m$ (W\\,m$^{-1}$\\,K$^{-1}$)', f"{dw['k_m']:.4f}", f"{da['k_m']:.4f}", 'Eq.~(\\ref{eq:km})'),
    ('Permeability $k_p$ (m$^2$)', sci(dw['k_p'], 3), sci(da['k_p'], 3), 'Ergun'),
    ('Forchheimer coefficient $c_F$', f"{dw['c_F']:.3f}", f"{da['c_F']:.3f}", 'Ergun'),
    ('Darcy velocity scale $U$ (mm\\,s$^{-1}$)', f"{1e3*dw['U_ref']:.3f}", f"{1e3*da['U_ref']:.2f}", 'derived'),
    ('Viscosity exponent $\\alpha$ (fit)', f"{aw['dimensionless']['alpha']:.4f}", f"{aa['dimensionless']['alpha']:.4f}", 'derived'),
    ('Required hot-plate flux $q$ (W\\,m$^{-2}$)', '5000', '200', 'design target'),
]
w('app_inputs.tex', ''.join(f"{a} & {b} & {c} & {d}\\\\\n" for a, b, c, d in rows))
pw, pa = aw['params_star'], aa['params_star']
rows = [('$K$', sci(pw['K'], 3), sci(pa['K'], 3)), ('$F$', sci(pw['F'], 3), sci(pa['F'], 3)), ('$G$', sci(pw['G'], 3), sci(pa['G'], 3)),
        ('$\\beta$', f"{pw['beta']:.1f}", f"{pa['beta']:.1f}"), ('$\\Pr_m=\\mu_0c_p/k_m$', f"{pw['Pr']:.4f}", f"{pa['Pr']:.4f}"),
        ('$\\Ec$', sci(pw['Ec'], 2), sci(pa['Ec'], 2)), ('$\\alpha$', f"{pw['alpha']:.4f}", f"{pa['alpha']:.4f}"), ('$\\lambda$', '0', '0'),
        ('$S^{\\ast}$ (design)', f"{aw['S_star']:.3f}", f"{aa['S_star']:.3f}"), ('$a^{\\ast}=\\Pr_mS^{\\ast}$', f"{pw['Pr']*aw['S_star']:.3f}", f"{pa['Pr']*aa['S_star']:.3f}")]
w('app_params.tex', ''.join(f"{a} & {b} & {c}\\\\\n" for a, b, c in rows))
rw, ra = aw['reference'], aa['reference']
rows = [('Through-flow velocity $v_0$ (mm\\,s$^{-1}$)', f"{1e3*rw['v0']:.4f}", f"{1e3*ra['v0']:.4f}"),
        ('Hot-plate Nusselt number', f"{rw['Nu_hot']:.3f}", f"{ra['Nu_hot']:.3f}"),
        ('Mean axial velocity (mm\\,s$^{-1}$)', f"{1e3*rw['U_mean']:.3f}", f"{1e3*ra['U_mean']:.3f}"),
        ('Particle Reynolds number (peak velocity)', f"{rw['Re_p']:.1f}", f"{ra['Re_p']:.1f}"),
        ('Through-bed pressure difference $\\Delta p_n$ (Pa)', f"{rw['dp_n']:.3f}", f"{ra['dp_n']:.3f}"),
        ('\\quad inertial share of $\\Delta p_n$ (\\%)', f"{100*rw['dp_n_inertial']/rw['dp_n']:.1f}", f"{100*ra['dp_n_inertial']/ra['dp_n']:.1f}"),
        ('Through-flow power $P_n$ (W\\,m$^{-2}$)', sci(rw['power_n'], 2), sci(ra['power_n'], 2)),
        ('Axial power $P_x$ (W\\,m$^{-2}$)', f"{rw['power']:.4f}", f"{ra['power']:.4f}"),
        ('$q/P_n$', sci(5000 / rw['power_n'], 2), sci(200 / ra['power_n'], 2)),
        ('$q/(P_x+P_n)$', sci(5000 / (rw['power'] + rw['power_n']), 2), sci(200 / (ra['power'] + ra['power_n']), 2))]
w('app_results.tex', ''.join(f"{a} & {b} & {c}\\\\\n" for a, b, c in rows))

# ---- solvers at the design points
def solv(a, fl):
    s = ''
    for r in a['fem']:
        s += f"{fl} & FEM P2, {r['ne']} el. & {num(r['err_u'])} & {num(r['err_theta'])} & {r['q_hot']:.1f} & {r['seconds']:.1f}\\\\\n"
    for v, nm in (('plain', 'PINN, plain'), ('scaled', 'PINN, scaled residuals'), ('scaled + exp. base', 'PINN, scaled + exp.\\ base')):
        rr = [x for x in a['pinn'] if x['variant'] == v]
        eu = [x['err_u'] for x in rr]; et = [x['err_theta'] for x in rr]; qq = [x['q_hot'] for x in rr]
        s += (f"{fl} & {nm} & {num(min(eu))}--{num(max(eu))} & {num(min(et))}--{num(max(et))} & {min(qq):.0f}--{max(qq):.0f}"
              f" & {np.mean([x['seconds'] for x in rr]):.0f}\\\\\n")
    return s
w('app_solvers.tex', solv(aw, 'Water') + solv(aa, 'Air'))

# ---- regime map (K up to 1e5)
rg = L('regime_seeds.json'); fe = {(r['K'], r['a']): r for r in L('regime_fem.json')}
s = ''
for r in rg:
    f = fe[(r['K'], r['a'])]
    Ks = f"{r['K']:.0f}" if r['K'] < 1e4 else sci(r['K'], 0).replace('1.0$\\times', '$')
    s += f"{Ks} & {r['a']:.0f} & {num(f['fem128']['err_u'])} / {num(f['fem128']['err_t'])} & {num(f['fem512']['err_u'])} / {num(f['fem512']['err_t'])}"
    for v in ('plain', 'scaled', 'proposed'):
        x = r[v]
        s += f" & {num(x['med_u'])} / {num(x['med_t'])}; {x['n_fail']}/{r['n_seeds']}"
    s += '\\\\\n'
w('regime.tex', s)

# ---- Fig8
import matplotlib.pyplot as plt
W2 = 17 / 2.54
fig, ax = plt.subplots(1, 3, figsize=(W2, 2.4), layout='constrained')
v = np.linspace(0.028, 0.451, 100)
mu, rho = 1.90e-5, 1.20
LIUK, LIUB = 2.95e-7, 1.22e3
for (K, b, ls, lab) in ((2.95e-7, 1.22e3, '-', 'glass spheres, fit'), (9.82e-8, 3.04e3, '--', 'wood pellets, fit')):
    ax[0].plot(v, mu / K * v + rho * b * v**2, color='#0072B2' if ls == '-' else '#E69F00', ls='-', lw=1.4, label=lab)
ax[0].fill_between(v, mu / LIUK * v + rho * LIUB * v**2 - 6.6, mu / LIUK * v + rho * LIUB * v**2 + 6.6, color='#0072B2', alpha=0.18, lw=0, label='$\\pm6.6$ Pa m$^{-1}$')
ax[0].plot(v, mu / ec['k_p'] * v + rho * ec['beta'] * v**2, color='#D55E00', ls='--', lw=1.4, label='Ergun, glass')
ax[0].set_xlabel('Superficial velocity (m s$^{-1}$)'); ax[0].set_ylabel('$\\Delta p/L$ (Pa m$^{-1}$)'); ax[0].legend(loc='upper left')
ax[0].text(0.95, 0.06, '(a)', transform=ax[0].transAxes, ha='right')
# (b) air: design velocity against bed conductivity
from scipy.optimize import brentq
wa_ = aa['air_properties']; Da_ = aa['design']; dT = Da_['Th'] - Da_['Tc']
km = np.linspace(0.03, 0.6, 200); v0 = []
for k in km:
    if k * dT / Da_['h'] >= 200: v0.append(0.0); continue
    f = lambda vv: wa_['rho'] * wa_['cp'] * vv * dT / (-np.expm1(-wa_['rho'] * wa_['cp'] * vv * Da_['h'] / k)) - 200
    v0.append(brentq(f, 1e-9, 1))
ax[1].plot(km, 1e3 * np.array(v0), '-', color='#0072B2', lw=1.4, label='exact rule')
ax[1].axhline(1e3 * 200 / (wa_['rho'] * wa_['cp'] * dT), color='#D55E00', ls='--', lw=0.8, label='$q/(\\rho c_p\\Delta T)$')
for r in pc['conductivity']['air']['rows']:
    ax[1].axvline(r['k_m'], color='0.5', ls=':', lw=0.8)
ax[1].set_xlabel('Bed conductivity $k_m$ (W m$^{-1}$ K$^{-1}$)'); ax[1].set_ylabel('$v_0$ for 200 W m$^{-2}$ (mm s$^{-1}$)'); ax[1].legend(loc='lower left')
ax[1].text(0.95, 0.9, '(b)', transform=ax[1].transAxes, ha='right')
for fl, mk, col in (('water', 'o', '#0072B2'), ('air', 's', '#D55E00')):
    rr = pc['particle_size'][fl]
    ax[2].loglog([r['ratio'] for r in rr], [r['dp_n'] for r in rr], '-', color=col, marker=mk, ms=3.5, mfc='white', label=fl)
ax[2].axvline(10, color='#009E73', ls=':', lw=1.0)
ax[2].set_xlabel('$h/d_p$'); ax[2].set_ylabel('$\\Delta p_n$ (Pa)'); ax[2].legend(loc='upper left')
ax[2].text(0.95, 0.06, '(c)', transform=ax[2].transAxes, ha='right')
for ext in ('pdf', 'eps'):
    fig.savefig(os.path.join(JF, f'Fig8.{ext}'))
print('physical tables and Fig8 written')
