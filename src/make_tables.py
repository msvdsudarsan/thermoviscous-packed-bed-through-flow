"""Turn the JSON outputs in results/ into LaTeX tables so that the manuscript never contains hand-typed numbers."""
import json, os, numpy as np
from common import RES
OUT = os.path.join(os.path.dirname(RES), 'paper_tables')
os.makedirs(OUT, exist_ok=True)
L = lambda n: json.load(open(os.path.join(RES, n)))
e = lambda x: f'{x:.2e}'.replace('e-0', r'\mathrm{e}{-}').replace('e-', r'\mathrm{e}{-}')
def num(x): return f'${x:.2f}$' if abs(x) >= 1 else f'${e(x)}$'
def w(name, s):
    # last row must not end with a row break: main.tex adds it after \input (avoids a LaTeX look-ahead problem at end of file)
    s = s.rstrip()
    if s.endswith('\\\\'):
        s = s[:-2]
    open(os.path.join(OUT, name), 'w').write(s)

# FEM convergence
rows = L('fem_convergence.json'); s = ''
prev = None
for r in rows:
    rate_u = '--' if prev is None else f"{np.log2(prev['err_u']/r['err_u']):.2f}"
    s += f"{r['ne']} & {r['ndof']} & {num(r['err_u'])} & {rate_u} & {num(r['err_theta'])} & {r['seconds']:.2f}\\\\\n"
    prev = r
w('fem.tex', s)

# forward PINN
d = L('forward_pinn.json'); s = ''
for k, v in d.items():
    if k.startswith('FEM'):
        s += f"{k} & {num(v['err_u_mean'])} & -- & {num(v['err_t_mean'])} & -- & -- & --\\\\\n"
    else:
        s += f"{k} & {num(v['err_u_mean'])} & {num(v['err_u_std'])} & {num(v['err_t_mean'])} & {num(v['err_t_std'])} & {v['seconds_mean']:.0f} & {v['residual_max_over_mean']:.1f}\\\\\n"
w('forward.tex', s)

# parametric physical study (wall quantities)
d = L('parametric_study.json'); s = ''
names = {'S': '$S$', 'K': '$K$', 'F': '$F$', 'Pr': r'$\mathrm{Pr}$', 'Ec': r'$\mathrm{Ec}$',
         'alpha': r'$\alpha$', 'lam': r'$\lambda$', 'beta': r'$\beta$'}
for k, rows in d.items():
    for i, r in enumerate(rows):
        s += f"{names[k] if i == 0 else ''} & {r['value']} & {r['u_max']:.4f} & {r['tau_lower']:.4f} & {r['tau_upper']:.4f} & {r['Nu_lower']:.4f} & {r['Nu_upper']:.4f}\\\\\n"
    s += '\\midrule\n'
w('physics.tex', s.rsplit('\\midrule\n', 1)[0])

# inverse
d = L('inverse.json'); s = ''
for n in sorted({x['noise'] for x in d}):
    r = [x for x in d if x['noise'] == n]
    s += f"{int(n*100)}\\,\\% & {np.mean([x['K'] for x in r]):.3f} & {100*np.mean([x['err_K'] for x in r]):.2f} & {100*np.max([x['err_K'] for x in r]):.2f} & {np.mean([x['Pr'] for x in r]):.3f} & {100*np.mean([x['err_Pr'] for x in r]):.2f} & {100*np.max([x['err_Pr'] for x in r]):.2f}\\\\\n"
w('inverse.tex', s)
if os.path.exists(os.path.join(RES, 'parametric_pinn.json')):
    d = L('parametric_pinn.json')
    w('surrogate.tex', f"""Training time (s) & {d['train_seconds']:.0f}\\\\
Mean rel. $L^2$ error, $u$ & {num(d['mean_err_u'])}\\\\
Max rel. $L^2$ error, $u$ & {num(d['max_err_u'])}\\\\
Mean rel. $L^2$ error, $\\theta$ & {num(d['mean_err_theta'])}\\\\
Max rel. $L^2$ error, $\\theta$ & {num(d['max_err_theta'])}\\\\
Reference solver, time per case (s) & {d['ref_seconds_per_solve']:.3f}\\\\
Surrogate, time per evaluation (s) & {d['pinn_seconds_per_eval']:.4f}\\\\
""")

# ---------------------------------------------------------------- new tables
import numpy as np
f3 = lambda x: f'{x:.3g}'
# verification against exact / manufactured solutions
d = L('validation.json'); s = ''
lab = {'closed_form_u_theta': r'closed form, $\alpha=F=\lambda=\mathrm{Ec}=0$',
       'closed_form_u_only': r'closed form for $u$, $\alpha=\beta=F=0$',
       'manufactured': 'manufactured solution, full model'}
for k, v in d.items():
    fe = {r['ne']: r for r in v['fem']}
    pu = np.mean([r['err_u'] for r in v['pinn']])
    s += f"{lab[k]} & {num(v['ref_err_u'])} & {num(fe[16]['err_u'])} & {num(fe[64]['err_u'])} & {fe[64]['rate_u']:.2f} & {num(pu)}\\\\\n"
w('validation.tex', s)

# application: inputs, parameters, results
a = L('application.json'); D = a['design']; wp = a['water_properties']; dm = a['params_star']; ref = a['reference']; der = a['derived']
s = (f"Plate temperatures (cold, hot) & {D['Tc']:.0f}, {D['Th']:.0f}\\,$^\\circ$C & assumed\\\\\n"
     f"Channel gap $h$ & {1e3*D['h']:.0f}\\,mm & assumed\\\\\n"
     f"Bed particle diameter $d_p$ & {1e3*D['d_p']:.1f}\\,mm & assumed\\\\\n"
     f"Bed porosity $\\varepsilon$ & {D['eps']:.2f} & assumed\\\\\n"
     f"Driving pressure gradient $-\\mathrm{{d}}p/\\mathrm{{d}}x$ & {D['dpdx']:.0f}\\,Pa\\,m$^{{-1}}$ & assumed\\\\\n"
     f"Density $\\rho$ (30\\,$^\\circ$C) & {wp['rho']:.1f}\\,kg\\,m$^{{-3}}$ & IAPWS via CoolProp\\\\\n"
     f"Viscosity $\\mu_0$ (30\\,$^\\circ$C) & {1e3*wp['mu']:.4f}\\,mPa\\,s & IAPWS via CoolProp\\\\\n"
     f"Specific heat $c_p$ & {wp['cp']:.0f}\\,J\\,kg$^{{-1}}$\\,K$^{{-1}}$ & IAPWS via CoolProp\\\\\n"
     f"Thermal conductivity $k_f$ & {wp['k']:.4f}\\,W\\,m$^{{-1}}$\\,K$^{{-1}}$ & IAPWS via CoolProp\\\\\n"
     f"Permeability $k_p$ (Ergun) & {der['k_p']:.3g}\\,m$^2$ & derived\\\\\n"
     f"Forchheimer coefficient $c_F$ (Ergun) & {der['c_F']:.3f} & derived\\\\\n"
     f"Darcy velocity scale $U=k_p(-\\mathrm{{d}}p/\\mathrm{{d}}x)/\\mu_0$ & {1e3*der['U_ref']:.2f}\\,mm\\,s$^{{-1}}$ & derived")
w('app_inputs.tex', s)
big = lambda x: f"${x/10**int(np.floor(np.log10(x))):.3f}\\times10^{{{int(np.floor(np.log10(x)))}}}$"
s = (f"$K$ & {big(dm['K'])}\\\\\n$F$ & {big(dm['F'])}\\\\\n$G$ & {big(dm['G'])}\\\\\n$\\beta$ & {dm['beta']:.4g}\\\\\n"
     f"$\\mathrm{{Pr}}$ & {dm['Pr']:.4g}\\\\\n$\\mathrm{{Ec}}$ & {num(dm['Ec'])}\\\\\n$\\alpha$ & {dm['alpha']:.4f}\\\\\n$\\lambda$ & 0\\\\\n$S$ (design value) & {a['S_star']:.3f}")
w('app_params.tex', s)
s = ''
for r in a['sweep']:
    if r['S'] in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        s += f"{r['S']:.0f} & {1e3*r['v0']:.3f} & {1e3*r['U_mean']:.2f} & {r['q_hot']:.0f} & {r['Nu_hot']:.2f} & {r['power']:.4f}\\\\\n"
w('app_sweep.tex', s)
s = f"Reference & -- & {num(0.0)} & {num(0.0)} & {ref['q_hot']:.0f} & --\\\\\n".replace(num(0.0), '--')
for r in a['fem']:
    s += f"FEM P2, {r['ne']} elements & {r['ndof']} & {num(r['err_u'])} & {num(r['err_theta'])} & {r['q_hot']:.0f} & {r['seconds']:.1f}\\\\\n"
for v in ['plain', 'scaled', 'scaled + exp. base']:
    rr = [x for x in a['pinn'] if x['variant'] == v]
    nm = {'plain': 'PINN, plain', 'scaled': 'PINN, scaled residuals', 'scaled + exp. base': 'PINN, scaled + exponential base'}[v]
    s += f"{nm} & -- & {num(np.mean([x['err_u'] for x in rr]))} & {num(np.mean([x['err_theta'] for x in rr]))} & {np.mean([x['q_hot'] for x in rr]):.0f} & {np.mean([x['seconds'] for x in rr]):.0f}\\\\\n"
w('app_solvers.tex', s)

# identifiability
d = L('identifiability.json'); s = ''
for lab_, key in (('$u,\\theta$ data', 'fields'), ('$u,\\theta$ + wall heat flux', 'flux')):
    c = d['crb_noise3_' + key]; m = d['monte_carlo'][key]; pf = d['profile'][key]
    s += f"{lab_} & {c['sd_logK']:.3f} & {c['sd_logPr']:.3f} & {100*m['K_mean']:.1f} & {100*m['Pr_mean']:.1f} & {100*m['Pr_max']:.0f} & [{pf['ci95'][0]:.2f}, {pf['ci95'][1]:.2f}]\\\\\n"
w('ident.tex', s)
s = ''
for S, v in d['crb_vs_S'].items():
    if v: s += f"{float(S):g} & {v['fields']['sd_logPr']:.3f} & {v['flux']['sd_logPr']:.3f}\\\\\n"
w('ident_S.tex', s)

# 4-parameter surrogate, Sobol, UQ
q = L('parametric_pinn_4d.json'); u = L('uq_surrogate.json')
s = (f"Training time (s) & {q['train_seconds']:.0f}\\\\\nMean rel. $L^2$ error, $u$ & {num(q['mean_err_u'])}\\\\\nMedian rel. $L^2$ error, $u$ & {num(q['median_err_u'])}\\\\\n"
     f"Max rel. $L^2$ error, $u$ & {num(q['max_err_u'])}\\\\\nMean rel. $L^2$ error, $\\theta$ & {num(q['mean_err_theta'])}\\\\\nMax rel. $L^2$ error, $\\theta$ & {num(q['max_err_theta'])}\\\\\n"
     f"Reference solver, time per case (s) & {u['timing']['reference_per_eval']:.4f}\\\\\nSurrogate, time per case (s) & {u['timing']['surrogate_per_eval']:.5f}\\\\\n"
     f"Break-even number of cases & {u['timing']['break_even_evals']:.0f}")
w('surrogate4.tex', s)

s = ''
for j, nmq in enumerate(['peak velocity', 'flow rate', r'hot-wall heat flux $\theta^{\prime}(1)$', 'max. wall shear']):
    a1, b1 = u['uq']['surrogate_20000'], u['uq']['reference_1000']
    s += f"{nmq} & {a1['mean'][j]:.4f} & {a1['sd'][j]:.4f} & {a1['p05'][j]:.4f}--{a1['p95'][j]:.4f} & {b1['mean'][j]:.4f} & {b1['sd'][j]:.4f}\\\\\n"
w('uq.tex', s)
acc = u['accuracy_qoi']; s = ''
for k, nmq in (('u_max', 'peak velocity'), ('flow_rate', 'flow rate'), ('heat_flux_hot', r'hot-wall heat flux'), ('wall_shear_max', 'max. wall shear')):
    s += f"{nmq} & {100*acc[k]['mean_rel']:.2f} & {100*acc[k]['max_rel']:.1f}\\\\\n"
w('qoi_acc.tex', s)

# stiffness map and sensor design
st = L('stiffness.json'); s = ''
for r in st:
    s += (f"{r['K']:.0f} & {r['a']:.0f} & {num(r['plain_u'])} & {num(r['plain_t'])} & {num(r['scaled_u'])} & {num(r['scaled_t'])} & "
          f"{num(r['proposed_u'])} & {num(r['proposed_t'])} & {num(r['fem128_u'])} & {num(r['fem128_t'])}\\\\\n")
w('stiffness.tex', s)



# ---- revised sensor table labels, Sobol with intervals, heat-flux error bins, Darcy-viscosity sensitivity
sd = L('sensor_design.json'); mc = sd['monte_carlo']
s = (f"Equispaced & {sd['equispaced']['sd_logK']:.3f} & {sd['equispaced']['sd_logPr']:.3f} & {100*mc['equispaced']['K_mean']:.1f} & {100*mc['equispaced']['Pr_mean']:.1f}\\\\\n"
     f"Random (median of 1000) & {sd['random']['sd_logK_median']:.3f} & {sd['random']['sd_logPr_median']:.3f} & -- & --\\\\\n"
     f"$c$-optimal, no restriction & {sd['c_optimal']['sd_logK']:.3f} & {sd['c_optimal']['sd_logPr']:.3f} & -- & --\\\\\n"
     f"$c$-optimal, at most two sensors per location & {sd['c_cap2_optimal']['sd_logK']:.3f} & {sd['c_cap2_optimal']['sd_logPr']:.3f} & {100*mc['c_optimal_cap2']['K_mean']:.1f} & {100*mc['c_optimal_cap2']['Pr_mean']:.1f}")
w('sensor.tex', s)
sc = L('sobol_surrogate_ci.json'); sr = L('sobol_reference_ci.json'); sm = sc['summary']
pn = ['$S$', '$\\mathrm{Pr}$', '$K$', '$\\beta$']; s = ''
for i in range(4):
    s += pn[i] + ' & ' + ' & '.join(f"{max(sm['S1_mean'][i][j], 0.0):.2f} / {sm['ST_mean'][i][j]:.2f}" for j in range(4)) + '\\\\\n'
s += '$\\sum$ & ' + ' & '.join(f"{sm['sumS1_mean'][j]:.2f} / {sm['sumST_mean'][j]:.2f}" for j in range(4))
w('sobol.tex', s)
lo_, hi_ = sr['ci']['ST']; s = ''
for i in range(4):
    s += pn[i] + ' & ' + ' & '.join(f"{sr['ST'][i][j]:.2f} [{lo_[i][j]:.2f}, {hi_[i][j]:.2f}]" for j in range(4)) + '\\\\\n'
s += '$\\sum$ & ' + ' & '.join(f"{sr['sumS1'][j]:.2f} / {sr['sumST'][j]:.2f}" for j in range(4))
w('sobol_ref.tex', s)
hf = L('heatflux_error.json'); s = ''
for r in hf['rows']:
    s += f"{r['a_lo']} to {r['a_hi']} & {r['n']} & {r['flux_median']:.2f} & {100*r['rel_mean']:.1f} & {100*r['rel_p95']:.1f} & {100*r['rel_max']:.1f}\\\\\n"
s += f"all & {hf['n']} & -- & {100*hf['rel_mean']:.1f} & {100*hf['rel_p95']:.1f} & {100*hf['rel_max']:.1f}"
w('hf_bins.tex', s)
dv = L('darcy_viscosity.json'); a0, a1, rc = dv['dm0']['at_S0'], dv['dm1']['at_S0'], dv['relative_change']
s = (f"Mean velocity (mm\\,s$^{{-1}}$) & {1e3*a0['U_mean']:.3f} & {1e3*a1['U_mean']:.3f} & {100*rc['U_mean']:.2f}\\\\\n"
     f"Peak velocity (mm\\,s$^{{-1}}$) & {1e3*a0['u_max']:.3f} & {1e3*a1['u_max']:.3f} & {100*rc['u_max']:.2f}\\\\\n"
     f"Particle Reynolds number & {a0['Re_p']:.1f} & {a1['Re_p']:.1f} & {100*rc['Re_p']:.2f}\\\\\n"
     f"Axial pumping power (W\\,m$^{{-2}}$) & {a0['power']:.4f} & {a1['power']:.4f} & {100*rc['power']:.2f}\\\\\n"
     f"Hot-plate heat flux (W\\,m$^{{-2}}$) & {a0['q_hot']:.1f} & {a1['q_hot']:.1f} & $<10^{{-6}}$\\\\\n"
     f"Design through-flow parameter $S^{{\\ast}}$ & {dv['dm0']['S_star']:.4f} & {dv['dm1']['S_star']:.4f} & $<10^{{-6}}$")
w('darcy.tex', s)

print('tables written')
