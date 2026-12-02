#!/usr/bin/env bash
# Reproduces every number, table and figure of the study.
# Total run time is roughly 6-7 hours on one CPU core (the PINN trainings dominate).
set -e
cd "$(dirname "$0")/src"
python -m pytest -q ../tests            # solver and exact-solution tests
python exp1_fem_convergence.py          # FEM convergence against the reference solution
python exp3_parametric_study.py         # one-at-a-time physical parameter study
python exp6_validation.py               # closed-form and manufactured-solution verification
python exp2_forward_pinn.py             # PINN variants, 10 seeds, RAR control
python exp4_inverse.py                  # inverse PINN, 10 seeds
python exp5_parametric_pinn.py          # two-parameter surrogate (S, Pr)
python exp7_application.py              # water / packed-bed application and worked example
python exp7b_nu_formula.py             # closed-form Nusselt number against the numerical sweep
python exp11_stiffness.py              # regime map of PINN variants over Darcy parameter and Peclet number
SEEDS=0,1,2,3 python exp11b_regime_seeds.py   # multi-seed regime map (about 30 min per seed)
python exp11b_regime_seeds.py aggregate
python exp16_air_application.py         # air in a packed bed and worked examples
python exp8_identifiability.py          # Fisher information, profile likelihood, Monte Carlo
python exp12_sensor_design.py           # Fisher-information placement of measurement points
python exp9_parametric4.py              # four-parameter surrogate (S, Pr, K, beta)
python exp10_surrogate_uq.py            # uncertainty propagation, heat-flux/wall-shear trade-off, break-even cost
MODE=sur python exp13_sobol_ci.py       # Sobol indices of the surrogate, five independent seeds, bootstrap intervals
MODE=ref python exp13_sobol_ci.py       # Sobol indices of the reference solver (N = 1024), bootstrap intervals
python exp14_heatflux_error.py          # surrogate heat-flux error against the reference solver, binned by Pr*S
python exp15_darcy_viscosity.py         # Darcy term with reference viscosity against local viscosity
python exp11c_fem_regime.py             # FEM (128 and 512 elements) on the regime-map cases
python exp17_physical_checks.py         # Ergun vs Liu et al. (2024), bed conductivity, sensitivity, variable properties, particle size
python make_figures.py                 # journal figures Fig1-Fig7 (vector PDF/EPS) in figures/journal
python make_tables.py                   # writes ../paper_tables/*.tex (LaTeX table bodies)
python make_physical.py                 # application, regime and physical-check tables; Fig8
python compare_results.py               # compares results/*.json with the archived copies in ../results_reference
