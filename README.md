# Through-flow heat removal in thermo-viscous packed-bed channels

Code, tests and results accompanying the manuscript *"Through-flow heat removal in thermo-viscous packed-bed channels: bed conductivity, pumping requirements and numerical reliability"* (prepared for submission to the International Journal of Thermal Sciences).

## Authors

Sri Venkata Durga Sudarsan Madhyannapu (corresponding author, msvdsudarsan@nriit.edu.in), Kankipati Subbarao, G. Arunagiri, N. V. R. Krishna Devaganugula, Munjam Pushpalatha and Kaleri Gouthami.

Repository: https://github.com/msvdsudarsan/thermoviscous-packed-bed-through-flow

Archive (Zenodo DOI): https://doi.org/10.5281/zenodo.24758215

## Figure numbers in the manuscript

The scripts keep their own figure file names. They correspond to the manuscript as follows.

| Manuscript | File written by the scripts |
|---|---|
| Fig. 1 | Fig1 |
| Fig. 2 | Fig8 |
| Fig. 3 | Fig2 |
| Fig. 4 | Fig5 |
| Fig. 5 | Fig7 |
| Supplementary Fig. S1 | Fig3 |
| Supplementary Fig. S2 | Fig4 |
| Supplementary Fig. S3 | Fig6 |

The same one-dimensional boundary value problem is solved by three routes:

| Route | File | Role |
|---|---|---|
| Collocation BVP solver (`scipy.integrate.solve_bvp`, tol 1e-10) | `src/model.py` | reference solution |
| P2 Galerkin finite elements with Newton iteration | `src/fem.py` | mesh-based baseline |
| PINN (hard/soft boundary conditions, RAR, residual scaling, exponential base), inverse PINN, parametric PINN | `src/pinn.py` | neural solvers |

## Model

On 0 <= y <= 1,

    (mu(theta) u')' - S u' - K u - F |u| u + G + beta theta = 0
    (k(u') theta')' - Pr S theta' + Pr Ec mu(theta) (u')^2 = 0
    mu = exp(-alpha theta),  k = 1 + lambda (u')^2
    u(0) = u(1) = 0,  theta(0) = 0,  theta(1) = 1

S = (mass flux) h / mu0 is the through-flow parameter: S > 0 means injection at the plate y = 0 and suction at the plate y = 1, and S < 0 the reverse. Default parameters are in `Params` (`src/model.py`). In the packed-bed applications Pr = mu0 cp / k_m is a bed Prandtl number built with the stagnant conductivity k_m of the saturated bed. The Ergun closure of the bed is compared with the glass-sphere measurements of Liu et al. (2024, Int. J. Heat Mass Transf. 235, 126229); the thermal model is verified numerically but has not been compared with a heat-transfer experiment. Any change of the equations must be made consistently in `rhs` (`model.py`), the weak form (`fem.py`) and `residuals` (`pinn.py`).

## Quick start

    pip install -r requirements.txt
    python -m pytest -q tests     # fourteen tests, about one minute (CoolProp is required)
    ./run_all.sh                  # regenerates all results, figures and table bodies

After a full run, `compare_results.py` checks the new JSON files against the archived copies in `results_reference/` (relative tolerance 1e-6 for deterministic results, a factor of 5 for results that depend on network training; timings are ignored).

Each experiment writes JSON to `results/` and PDF figures to `figures/`; `make_tables.py` writes
LaTeX table bodies to `paper_tables/`. Random seeds are fixed. Run times depend on the machine;
those reported in the paper are for a single CPU core.

## Experiments

| Script | Content |
|---|---|
| `exp1_fem_convergence.py` | FEM error against the reference solution |
| `exp3_parametric_study.py` | one-at-a-time study of S, K, F, Pr, Ec, alpha, lambda, beta |
| `exp6_validation.py` | closed-form and manufactured-solution verification of the three solvers |
| `exp2_forward_pinn.py` | PINN variants over ten seeds, including a uniform-point control for RAR |
| `exp4_inverse.py` | recovery of K and Pr from noisy data, ten seeds |
| `exp5_parametric_pinn.py` | two-parameter surrogate (S, Pr) |
| `exp7_application.py` | water in a bed of 2 mm glass spheres (h/d_p = 10): property mapping, design question, solver comparison |
| `exp7b_nu_formula.py` | closed-form hot-plate Nusselt number against the numerical sweep of the application |
| `exp11_stiffness.py` | regime map of three PINN variants over the Darcy parameter K and Peclet number a = Pr S (single seed, first pass) |
| `exp11b_regime_seeds.py` | the same regime map repeated over several seeds (`SEEDS=0,1 python exp11b_regime_seeds.py`, then `python exp11b_regime_seeds.py aggregate`) |
| `exp16_air_application.py` | air in a bed of 5 mm glass spheres (30-50 C): property mapping, design question, solver comparison, hand-check worked examples |
| `exp8_identifiability.py` | Fisher information, profile likelihood and Monte Carlo for K and Pr |
| `exp12_sensor_design.py` | Fisher-information placement of 20 measurement points for K and Pr |
| `exp9_parametric4.py` | four-parameter surrogate (S, Pr, K, beta) |
| `make_figures.py` | journal figures Fig1-Fig7 (8.5 or 17 cm wide, colour) written to `figures/journal` |
| `exp10_surrogate_uq.py` | uncertainty propagation, heat-flux/wall-shear trade-off, break-even cost |
| `exp13_sobol_ci.py` | Sobol indices with independent seeds and bootstrap intervals (`MODE=sur` surrogate, `MODE=ref` reference solver) |
| `exp14_heatflux_error.py` | surrogate heat-flux error against the reference solver, binned by Pr S |
| `exp15_darcy_viscosity.py` | Darcy term with the reference viscosity against the local viscosity (option `dm`) |
| `exp11c_fem_regime.py` | FEM errors (128 and 512 elements) on the regime-map cases, K up to 1e5 |
| `exp17_physical_checks.py` | Ergun closure against Liu et al. (2024); bed-conductivity bounds and sizing rule; model-form sensitivity; variable-property check of the Boussinesq model; through-flow pressure loss against particle size |
| `make_physical.py` | tables of the applications, the regime map and the physical checks; Fig8 |

`src/exact.py` holds the closed-form and manufactured solutions, `src/application.py` the mapping
from dimensional water and packed-bed data to the dimensionless parameters.

## Environment

Required: Python >= 3.11, numpy, scipy, matplotlib, torch (CPU), CoolProp and pytest (`requirements.txt`). The tests that build the packed-bed applications need CoolProp; all fourteen tests pass with the versions below.


Results were produced with Python 3.13, numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2, torch 2.15.0 (CPU only), CoolProp 8.1.0 and pytest 9.1.1 on a Linux machine with two CPU cores; `requirements-tested.txt` lists these versions and `requirements.txt` the minimum ones. PINN trainings use `torch.manual_seed`, but results can differ in the last digits between machines and library versions, so `compare_results.py` allows a factor of 5 for results that depend on network training. Training times quoted in the paper are for one CPU core; two trainings running at once on two cores take longer each.

## Data used in the application

Water and air properties are computed with CoolProp (IAPWS formulations for water; Lemmon and co-workers for air). The bed permeability and Forchheimer coefficient follow the Ergun correlation, compared in `exp17_physical_checks.py` with the Darcy-Forchheimer law fitted by Liu et al. (2024) to measurements for air through 16 mm glass spheres. The stagnant bed conductivity is the geometric mean of the series and parallel bounds, which are carried as an uncertainty range. The channel gap, particle diameter, porosity, solid conductivity and pressure gradient in `src/application.py` are assumed design inputs, not measurements.

`results_reference/` holds the reviewed results of the present model, against which `compare_results.py` checks a fresh run. `results_reference_legacy/` keeps, unchanged, the results of an earlier configuration of the applications (gap of 4-5 particle diameters, fluid conductivity in the energy equation); it is retained only as a record and is not used by any script.

The through-flow pressure difference uses the signed Darcy-Forchheimer law (`application.through_flow_dp`), so that the hydraulic power is non-negative for either flow direction. `exp17_physical_checks.py` also solves a steady two-temperature (fluid/solid) model to test local thermal equilibrium.

## Layout

    src/            model, FEM, PINN, experiment scripts
    tests/          pytest checks (boundary conditions, FEM against reference, exact solutions)
    results/        JSON outputs (and the trained four-parameter surrogate) from the runs in the paper
    results_reference/  archived copy of the JSON outputs used by compare_results.py
    figures/        figures; journal versions (PDF and EPS) are in figures/journal

## Licence

MIT. Please cite the manuscript if you use the code.
