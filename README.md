# pbr-deactivation-uq

1D non-isothermal reverse water-gas shift (rWGS) packed-bed reactor simulator with time-on-stream (TOS) catalyst deactivation, `SALib` Saltelli/Sobol global sensitivity analysis, and parametric-bootstrap split-conformal 95% uncertainty quantification.

## Reaction Network and Governing Equations

Species vector: $(\mathrm{CO_2}, \mathrm{H_2}, \mathrm{CO}, \mathrm{H_2O}, \mathrm{CH_4})$ plus optional inert $\mathrm{N_2}$. Standard enthalpies match NIST-JANAF Shomate reference tables at 298.15 K and 1 bar:

- rWGS: $\mathrm{CO_2 + H_2 \rightleftharpoons CO + H_2O}$ ($\Delta_r H^\circ_{298} = +41.18\ \mathrm{kJ/mol}$, endothermic)
- Methanation: $\mathrm{CO_2 + 4\,H_2 \rightleftharpoons CH_4 + 2\,H_2O}$ ($\Delta_r H^\circ_{298} = -165.00\ \mathrm{kJ/mol}$, exothermic)

Along bed axial coordinate $z \in [0, L]$, the steady-state pseudo-homogeneous plug-flow model integrates molar flow rates $F_i$, gas temperature $T$, and absolute pressure $P$ using `scipy.integrate.solve_ivp` (`LSODA` with `Radau` fallback):

$$\frac{dF_i}{dz} = A_c \rho_b \sum_{j=1}^{2} \nu_{ij} r_j(\mathbf{p}, T, a(z))$$

$$\frac{dT}{dz} = \frac{A_c \rho_b \sum_{j=1}^{2} (-\Delta_r H_j(T)) r_j - \pi D_t U_{\mathrm{wall}} (T - T_{\mathrm{wall}})}{\sum_i F_i C_{p,i}(T)}$$

$$\frac{dP}{dz} = -\frac{1-\varepsilon}{\varepsilon^3 d_p} \frac{G}{\rho_g} \left( \frac{150(1-\varepsilon)\mu_g}{d_p} + 1.75 |G| \right)$$

Gas heat capacities, enthalpies, and Gibbs energies come from piecewise NIST Chemistry WebBook Shomate polynomials (including high-temperature branches for $\mathrm{H_2} \ge 1000\ \mathrm{K}$ and $\mathrm{CO_2} \ge 1200\ \mathrm{K}$). Mixture viscosity follows Wilke's rule with Sutherland component viscosities. Reversible rates $r_j$ vanish identically when $Q_j = K_{\mathrm{eq},j}(T)$.

Catalyst activity $a(z, t)$ evolves in quasi-steady TOS steps via Arrhenius power-law decay integrated with an analytical step and predictor-corrector temperature coupling:

$$\frac{da}{dt} = -k_d(T(z, t))\, a^d, \qquad k_d(T) = k_{d,\mathrm{ref}} \exp\!\left[-\frac{E_d}{R}\left(\frac{1}{T} - \frac{1}{T_{\mathrm{ref}}}\right)\right]$$

where $d = 1$ models sintering-like decay and $d = 2$ models coking-like decay.

## Uncertainty Quantification and Global Sensitivity

- **Global sensitivity (`SALib`):** Saltelli quasi-Monte Carlo sampling (`N = 256`, `D = 5`, `1,792` evaluations) estimates first-order ($S_1$) and total-order ($S_T$) Sobol indices for outlet $X_{\mathrm{CO_2}}$ at 580 °C and TOS = 500 h over apparent $E_a$, $k_0$ scaled at $T_{\mathrm{ref}}$ (avoiding Arrhenius Cartesian collinearity), $k_{d,\mathrm{ref}}$, $U_{\mathrm{wall}}$, and $\mathrm{H_2/CO_2}$.
- **95% prediction intervals:** Three parameters $(\log_{10} k_{\mathrm{rwgs,ref}}, E_a, \log_{10} k_{d,\mathrm{ref}})$ are fitted on a disjoint training split via nonlinear least squares (`scipy.optimize.least_squares`). Parametric bootstrap draws quantify parameter uncertainty $\sigma_{\mathrm{boot}}(x)$, combined with training residual variance $s_{\mathrm{res}}^2$. Split-conformal calibration on a separate calibration split computes normalized nonconformity scores $s_i = |y_i - \hat{\mu}(x_i)| / \hat{\sigma}(x_i)$ and finite-sample quantile $\hat{q}_{1-\alpha}$ (Lei et al., 2018) with $\alpha = 0.05$.

## Data Provenance

| Artifact / Dataset | Provenance Class | Source / Notes |
| --- | --- | --- |
| Gas $C_p(T), H^\circ(T), S^\circ(T), \Delta_r G^\circ(T)$ | `theoretical` | NIST Chemistry WebBook (NIST-JANAF Shomate equations) |
| Equilibrium cross-checks ($K_{\mathrm{eq}}$) | `literature-parameter` | Moe (1962) WGS fit; Xu & Froment (1989), *AIChE J.* 35(1):88-96 |
| Kinetic, deactivation, and tube geometry baseline | `literature-parameter` / `[PARAMETER_ASSUMPTION]` | `configs/rwgs_fixed_bed.yaml`; apparent $E_a$ in 60-85 kJ/mol literature range |
| External fixed-bed CSV schema (`data_loader.py`) | `public-external-data` | Compatible with Komatz, Andritz & Markowitsch (2026), Mendeley Data, doi:10.17632/SW7225G8XR.2 (8,000-20,000 h⁻¹, 550-950 °C, $\mathrm{H_2:CO_2}$ = 2-3) |
| Offline UQ campaign & `data/example_synthetic_schema.csv` | `synthetic-disturbance` | Seeded simulation (`seed = 42`) with known parameter offsets and $\sigma_X = 0.015$ Gaussian noise; no synthetic rows are presented as Mendeley measurements |

## Verification Summary and Live Results

All automated checks run from `main`:

- **Lint:** `ruff check src tests benchmarks` — 0 errors
- **Tests & coverage:** `pytest -v --cov=pbr_deactivation_uq` — **14 / 14 passed**, **89% total coverage** (`uq_sensitivity.py` 99%, `pbr_solver.py` 92%, `data_loader.py` 89%, `thermo_kinetics.py` 86%, `params.py` 85%, `cli.py` 85%)
- **Elemental C, H, O conservation:** max relative error `1.29e-15` (steady state, 650 °C) and `<= 4.79e-15` across all 51 TOS snapshots at 550, 650, and 700 °C (gate: `< 1e-10`)
- **Steady-state baseline (650 °C, 3 bar, GHSV = 14,000 h⁻¹, $\mathrm{H_2/CO_2} = 2.5$):**
  - Wall-heated coupled: $X_{\mathrm{CO_2}} = 44.0\%$, $S_{\mathrm{CO}} = 93.3\%$, $T_{\min} = 631.5\ ^\circ\mathrm{C}$, $T_{\mathrm{out}} = 641.6\ ^\circ\mathrm{C}$, $\Delta P = 0.052\ \mathrm{bar}$
  - Adiabatic coupled $T_{\min} = 589.1\ ^\circ\mathrm{C}$; adiabatic rWGS-only $T_{\mathrm{out}} = 558.2\ ^\circ\mathrm{C}$; single-reaction $X_{\mathrm{eq,rWGS}}(650\ ^\circ\mathrm{C}) = 60.5\%$
- **1,000 h TOS deactivation (first-order sintering, $d = 1$):**
  - 550 °C: $X_{\mathrm{CO_2}}$ `22.1% -> 20.6%`, $S_{\mathrm{CO}}$ `91.9% -> 92.0%`, $a \in [0.899, 0.907]$
  - 650 °C: $X_{\mathrm{CO_2}}$ `44.0% -> 37.8%`, $S_{\mathrm{CO}}$ `93.3% -> 93.7%`, $a \in [0.705, 0.747]$
  - 700 °C: $X_{\mathrm{CO_2}}$ `54.1% -> 44.4%`, $S_{\mathrm{CO}}$ `93.5% -> 94.4%`, $a \in [0.561, 0.629]$
- **`SALib` Sobol ranking ($X_{\mathrm{CO_2}}$ at 580 °C, TOS = 500 h, $N = 256$, 1,792 runs):**
  1. $k_0$ (at $T_{\mathrm{ref}}$): $S_1 = 0.877 \pm 0.138$, $S_T = 0.877 \pm 0.126$
  2. $\mathrm{H_2/CO_2}$: $S_1 = 0.060 \pm 0.047$, $S_T = 0.069 \pm 0.016$
  3. $k_d$ (deact.): $S_1 = 0.034 \pm 0.033$, $S_T = 0.036 \pm 0.007$
  4. $E_a$ (rWGS): $S_1 = 0.016 \pm 0.022$, $S_T = 0.017 \pm 0.003$
  5. $U_{\mathrm{wall}}$: $S_1 = 0.000 \pm 0.015$, $S_T = 0.007 \pm 0.002$
- **95% UQ coverage (held-out synthetic campaign: 40 train / 80 cal / 80 test, $\sigma_X = 1.5\ \mathrm{pp}$):**
  - Fitted vs true: $k_{\mathrm{rwgs,ref}} = 0.0393$ vs $0.0389$; $E_a = 67.5$ vs $70.2\ \mathrm{kJ/mol}$; $k_{d,\mathrm{ref}} = 4.23 \times 10^{-4}$ vs $3.92 \times 10^{-4}\ \mathrm{h}^{-1}$
  - Test RMSE = `1.65 pp`, MAE = `1.30 pp`
  - Raw parametric bootstrap 95% coverage = **`88.8%`** (mean width `5.56 pp`)
  - Split-conformal calibrated 95% coverage = **`92.5%`** (74/80, $\hat{q}_{0.95} = 2.35$, mean width `6.67 pp`)

## Figures

![Equilibrium and axial PBR profiles](results/figures/fig1_equilibrium_and_axial.png)

![Time-on-stream deactivation over 1000 h](results/figures/fig2_deactivation_tos.png)

![SALib Sobol sensitivity indices](results/figures/fig3_sobol_sensitivity.png)

![Held-out 95 percent UQ coverage and reliability](results/figures/fig4_uq_95pct_coverage.png)

## Quickstart

```bash
python -m pip install -e ".[dev]"

# Steady-state axial PBR and 1,000 h TOS deactivation
pbr-deactivation-uq simulate
pbr-deactivation-uq simulate --tos

# SALib Sobol sensitivity and bootstrap/split-conformal 95% UQ
pbr-deactivation-uq sobol --samples 256 --temp-c 580 --tos-h 500
pbr-deactivation-uq uq --n-conditions 200 --n-train 40 --n-cal 80

# Score model predictions against an external fixed-bed rWGS CSV
pbr-deactivation-uq eval-csv --csv path/to/rwgs_experimental.csv

# Tests, linting, and benchmark figures
ruff check src tests benchmarks
pytest -v --cov=pbr_deactivation_uq
python benchmarks/run_benchmarks.py
```

## Model Scope and Limitations

- **1D pseudo-homogeneous bed:** Radial temperature/concentration gradients, axial dispersion, and intraparticle mass-transfer limitations (effectiveness factor $\eta < 1$) are omitted. High-diameter tubes or strongly active pellets require a 2D heterogeneous extension.
- **Lumped kinetics and deactivation:** Rate laws represent a water-inhibited reversible power-law approximation labeled `[PARAMETER_ASSUMPTION]` in `configs/rwgs_fixed_bed.yaml`, not an elementary surface microkinetic network fit to a specific commercial catalyst batch. Carbon deposition (coking equilibrium) and water-assisted sintering mechanisms are lumped into Arrhenius $k_d(T) a^d$.
- **Ideal-gas thermodynamics:** Gas density and fugacity assume ideal-gas behavior ($P \le 10\ \mathrm{bar}$).
- **Conformal coverage variance:** Finite-sample split-conformal calibration guarantees marginal coverage $\ge 1 - \alpha$ in expectation under exchangeability; on a single held-out set of $n_{\mathrm{test}} = 80$, empirical coverage fluctuates around 95% with binomial standard deviation $\approx 2.4\ \mathrm{pp}$ (observed `92.5%`).
- **Offline synthetic benchmark:** No experimental Mendeley rows are bundled in this repository. To validate against published laboratory data, download doi:10.17632/SW7225G8XR.2 directly, convert column headers to `T_in_C, GHSV_h1, H2_CO2_ratio, P_bar, X_CO2, S_CO`, and run `pbr-deactivation-uq eval-csv`.

## License

MIT License — see [LICENSE](LICENSE).
