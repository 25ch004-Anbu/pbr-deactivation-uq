"""NIST-JANAF thermochemistry, equilibrium solvers, Ergun drop, and rWGS kinetics.

Reaction network (species index order: CO2, H2, CO, H2O, CH4):
  1. rWGS:        CO2 + H2   <-> CO  + H2O   (Delta H_298 = +41.2 kJ/mol)
  2. Methanation: CO2 + 4 H2 <-> CH4 + 2 H2O (Delta H_298 = -165.0 kJ/mol)

Thermochemical Shomate coefficients are taken from the NIST Chemistry WebBook
(NIST-JANAF Thermochemical Tables, standard state P_std = 1 bar = 1e5 Pa).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from pbr_deactivation_uq.params import R_GAS, KineticParams

SPECIES: tuple[str, ...] = ("CO2", "H2", "CO", "H2O", "CH4")
MOLAR_MASS_KG_MOL: np.ndarray = np.array(
    [0.0440095, 0.00201588, 0.0280101, 0.01801528, 0.01604246], dtype=float
)
MOLAR_MASS_N2: float = 0.0280134

# Stoichiometric coefficient vectors [CO2, H2, CO, H2O, CH4].
NU_RWGS: np.ndarray = np.array([-1.0, -1.0, 1.0, 1.0, 0.0], dtype=float)
NU_METH: np.ndarray = np.array([-1.0, -4.0, 0.0, 2.0, 1.0], dtype=float)

# NIST Chemistry WebBook Shomate coefficients (A, B, C, D, E, F, G, H).
# Units: Cp [J/(mol*K)], H [kJ/mol], S [J/(mol*K)] with t = T[K] / 1000.
_SHOMATE_LOW: dict[str, tuple[float, ...]] = {
    "CO2": (24.99735, 55.18696, -33.69137, 7.948387, -0.136638, -403.6075, 228.2431, -393.5224),
    "H2": (33.066178, -11.363417, 11.432816, -2.772874, -0.158558, -9.980797, 172.707974, 0.0),
    "CO": (25.56759, 6.096130, 4.054656, -2.671301, 0.131021, -118.0089, 227.3665, -110.5271),
    "H2O": (30.09200, 6.832514, 6.793435, -2.534480, 0.082139, -250.8810, 223.3967, -241.8264),
    "CH4": (-0.703029, 108.4773, -42.52157, 5.862788, 0.678565, -76.84376, 158.7163, -74.87310),
    "N2": (28.98641, 1.853978, -9.647459, 16.63537, 0.000117, -8.671914, 226.4168, 0.0),
}
_SHOMATE_HIGH: dict[str, tuple[float, float, tuple[float, ...]]] = {
    "CO2": (
        1200.0,
        6000.0,
        (58.16639, 2.720074, -0.492289, 0.038844, -6.447293, -425.9186, 263.6125, -393.5224),
    ),
    "H2": (
        1000.0,
        2500.0,
        (18.563083, 12.257357, -2.859786, 0.268238, 1.977990, -1.147438, 156.288133, 0.0),
    ),
}

# Sutherland viscosity parameters (mu_ref [Pa*s], T_ref [K], S [K]) from Crane TP-410 / Perry's.
_SUTHERLAND: dict[str, tuple[float, float, float]] = {
    "CO2": (1.47e-5, 293.15, 240.0),
    "H2": (8.76e-6, 293.15, 72.0),
    "CO": (1.76e-5, 293.15, 118.0),
    "H2O": (1.12e-5, 350.0, 1064.0),
    "CH4": (1.09e-5, 293.15, 198.0),
    "N2": (1.76e-5, 293.15, 111.0),
}


# Precomputed constant tuples for hot ODE inner loops (avoids dict/array overhead).
_MW_TUPLE: tuple[float, ...] = (0.0440095, 0.00201588, 0.0280101, 0.01801528, 0.01604246)
_SUTH_TUPLE: tuple[tuple[float, float, float], ...] = tuple(_SUTHERLAND[s] for s in SPECIES)
_LOW_TUPLE: tuple[tuple[float, ...], ...] = tuple(_SHOMATE_LOW[s] for s in SPECIES)
_HIGH_CO2: tuple[float, ...] = _SHOMATE_HIGH["CO2"][2]
_HIGH_H2: tuple[float, ...] = _SHOMATE_HIGH["H2"][2]
_LOW_N2: tuple[float, ...] = _SHOMATE_LOW["N2"]
_SUTH_N2: tuple[float, float, float] = _SUTHERLAND["N2"]
# Precomputed pairwise MW^(1/4) ratios and Wilke denominators for the 5 reaction species.
_WILKE_MW_RATIO: tuple[tuple[float, ...], ...] = tuple(
    tuple((_MW_TUPLE[j] / _MW_TUPLE[i]) ** 0.25 for j in range(5)) for i in range(5)
)
_WILKE_INV_DENOM: tuple[tuple[float, ...], ...] = tuple(
    tuple(1.0 / math.sqrt(8.0 * (1.0 + _MW_TUPLE[i] / _MW_TUPLE[j])) for j in range(5))
    for i in range(5)
)


def _species_h_s_cp(coeffs: tuple[float, ...], t: float, ln_t: float, tk: float) -> tuple[float, float, float]:
    a, b, c, d, e, f, g, _ = coeffs
    t2 = t * t
    t3 = t2 * t
    inv_t = 1.0 / t
    inv_t2 = inv_t * inv_t
    cp = a + b * t + c * t2 + d * t3 + e * inv_t2
    h = 1000.0 * (a * t + 0.5 * b * t2 + (c / 3.0) * t3 + 0.25 * d * t2 * t2 - e * inv_t + f)
    s = a * ln_t + b * t + 0.5 * c * t2 + (d / 3.0) * t3 - 0.5 * e * inv_t2 + g
    return h, s, cp


def thermo_state_5(temp_k: float) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Fast (H [J/mol], G [J/mol], Cp [J/(mol*K)]) 5-tuples for SPECIES at temp_k."""
    tk = temp_k if temp_k > 250.0 else 250.0
    t = tk * 0.001
    ln_t = math.log(t)
    c0 = _HIGH_CO2 if tk >= 1200.0 else _LOW_TUPLE[0]
    c1 = _HIGH_H2 if tk >= 1000.0 else _LOW_TUPLE[1]
    h0, s0, cp0 = _species_h_s_cp(c0, t, ln_t, tk)
    h1, s1, cp1 = _species_h_s_cp(c1, t, ln_t, tk)
    h2, s2, cp2 = _species_h_s_cp(_LOW_TUPLE[2], t, ln_t, tk)
    h3, s3, cp3 = _species_h_s_cp(_LOW_TUPLE[3], t, ln_t, tk)
    h4, s4, cp4 = _species_h_s_cp(_LOW_TUPLE[4], t, ln_t, tk)
    return (
        (h0, h1, h2, h3, h4),
        (h0 - tk * s0, h1 - tk * s1, h2 - tk * s2, h3 - tk * s3, h4 - tk * s4),
        (cp0, cp1, cp2, cp3, cp4),
    )


def mixture_viscosity_5(y: tuple[float, ...], temp_k: float) -> float:
    """Fast Wilke mixture viscosity [Pa*s] for the 5-species gas (no N2)."""
    s0, s1, s2, s3, s4 = _SUTH_TUPLE
    mu0 = s0[0] * (temp_k / s0[1]) ** 1.5 * (s0[1] + s0[2]) / (temp_k + s0[2])
    mu1 = s1[0] * (temp_k / s1[1]) ** 1.5 * (s1[1] + s1[2]) / (temp_k + s1[2])
    mu2 = s2[0] * (temp_k / s2[1]) ** 1.5 * (s2[1] + s2[2]) / (temp_k + s2[2])
    mu3 = s3[0] * (temp_k / s3[1]) ** 1.5 * (s3[1] + s3[2]) / (temp_k + s3[2])
    mu4 = s4[0] * (temp_k / s4[1]) ** 1.5 * (s4[1] + s4[2]) / (temp_k + s4[2])
    mus = (mu0, mu1, mu2, mu3, mu4)
    sq = (math.sqrt(mu0), math.sqrt(mu1), math.sqrt(mu2), math.sqrt(mu3), math.sqrt(mu4))
    total = 0.0
    for i in range(5):
        yi = y[i]
        if yi <= 0.0:
            continue
        mw_r = _WILKE_MW_RATIO[i]
        inv_d = _WILKE_INV_DENOM[i]
        sq_i = sq[i]
        denom = 0.0
        for j in range(5):
            t_ij = 1.0 + (sq_i / sq[j]) * mw_r[j]
            denom += y[j] * (t_ij * t_ij * inv_d[j])
        total += yi * mus[i] / denom
    return total


def _shomate_coeffs(species: str, temp_k: float) -> tuple[float, ...]:
    if species in _SHOMATE_HIGH:
        t_switch, _, high = _SHOMATE_HIGH[species]
        if temp_k >= t_switch:
            return high
    return _SHOMATE_LOW[species]


def cp_molar(species: str, temp_k: float) -> float:
    """Ideal-gas molar heat capacity Cp_i(T) [J/(mol*K)]."""
    t = max(temp_k, 250.0) / 1000.0
    a, b, c, d, e, _, _, _ = _shomate_coeffs(species, max(temp_k, 250.0))
    return a + b * t + c * t**2 + d * t**3 + e / (t**2)


def enthalpy_molar(species: str, temp_k: float) -> float:
    """Standard molar enthalpy H_i(T) relative to elements at 298.15 K [J/mol]."""
    tk = max(temp_k, 250.0)
    t = tk / 1000.0
    a, b, c, d, e, f, _, _ = _shomate_coeffs(species, tk)
    return 1000.0 * (a * t + 0.5 * b * t**2 + (c / 3.0) * t**3 + 0.25 * d * t**4 - e / t + f)


def entropy_molar(species: str, temp_k: float) -> float:
    """Standard molar entropy S_i(T) at 1 bar [J/(mol*K)]."""
    tk = max(temp_k, 250.0)
    t = tk / 1000.0
    a, b, c, d, e, _, g, _ = _shomate_coeffs(species, tk)
    return a * math.log(t) + b * t + 0.5 * c * t**2 + (d / 3.0) * t**3 - e / (2.0 * t**2) + g


def gibbs_molar(species: str, temp_k: float) -> float:
    """Standard molar Gibbs energy G_i(T) = H_i(T) - T * S_i(T) [J/mol]."""
    return enthalpy_molar(species, temp_k) - temp_k * entropy_molar(species, temp_k)


def cp_vector(temp_k: float) -> np.ndarray:
    """Heat capacity vector [J/(mol*K)] for SPECIES order."""
    return np.array([cp_molar(sp, temp_k) for sp in SPECIES], dtype=float)


def gibbs_vector(temp_k: float) -> np.ndarray:
    """Standard Gibbs energy vector [J/mol] for SPECIES order."""
    return np.array([gibbs_molar(sp, temp_k) for sp in SPECIES], dtype=float)


def reaction_enthalpy(reaction: str, temp_k: float) -> float:
    """Standard enthalpy of reaction Delta_r H(T) [J/mol] ('rwgs' or 'meth')."""
    nu = _reaction_stoich(reaction)
    h_vec = np.array([enthalpy_molar(sp, temp_k) for sp in SPECIES], dtype=float)
    return float(np.dot(nu, h_vec))


def reaction_gibbs(reaction: str, temp_k: float) -> float:
    """Standard Gibbs energy of reaction Delta_r G(T) [J/mol] ('rwgs' or 'meth')."""
    nu = _reaction_stoich(reaction)
    return float(np.dot(nu, gibbs_vector(temp_k)))


def _reaction_stoich(reaction: str) -> np.ndarray:
    if reaction == "rwgs":
        return NU_RWGS
    if reaction == "meth":
        return NU_METH
    raise ValueError(f"Unknown reaction: {reaction}")


def keq_rwgs(temp_k: float) -> float:
    """Dimensionless thermodynamic equilibrium constant for CO2 + H2 <-> CO + H2O."""
    arg = -reaction_gibbs("rwgs", temp_k) / (R_GAS * temp_k)
    return math.exp(max(min(arg, 500.0), -500.0))


def keq_meth(temp_k: float) -> float:
    """Thermodynamic equilibrium constant [bar^-2] for CO2 + 4 H2 <-> CH4 + 2 H2O."""
    arg = -reaction_gibbs("meth", temp_k) / (R_GAS * temp_k)
    return math.exp(max(min(arg, 500.0), -500.0))


def keq_rwgs_moe(temp_k: float) -> float:
    """Empirical rWGS K_eq correlation inverted from Moe (1962) WGS fit."""
    return math.exp(-(4577.8 / temp_k - 4.33))


def keq_meth_xu_froment(temp_k: float) -> float:
    """CO2 methanation K_eq [bar^-2] inverted from Xu & Froment (1989) K1*K2."""
    # K1 [kPa^2] = 10266.76 * exp(-26830/T + 30.11); convert to bar^2 via 1e-4.
    # K2 [-] = exp(4400/T - 4.063). K3 = K1 * K2 is CH4 + 2 H2O <-> CO2 + 4 H2.
    # Xu & Froment (1989) AIChE J. 35(1):88-96 reports K1 in bar^2 directly as exp(-26830/T + 30.114).
    k1_bar2 = math.exp(-26830.0 / temp_k + 30.114)
    k2 = math.exp(4400.0 / temp_k - 4.063)
    return 1.0 / (k1_bar2 * k2)


def rwgs_equilibrium_conversion(temp_k: float, h2_co2_ratio: float) -> float:
    """Exact single-reaction CO2 equilibrium conversion for CO2 + H2 <-> CO + H2O."""
    k_eq = keq_rwgs(temp_k)
    r = h2_co2_ratio
    # (X^2) / ((1 - X) * (r - X)) = K  =>  (1 - K) X^2 + K (1 + r) X - K r = 0
    a_coef = 1.0 - k_eq
    b_coef = k_eq * (1.0 + r)
    c_coef = -k_eq * r
    x_max = min(1.0, r)
    if abs(a_coef) < 1e-12:
        return float(np.clip(r / (1.0 + r), 0.0, x_max))
    disc = max(b_coef**2 - 4.0 * a_coef * c_coef, 0.0)
    root1 = (-b_coef + math.sqrt(disc)) / (2.0 * a_coef)
    root2 = (-b_coef - math.sqrt(disc)) / (2.0 * a_coef)
    candidates = [x for x in (root1, root2) if -1e-12 <= x <= x_max + 1e-12]
    if not candidates:
        raise RuntimeError(f"No physical rWGS equilibrium root for T={temp_k} K, H2/CO2={r}.")
    return float(np.clip(candidates[0], 0.0, x_max))


def coupled_equilibrium(
    temp_k: float,
    pressure_bar: float,
    h2_co2_ratio: float,
    n2_fraction: float = 0.0,
) -> dict[str, float]:
    """Coupled rWGS + CO2 methanation Gibbs-energy equilibrium per 1 mol CO2 fed."""
    r = h2_co2_ratio
    n_n2 = (1.0 + r) * n2_fraction / (1.0 - n2_fraction) if n2_fraction > 0.0 else 0.0
    g_rt = gibbs_vector(temp_k) / (R_GAS * temp_k)
    ln_p = math.log(max(pressure_bar, 1e-6))

    def _moles(xi: np.ndarray) -> np.ndarray:
        x1, x2 = xi[0], xi[1]
        return np.array([1.0 - x1 - x2, r - x1 - 4.0 * x2, x1, x1 + 2.0 * x2, x2], dtype=float)

    def _obj_and_grad(xi: np.ndarray) -> tuple[float, np.ndarray]:
        n = _moles(xi)
        n_safe = np.maximum(n, 1e-18)
        n_tot = float(np.sum(n_safe)) + n_n2
        mu = g_rt + np.log(n_safe / n_tot) + ln_p
        val = float(np.dot(n, mu))
        grad = np.array([float(np.dot(NU_RWGS, mu)), float(np.dot(NU_METH, mu))], dtype=float)
        return val, grad

    eps = 1e-11
    constraints = [
        {"type": "ineq", "fun": lambda x: 1.0 - x[0] - x[1] - eps},
        {"type": "ineq", "fun": lambda x: r - x[0] - 4.0 * x[1] - eps},
        {"type": "ineq", "fun": lambda x: x[0] - eps},
        {"type": "ineq", "fun": lambda x: x[1] - eps},
    ]

    # Deterministic interior multi-start inside feasible triangle.
    x2_cap = min(0.95, 0.24 * r)
    starts = [
        np.array([0.5 * min(0.95, r), 0.05 * x2_cap]),
        np.array([0.2 * min(0.95, r), 0.45 * x2_cap]),
        np.array([0.05 * min(0.95, r), 0.85 * x2_cap]),
        np.array([0.85 * rwgs_equilibrium_conversion(temp_k, r), 1e-3]),
    ]
    best = None
    for s0 in starts:
        rem_c = 1.0 - s0[0] - s0[1]
        rem_h = r - s0[0] - 4.0 * s0[1]
        if rem_c <= 1e-6 or rem_h <= 1e-6:
            s0 = np.array([0.3 * min(0.9, r), 0.1 * x2_cap])
        res = minimize(
            _obj_and_grad,
            s0,
            method="SLSQP",
            jac=True,
            bounds=[(eps, min(1.0, r) - eps), (eps, min(1.0, r / 4.0) - eps)],
            constraints=constraints,
            options={"ftol": 1e-14, "maxiter": 300},
        )
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError(f"Coupled Gibbs minimization failed at T={temp_k} K, P={pressure_bar} bar.")

    n_eq = _moles(best.x)
    x_co2 = float(1.0 - n_eq[0])
    s_co = float(n_eq[2] / max(x_co2, 1e-15))
    return {
        "xi_rwgs": float(best.x[0]),
        "xi_meth": float(best.x[1]),
        "X_CO2": x_co2,
        "S_CO": s_co,
        "S_CH4": float(1.0 - s_co),
        "n_CO2": float(n_eq[0]),
        "n_H2": float(n_eq[1]),
        "n_CO": float(n_eq[2]),
        "n_H2O": float(n_eq[3]),
        "n_CH4": float(n_eq[4]),
    }


def _component_viscosity(species: str, temp_k: float) -> float:
    mu_ref, t_ref, s_const = _SUTHERLAND[species]
    return mu_ref * (temp_k / t_ref) ** 1.5 * (t_ref + s_const) / (temp_k + s_const)


def mixture_viscosity(mole_fractions: np.ndarray, temp_k: float, n2_frac: float = 0.0) -> float:
    """Wilke mixture gas viscosity [Pa*s] for SPECIES (+ optional N2)."""
    if n2_frac > 0.0:
        names = (*SPECIES, "N2")
        y = np.append(mole_fractions, n2_frac)
        mw = np.append(MOLAR_MASS_KG_MOL, MOLAR_MASS_N2)
    else:
        names = SPECIES
        y = mole_fractions
        mw = MOLAR_MASS_KG_MOL
    y = np.maximum(y, 0.0)
    y_sum = float(np.sum(y))
    if y_sum <= 0.0:
        return 3.5e-5
    y = y / y_sum
    mu = np.array([_component_viscosity(name, temp_k) for name in names], dtype=float)
    # Wilke mixing rule phi_ij.
    mu_ratio = np.sqrt(mu[:, None] / mu[None, :])
    mw_ratio = (mw[None, :] / mw[:, None]) ** 0.25
    denom = np.sqrt(8.0 * (1.0 + mw[:, None] / mw[None, :]))
    phi = (1.0 + mu_ratio * mw_ratio) ** 2 / denom
    return float(np.sum(y * mu / (phi @ y)))


def ergun_dp_dz(
    mass_flux_kg_m2s: float,
    rho_gas_kg_m3: float,
    mu_gas_pa_s: float,
    particle_diameter_m: float,
    void_fraction: float,
) -> float:
    """Ergun packed-bed pressure gradient dP/dz [Pa/m] (strictly <= 0 for forward flow)."""
    eps = void_fraction
    dp = particle_diameter_m
    geom = (1.0 - eps) / (eps**3 * dp)
    viscous = 150.0 * (1.0 - eps) * mu_gas_pa_s / dp
    inertial = 1.75 * abs(mass_flux_kg_m2s)
    return -(geom * (mass_flux_kg_m2s / max(rho_gas_kg_m3, 1e-9)) * (viscous + inertial))


def reaction_rates(
    partial_pressures_bar: np.ndarray | tuple[float, ...],
    temp_k: float,
    activity: float,
    kinetics: KineticParams,
    include_methanation: bool = True,
    gibbs_5: tuple[float, ...] | None = None,
) -> tuple[float, float]:
    """Reversible catalytic rates (r_rwgs, r_meth) [mol/(kg_cat*s)].

    Uses a water-inhibited power-law rate expression with exact thermodynamic
    reversibility so each rate vanishes at its equilibrium quotient Q_j = K_eq,j(T).
    """
    p_co2, p_h2, p_co, p_h2o, p_ch4 = (
        float(x) if x > 0.0 else 0.0 for x in partial_pressures_bar
    )
    a = activity if activity > 0.0 else 0.0
    if a == 0.0:
        return 0.0, 0.0

    t_inv_diff = (1.0 / temp_k) - (1.0 / kinetics.ref_temperature_k)
    inh = 1.0 + kinetics.k_h2o_inh_bar1 * p_h2o

    if gibbs_5 is None:
        dg_rwgs = reaction_gibbs("rwgs", temp_k)
        dg_meth = reaction_gibbs("meth", temp_k)
    else:
        g0, g1, g2, g3, g4 = gibbs_5
        dg_rwgs = g2 + g3 - g0 - g1
        dg_meth = g4 + 2.0 * g3 - g0 - 4.0 * g1

    inv_rt = 1.0 / (R_GAS * temp_k)
    # rWGS: CO2 + H2 <-> CO + H2O (alpha_co2=1.0 default avoids singularity as p_CO2 -> 0)
    k_rwgs = kinetics.k_rwgs_ref * math.exp(-kinetics.ea_rwgs_j_mol / R_GAS * t_inv_diff)
    k_eq_1 = math.exp(max(min(-dg_rwgs * inv_rt, 500.0), -500.0))
    fwd_1 = (p_co2**kinetics.alpha_co2_rwgs) * (p_h2**kinetics.beta_h2_rwgs)
    rev_1 = (
        (p_co2 ** (kinetics.alpha_co2_rwgs - 1.0))
        * (p_h2 ** (kinetics.beta_h2_rwgs - 1.0))
        * (p_co * p_h2o / k_eq_1)
        if p_co2 > 1e-14 and p_h2 > 1e-14
        else (p_co * p_h2o / k_eq_1)
    )
    if kinetics.alpha_co2_rwgs == 1.0 and kinetics.beta_h2_rwgs == 1.0:
        r_rwgs = a * k_rwgs / inh * (p_co2 * p_h2 - p_co * p_h2o / k_eq_1)
    else:
        r_rwgs = a * k_rwgs / inh * (fwd_1 - rev_1)

    if not include_methanation or kinetics.k_meth_ref <= 0.0:
        return float(r_rwgs), 0.0

    # Methanation: CO2 + 4 H2 <-> CH4 + 2 H2O
    k_meth = kinetics.k_meth_ref * math.exp(-kinetics.ea_meth_j_mol / R_GAS * t_inv_diff)
    k_eq_2 = math.exp(max(min(-dg_meth * inv_rt, 500.0), -500.0))
    if p_co2 > 1e-12 and p_h2 > 1e-12:
        q_2 = (p_ch4 * p_h2o * p_h2o) / (p_co2 * (p_h2**4))
        drive_2 = 1.0 - q_2 / max(k_eq_2, 1e-300)
        if drive_2 < -5.0:
            drive_2 = -5.0
        r_meth = a * k_meth / inh * (p_co2**kinetics.alpha_co2_meth) * (p_h2**kinetics.beta_h2_meth) * drive_2
    else:
        r_meth = 0.0

    return float(r_rwgs), float(r_meth)
