"""1D pseudo-homogeneous non-isothermal PBR solver and TOS deactivation march."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator

from pbr_deactivation_uq.params import R_GAS, SimulationConfig
from pbr_deactivation_uq.thermo_kinetics import (
    MOLAR_MASS_KG_MOL,
    MOLAR_MASS_N2,
    cp_molar,
    ergun_dp_dz,
    mixture_viscosity,
    mixture_viscosity_5,
    reaction_rates,
    thermo_state_5,
)


@dataclass(frozen=True)
class AxialProfile:
    """Steady-state axial profiles along catalyst bed length z in [0, L]."""

    z_m: np.ndarray
    molar_flows_mol_s: np.ndarray  # shape (N, 5) for [CO2, H2, CO, H2O, CH4]
    f_n2_mol_s: float
    temperature_k: np.ndarray
    pressure_pa: np.ndarray
    activity: np.ndarray
    x_co2_profile: np.ndarray
    s_co_profile: np.ndarray

    @property
    def x_co2_out(self) -> float:
        return float(self.x_co2_profile[-1])

    @property
    def s_co_out(self) -> float:
        return float(self.s_co_profile[-1])

    @property
    def s_ch4_out(self) -> float:
        return float(1.0 - self.s_co_out)

    @property
    def t_out_c(self) -> float:
        return float(self.temperature_k[-1] - 273.15)

    @property
    def t_min_c(self) -> float:
        return float(np.min(self.temperature_k) - 273.15)

    @property
    def dp_bar(self) -> float:
        return float((self.pressure_pa[0] - self.pressure_pa[-1]) / 1.0e5)


@dataclass(frozen=True)
class DeactivationResult:
    """Time-on-stream deactivation trajectory coupling a(z, t) and T(z, t)."""

    tos_h: np.ndarray
    z_m: np.ndarray
    activity_map: np.ndarray  # shape (n_tos, n_z)
    temperature_k_map: np.ndarray  # shape (n_tos, n_z)
    x_co2_tos: np.ndarray
    s_co_tos: np.ndarray
    profiles: list[AxialProfile]


def atom_balances(molar_flows_mol_s: np.ndarray) -> dict[str, np.ndarray]:
    """Compute elemental C, H, O molar flow totals [mol/s] from shape (..., 5) array."""
    f = np.asarray(molar_flows_mol_s, dtype=float)
    f_co2, f_h2, f_co, f_h2o, f_ch4 = f[..., 0], f[..., 1], f[..., 2], f[..., 3], f[..., 4]
    return {
        "C": f_co2 + f_co + f_ch4,
        "H": 2.0 * f_h2 + 2.0 * f_h2o + 4.0 * f_ch4,
        "O": 2.0 * f_co2 + f_co + f_h2o,
    }


def max_relative_atom_error(molar_flows_mol_s: np.ndarray) -> dict[str, float]:
    """Return max |n_elem(z) - n_elem(0)| / n_elem(0) for C, H, and O."""
    bal = atom_balances(molar_flows_mol_s)
    return {
        el: float(np.max(np.abs(vals - vals[0])) / max(float(vals[0]), 1e-30))
        for el, vals in bal.items()
    }


def _kd_h1(temp_k: np.ndarray | float, cfg: SimulationConfig) -> np.ndarray | float:
    deact = cfg.deactivation
    t_inv_diff = (1.0 / temp_k) - (1.0 / deact.ref_temperature_k)
    return deact.kd_ref_h1 * np.exp(-deact.ea_deact_j_mol / R_GAS * t_inv_diff)


def _advance_activity(a_now: np.ndarray, kd_val: np.ndarray, dt_h: float, order: float) -> np.ndarray:
    """Exact monotone step for da/dt = -k_d * a^order over constant-T interval dt_h."""
    if dt_h <= 0.0:
        return a_now.copy()
    if abs(order - 1.0) < 1e-9:
        return a_now * np.exp(-kd_val * dt_h)
    # General order: a^(1-d) - a0^(1-d) = (d - 1) * kd * dt
    p = 1.0 - order
    if order < 1.0:
        inner = np.maximum(np.power(np.maximum(a_now, 0.0), p) - p * kd_val * dt_h, 0.0)
        return np.power(inner, 1.0 / p)
    return np.power(np.power(np.maximum(a_now, 1e-18), p) + (order - 1.0) * kd_val * dt_h, 1.0 / p)


def solve_steady_state(
    cfg: SimulationConfig,
    activity_profile: np.ndarray | None = None,
    z_eval: np.ndarray | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-13,
) -> AxialProfile:
    """Integrate steady-state 1D PBR ODEs (F_i, T, P) from z=0 to z=L."""
    rx = cfg.reactor
    cat = cfg.catalyst
    kin = cfg.kinetics
    feed = cfg.feed

    z_grid = np.linspace(0.0, rx.length_m, rx.n_axial_nodes) if z_eval is None else np.asarray(z_eval, dtype=float)
    if activity_profile is None:
        a_grid = np.ones_like(z_grid)
        a_uniform = True
        a_const = 1.0
        pchip_c = None
        z_start = 0.0
        dz_inv = 0.0
        n_seg = 0
    else:
        a_grid = np.asarray(activity_profile, dtype=float)
        if a_grid.shape != z_grid.shape:
            raise ValueError("activity_profile must match z_eval/z_grid shape.")
        if float(np.ptp(a_grid)) < 1e-12:
            a_uniform = True
            a_const = float(a_grid[0])
            pchip_c = None
            z_start = 0.0
            dz_inv = 0.0
            n_seg = 0
        else:
            a_uniform = False
            a_const = 1.0
            pchip = PchipInterpolator(z_grid, a_grid)
            pchip_c = pchip.c.T.tolist()
            z_start = float(z_grid[0])
            n_seg = len(pchip_c) - 1
            diffs = np.diff(z_grid)
            uniform_grid = bool(np.allclose(diffs, diffs[0], rtol=1e-9, atol=1e-12))
            dz_inv = 1.0 / float(diffs[0]) if uniform_grid else 0.0

    area_c = rx.cross_section_m2
    bed_vol = rx.bed_volume_m3
    f_total_0, f_co2_0 = feed.molar_feed_rates(bed_vol)
    f_h2_0 = f_co2_0 * feed.h2_co2_ratio
    f_n2 = f_total_0 * feed.n2_fraction
    y0 = np.array(
        [f_co2_0, f_h2_0, 0.0, 0.0, 0.0, feed.temperature_in_k, feed.pressure_pa],
        dtype=float,
    )
    mass_flow_kg_s = float(np.dot(y0[:5], MOLAR_MASS_KG_MOL) + f_n2 * MOLAR_MASS_N2)
    mass_flux = mass_flow_kg_s / area_c
    t_wall_k = feed.wall_temperature_k
    u_wall = rx.wall_heat_coeff_w_m2k
    mode = rx.heat_transfer_mode
    perim_u = math.pi * rx.inner_diameter_m * u_wall
    cat_per_m = area_c * cat.bulk_density_kg_m3
    mw0, mw1, mw2, mw3, mw4 = (float(x) for x in MOLAR_MASS_KG_MOL)
    inc_meth = cat.include_methanation
    dp_cat = cat.particle_diameter_m
    eps_b = rx.void_fraction
    has_n2 = f_n2 > 0.0

    def _eval_activity(z: float) -> float:
        if a_uniform or pchip_c is None:
            return a_const
        if dz_inv > 0.0:
            pos = (z - z_start) * dz_inv
            idx = int(pos)
            if idx < 0:
                idx = 0
            elif idx > n_seg:
                idx = n_seg
            dx = z - float(z_grid[idx])
        else:
            idx = int(np.searchsorted(z_grid, z, side="right")) - 1
            if idx < 0:
                idx = 0
            elif idx > n_seg:
                idx = n_seg
            dx = z - float(z_grid[idx])
        c0, c1, c2, c3 = pchip_c[idx]
        return ((c0 * dx + c1) * dx + c2) * dx + c3

    def _rhs(z: float, y: np.ndarray) -> np.ndarray:
        f0 = float(y[0]) if y[0] > 0.0 else 0.0
        f1 = float(y[1]) if y[1] > 0.0 else 0.0
        f2 = float(y[2]) if y[2] > 0.0 else 0.0
        f3 = float(y[3]) if y[3] > 0.0 else 0.0
        f4 = float(y[4]) if y[4] > 0.0 else 0.0
        temp_k = float(y[5]) if y[5] > 250.0 else 250.0
        pres_pa = float(y[6]) if y[6] > 1.0e3 else 1.0e3

        f_tot = f0 + f1 + f2 + f3 + f4 + f_n2
        inv_ftot = 1.0 / f_tot if f_tot > 1e-30 else 0.0
        y0m = f0 * inv_ftot
        y1m = f1 * inv_ftot
        y2m = f2 * inv_ftot
        y3m = f3 * inv_ftot
        y4m = f4 * inv_ftot
        pres_bar = pres_pa * 1.0e-5
        p_tuple = (y0m * pres_bar, y1m * pres_bar, y2m * pres_bar, y3m * pres_bar, y4m * pres_bar)

        h5, g5, cp5 = thermo_state_5(temp_k)
        act = _eval_activity(z)
        r_rwgs, r_meth = reaction_rates(
            p_tuple, temp_k, act, kin, include_methanation=inc_meth, gibbs_5=g5
        )
        df0 = cat_per_m * (-r_rwgs - r_meth)
        df1 = cat_per_m * (-r_rwgs - 4.0 * r_meth)
        df2 = cat_per_m * r_rwgs
        df3 = cat_per_m * (r_rwgs + 2.0 * r_meth)
        df4 = cat_per_m * r_meth

        if mode == "isothermal":
            dt_dz = 0.0
        else:
            dh_1 = h5[2] + h5[3] - h5[0] - h5[1]
            dh_2 = h5[4] + 2.0 * h5[3] - h5[0] - 4.0 * h5[1]
            q_rxn = cat_per_m * (-dh_1 * r_rwgs - dh_2 * r_meth)
            q_wall = 0.0 if mode == "adiabatic" else perim_u * (temp_k - t_wall_k)
            cp_flow = (
                f0 * cp5[0] + f1 * cp5[1] + f2 * cp5[2] + f3 * cp5[3] + f4 * cp5[4]
                + (f_n2 * cp_molar("N2", temp_k) if has_n2 else 0.0)
            )
            dt_dz = (q_rxn - q_wall) / (cp_flow if cp_flow > 1e-18 else 1e-18)

        mw_mix = y0m * mw0 + y1m * mw1 + y2m * mw2 + y3m * mw3 + y4m * mw4
        if has_n2:
            y_n2 = f_n2 * inv_ftot
            mw_mix += y_n2 * MOLAR_MASS_N2
            mu_gas = mixture_viscosity(
                np.array((y0m, y1m, y2m, y3m, y4m), dtype=float), temp_k, n2_frac=y_n2
            )
        else:
            mu_gas = mixture_viscosity_5((y0m, y1m, y2m, y3m, y4m), temp_k)
        rho_gas = pres_pa * mw_mix / (R_GAS * temp_k)
        dp_dz = ergun_dp_dz(mass_flux, rho_gas, mu_gas, dp_cat, eps_b)

        return np.array([df0, df1, df2, df3, df4, dt_dz, dp_dz], dtype=float)

    sol = solve_ivp(
        _rhs,
        (0.0, rx.length_m),
        y0,
        method="LSODA",
        t_eval=z_grid,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        sol = solve_ivp(
            _rhs,
            (0.0, rx.length_m),
            y0,
            method="Radau",
            t_eval=z_grid,
            rtol=rtol,
            atol=atol,
        )
    if not sol.success:
        raise RuntimeError(f"PBR axial integration failed: {sol.message}")

    flows_mat = sol.y[:5, :].T
    temp_arr = sol.y[5, :]
    pres_arr = sol.y[6, :]
    x_co2 = (f_co2_0 - flows_mat[:, 0]) / f_co2_0
    reacted = np.maximum(f_co2_0 - flows_mat[:, 0], 0.0)
    s_co = np.where(reacted > 1e-18, flows_mat[:, 2] / np.maximum(reacted, 1e-18), 1.0)

    return AxialProfile(
        z_m=z_grid,
        molar_flows_mol_s=flows_mat,
        f_n2_mol_s=f_n2,
        temperature_k=temp_arr,
        pressure_pa=pres_arr,
        activity=a_grid.copy(),
        x_co2_profile=x_co2,
        s_co_profile=s_co,
    )


def solve_deactivation_tos(
    cfg: SimulationConfig,
    rtol: float = 1e-10,
    atol: float = 1e-13,
    predictor_corrector: bool = True,
) -> DeactivationResult:
    """Quasi-steady TOS deactivation march with axial T(z, t)-coupled activity decay."""
    deact = cfg.deactivation
    z_grid = np.linspace(0.0, cfg.reactor.length_m, cfg.reactor.n_axial_nodes)
    tos_h = np.linspace(0.0, deact.total_tos_h, deact.n_tos_steps)

    a_now = np.ones_like(z_grid)
    activity_map = np.empty((deact.n_tos_steps, z_grid.size), dtype=float)
    temp_map = np.empty((deact.n_tos_steps, z_grid.size), dtype=float)
    x_co2_tos = np.empty(deact.n_tos_steps, dtype=float)
    s_co_tos = np.empty(deact.n_tos_steps, dtype=float)
    profiles: list[AxialProfile] = []

    for idx in range(deact.n_tos_steps):
        prof = solve_steady_state(cfg, activity_profile=a_now, z_eval=z_grid, rtol=rtol, atol=atol)
        activity_map[idx, :] = a_now
        temp_map[idx, :] = prof.temperature_k
        x_co2_tos[idx] = prof.x_co2_out
        s_co_tos[idx] = prof.s_co_out
        profiles.append(prof)

        if idx < deact.n_tos_steps - 1:
            dt_h = float(tos_h[idx + 1] - tos_h[idx])
            kd_pred = np.asarray(_kd_h1(prof.temperature_k, cfg), dtype=float)
            a_pred = _advance_activity(a_now, kd_pred, dt_h, deact.order)
            if predictor_corrector:
                # Predictor-corrector (Heun) for T(z, t) coupling across dt_h.
                prof_pred = solve_steady_state(
                    cfg, activity_profile=a_pred, z_eval=z_grid, rtol=rtol, atol=atol
                )
                kd_corr = 0.5 * (
                    kd_pred + np.asarray(_kd_h1(prof_pred.temperature_k, cfg), dtype=float)
                )
                a_now = _advance_activity(a_now, kd_corr, dt_h, deact.order)
            else:
                a_now = a_pred

    return DeactivationResult(
        tos_h=tos_h,
        z_m=z_grid,
        activity_map=activity_map,
        temperature_k_map=temp_map,
        x_co2_tos=x_co2_tos,
        s_co_tos=s_co_tos,
        profiles=profiles,
    )
