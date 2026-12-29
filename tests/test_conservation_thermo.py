"""Conservation laws, thermodynamic consistency, and PBR physics tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pbr_deactivation_uq.params import load_config
from pbr_deactivation_uq.pbr_solver import (
    atom_balances,
    max_relative_atom_error,
    solve_deactivation_tos,
    solve_steady_state,
)
from pbr_deactivation_uq.thermo_kinetics import (
    coupled_equilibrium,
    ergun_dp_dz,
    keq_meth,
    keq_meth_xu_froment,
    keq_rwgs,
    keq_rwgs_moe,
    reaction_enthalpy,
    reaction_rates,
    rwgs_equilibrium_conversion,
)


def _base_cfg():
    return load_config("configs/rwgs_fixed_bed.yaml")


def test_standard_reaction_enthalpies_match_nist() -> None:
    dh_rwgs = reaction_enthalpy("rwgs", 298.15) / 1000.0
    dh_meth = reaction_enthalpy("meth", 298.15) / 1000.0
    assert abs(dh_rwgs - 41.2) < 0.2
    assert abs(dh_meth - (-165.0)) < 0.2


def test_keq_matches_moe_and_xu_froment_correlations() -> None:
    for temp_c in (550.0, 600.0, 650.0, 700.0, 750.0):
        temp_k = temp_c + 273.15
        rel_rwgs = abs(keq_rwgs(temp_k) - keq_rwgs_moe(temp_k)) / keq_rwgs(temp_k)
        rel_meth = abs(keq_meth(temp_k) - keq_meth_xu_froment(temp_k)) / keq_meth(temp_k)
        assert rel_rwgs < 0.15
        assert rel_meth < 0.08


def test_reaction_rates_vanish_at_equilibrium() -> None:
    cfg = _base_cfg()
    temp_k = 923.15
    x_eq = rwgs_equilibrium_conversion(temp_k, 2.5)
    p_tot = 3.0
    n_tot = 3.5
    p_vec = np.array([1.0 - x_eq, 2.5 - x_eq, x_eq, x_eq, 0.0]) * (p_tot / n_tot)
    r_rwgs, r_meth = reaction_rates(
        p_vec, temp_k, activity=1.0, kinetics=cfg.kinetics, include_methanation=False
    )
    assert abs(r_rwgs) < 1e-12
    assert r_meth == 0.0

    # Coupled equilibrium point: both r_rwgs and r_meth vanish.
    cpl = coupled_equilibrium(temp_k, pressure_bar=p_tot, h2_co2_ratio=2.5)
    n_vec = np.array([cpl["n_CO2"], cpl["n_H2"], cpl["n_CO"], cpl["n_H2O"], cpl["n_CH4"]])
    p_cpl = n_vec / float(np.sum(n_vec)) * p_tot
    r1_c, r2_c = reaction_rates(
        p_cpl, temp_k, activity=1.0, kinetics=cfg.kinetics, include_methanation=True
    )
    assert abs(r1_c) < 1e-7
    assert abs(r2_c) < 1e-7


@pytest.mark.parametrize("mode", ["isothermal", "adiabatic", "wall_heated"])
def test_elemental_atom_balances_and_ergun_drop(mode: str) -> None:
    cfg = _base_cfg()
    sim_cfg = replace(cfg, reactor=replace(cfg.reactor, heat_transfer_mode=mode))
    prof = solve_steady_state(sim_cfg)

    errs = max_relative_atom_error(prof.molar_flows_mol_s)
    for el in ("C", "H", "O"):
        assert errs[el] < 1e-10, f"{mode} {el} balance error {errs[el]}"

    # Pressure drops monotonically along the packed bed.
    assert np.all(np.diff(prof.pressure_pa) < 0.0)
    assert prof.dp_bar > 0.0
    assert ergun_dp_dz(0.5, 1.0, 3e-5, 0.002, 0.40) < 0.0


def test_conversion_strictly_bounded_by_equilibrium() -> None:
    cfg = _base_cfg()
    # rWGS-only: X_CO2(z) <= X_eq_rWGS(T(z)) along the entire bed.
    rwgs_only = replace(
        cfg,
        catalyst=replace(cfg.catalyst, include_methanation=False),
        feed=replace(cfg.feed, temperature_in_c=720.0, wall_temperature_c=720.0, ghsv_h1=4000.0),
    )
    prof = solve_steady_state(rwgs_only)
    x_eq_local = np.array(
        [rwgs_equilibrium_conversion(tk, rwgs_only.feed.h2_co2_ratio) for tk in prof.temperature_k]
    )
    assert np.all(prof.x_co2_profile <= x_eq_local + 1e-8)

    # Coupled rWGS + methanation: Second-Law sign consistency (r_j * A_j >= 0) at every node,
    # and convergence to coupled Gibbs equilibrium at long residence time (low GHSV).
    for temp_c in (550.0, 650.0, 750.0):
        c = cfg.with_feed(temperature_in_c=temp_c, wall_temperature_c=temp_c, ghsv_h1=4000.0)
        p = solve_steady_state(c)
        for idx in range(len(p.z_m)):
            tk = float(p.temperature_k[idx])
            f = p.molar_flows_mol_s[idx]
            p_bar_vec = (
                np.maximum(f, 0.0)
                / float(np.sum(np.maximum(f, 0.0)))
                * float(p.pressure_pa[idx] / 1e5)
            )
            r1, r2 = reaction_rates(p_bar_vec, tk, 1.0, c.kinetics, include_methanation=True)
            if p_bar_vec[0] > 1e-12 and p_bar_vec[1] > 1e-12:
                q1 = (p_bar_vec[2] * p_bar_vec[3]) / (p_bar_vec[0] * p_bar_vec[1])
                q2 = (p_bar_vec[4] * p_bar_vec[3] ** 2) / (p_bar_vec[0] * p_bar_vec[1] ** 4)
                assert r1 * (1.0 - q1 / keq_rwgs(tk)) >= -1e-14
                assert r2 * (1.0 - q2 / keq_meth(tk)) >= -1e-14

    c_long = cfg.with_feed(temperature_in_c=750.0, wall_temperature_c=750.0, ghsv_h1=200.0)
    p_long = solve_steady_state(c_long)
    ce_long = coupled_equilibrium(
        float(p_long.temperature_k[-1]),
        float(p_long.pressure_pa[-1] / 1e5),
        c_long.feed.h2_co2_ratio,
    )
    assert abs(p_long.x_co2_out - ce_long["X_CO2"]) < 0.005
    assert abs(p_long.s_co_out - ce_long["S_CO"]) < 0.01


def test_endothermic_dip_adiabatic_vs_wall_heated() -> None:
    cfg = _base_cfg()
    base_rwgs = replace(cfg, catalyst=replace(cfg.catalyst, include_methanation=False))
    adiab = solve_steady_state(
        replace(base_rwgs, reactor=replace(base_rwgs.reactor, heat_transfer_mode="adiabatic"))
    )
    wall = solve_steady_state(
        replace(base_rwgs, reactor=replace(base_rwgs.reactor, heat_transfer_mode="wall_heated"))
    )
    iso = solve_steady_state(
        replace(base_rwgs, reactor=replace(base_rwgs.reactor, heat_transfer_mode="isothermal"))
    )

    # Endothermic rWGS cools below inlet temperature in adiabatic mode more than wall-heated.
    assert adiab.t_min_c < wall.t_min_c < iso.t_min_c
    assert abs(iso.t_out_c - iso.temperature_k[0] + 273.15) < 1e-10
    assert adiab.x_co2_out < wall.x_co2_out < iso.x_co2_out


def test_tos_deactivation_atom_balances_and_monotonic_decay() -> None:
    cfg = replace(
        _base_cfg(),
        reactor=replace(_base_cfg().reactor, n_axial_nodes=25),
        deactivation=replace(_base_cfg().deactivation, n_tos_steps=11, total_tos_h=1000.0),
    )
    res = solve_deactivation_tos(cfg)
    # Activity decays monotonically at every axial node.
    assert np.all(np.diff(res.activity_map, axis=0) <= 1e-12)
    assert res.activity_map[-1].mean() < res.activity_map[0].mean()
    assert res.x_co2_tos[-1] < res.x_co2_tos[0]

    # Atom balance holds across every TOS snapshot.
    for prof in res.profiles:
        bal = atom_balances(prof.molar_flows_mol_s)
        for vals in bal.values():
            rel = float(np.max(np.abs(vals - vals[0])) / vals[0])
            assert rel < 1e-10
