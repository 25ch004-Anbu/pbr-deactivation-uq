"""Generate publication-grade 300 DPI PNG + SVG benchmark figures and metrics JSON."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from pbr_deactivation_uq.data_loader import generate_synthetic_campaign
from pbr_deactivation_uq.params import load_config
from pbr_deactivation_uq.pbr_solver import (
    max_relative_atom_error,
    solve_deactivation_tos,
    solve_steady_state,
)
from pbr_deactivation_uq.thermo_kinetics import (
    coupled_equilibrium,
    rwgs_equilibrium_conversion,
)
from pbr_deactivation_uq.uq_sensitivity import (
    run_sobol_sensitivity,
    run_uq_coverage_analysis,
)

# Okabe-Ito colorblind-safe palette.
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_BLACK = "#222222"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#CCCCCC",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.6,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#DDDDDD",
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def make_fig1(cfg, fig_dir: Path) -> dict[str, object]:
    temps_c = np.linspace(450.0, 950.0, 51)
    temps_k = temps_c + 273.15

    x_eq_20 = [100.0 * rwgs_equilibrium_conversion(tk, 2.0) for tk in temps_k]
    x_eq_25 = [100.0 * rwgs_equilibrium_conversion(tk, 2.5) for tk in temps_k]
    x_eq_30 = [100.0 * rwgs_equilibrium_conversion(tk, 3.0) for tk in temps_k]

    x_cpl_3 = []
    s_co_p = {1.0: [], 3.0: [], 10.0: []}
    for tk in temps_k:
        for p_bar in (1.0, 3.0, 10.0):
            ce = coupled_equilibrium(float(tk), p_bar, 2.5)
            s_co_p[p_bar].append(100.0 * ce["S_CO"])
            if p_bar == 3.0:
                x_cpl_3.append(100.0 * ce["X_CO2"])

    prof_wall = solve_steady_state(cfg)
    prof_adiab = solve_steady_state(
        replace(cfg, reactor=replace(cfg.reactor, heat_transfer_mode="adiabatic"))
    )
    prof_adiab_rwgs = solve_steady_state(
        replace(
            cfg,
            reactor=replace(cfg.reactor, heat_transfer_mode="adiabatic"),
            catalyst=replace(cfg.catalyst, include_methanation=False),
        )
    )
    prof_iso = solve_steady_state(
        replace(cfg, reactor=replace(cfg.reactor, heat_transfer_mode="isothermal"))
    )
    z_norm = prof_wall.z_m / cfg.reactor.length_m
    x_eq_wall = 100.0 * rwgs_equilibrium_conversion(
        cfg.feed.wall_temperature_k, cfg.feed.h2_co2_ratio
    )

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), constrained_layout=True)

    # (a) Equilibrium conversion vs T
    ax = axes[0, 0]
    ax.plot(temps_c, x_eq_20, color=OI_SKY, lw=1.8, label=r"rWGS eq., $\mathrm{H_2/CO_2}=2.0$")
    ax.plot(temps_c, x_eq_25, color=OI_BLUE, lw=2.0, label=r"rWGS eq., $\mathrm{H_2/CO_2}=2.5$")
    ax.plot(temps_c, x_eq_30, color=OI_GREEN, lw=1.8, label=r"rWGS eq., $\mathrm{H_2/CO_2}=3.0$")
    ax.plot(
        temps_c,
        x_cpl_3,
        color=OI_VERMILION,
        lw=2.0,
        ls="--",
        label=r"Coupled eq. (3 bar, $\mathrm{H_2/CO_2}=2.5$)",
    )
    ax.set_xlabel("Temperature [°C]")
    ax.set_ylabel(r"Equilibrium $\mathrm{CO_2}$ conversion [%]")
    ax.set_title("(a) Thermodynamic Equilibrium Conversion")
    ax.legend(loc="lower right")

    # (b) Coupled equilibrium CO selectivity vs T and P
    ax = axes[0, 1]
    ax.plot(temps_c, s_co_p[1.0], color=OI_GREEN, lw=2.0, label="P = 1 bar")
    ax.plot(temps_c, s_co_p[3.0], color=OI_BLUE, lw=2.0, label="P = 3 bar")
    ax.plot(temps_c, s_co_p[10.0], color=OI_VERMILION, lw=2.0, label="P = 10 bar")
    ax.axhline(90.0, color=OI_BLACK, lw=0.8, ls=":", alpha=0.7)
    ax.set_xlabel("Temperature [°C]")
    ax.set_ylabel("Equilibrium CO selectivity [%]")
    ax.set_title(r"(b) Coupled Equilibrium Selectivity ($\mathrm{H_2/CO_2}=2.5$)")
    ax.set_ylim(-2, 104)
    ax.legend(loc="lower right")

    # (c) Axial temperature profile
    ax = axes[1, 0]
    ax.plot(z_norm, prof_iso.temperature_k - 273.15, color=OI_BLACK, ls=":", lw=1.4, label="Isothermal")
    ax.plot(
        z_norm,
        prof_wall.temperature_k - 273.15,
        color=OI_BLUE,
        lw=2.1,
        label="Wall-heated (coupled)",
    )
    ax.plot(
        z_norm,
        prof_adiab.temperature_k - 273.15,
        color=OI_ORANGE,
        lw=2.0,
        ls="--",
        label="Adiabatic (coupled)",
    )
    ax.plot(
        z_norm,
        prof_adiab_rwgs.temperature_k - 273.15,
        color=OI_VERMILION,
        lw=2.0,
        ls="-.",
        label="Adiabatic (rWGS only)",
    )
    ax.set_xlabel("Normalized bed position, z/L [-]")
    ax.set_ylabel("Gas temperature [°C]")
    ax.set_title(r"(c) Axial Temperature ($T_{\mathrm{in}}=T_{\mathrm{wall}}=650\,^\circ$C)")
    ax.legend(loc="lower left")

    # (d) Axial conversion & pressure drop
    ax = axes[1, 1]
    l1 = ax.plot(z_norm, 100.0 * prof_wall.x_co2_profile, color=OI_BLUE, lw=2.2, label=r"$X_{\mathrm{CO_2}}(z)$ wall-heated")
    l2 = ax.axhline(x_eq_wall, color=OI_GREEN, ls="--", lw=1.4, label=f"rWGS eq. at 650 °C ({x_eq_wall:.1f}%)")
    ax.set_xlabel("Normalized bed position, z/L [-]")
    ax.set_ylabel(r"$\mathrm{CO_2}$ conversion [%]", color=OI_BLUE)
    ax.tick_params(axis="y", labelcolor=OI_BLUE)
    ax.set_title("(d) Axial Conversion and Ergun Pressure Drop")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(z_norm, prof_wall.pressure_pa / 1e5, color=OI_VERMILION, lw=1.9, ls="-.", label="Pressure P(z) [bar]")
    ax2.set_ylabel("Absolute pressure [bar]", color=OI_VERMILION)
    ax2.tick_params(axis="y", labelcolor=OI_VERMILION)

    lines = [l1[0], l2, l3[0]]
    ax.legend(
        lines,
        [ln.get_label() for ln in lines],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.94),
    )

    fig.text(
        0.01,
        -0.025,
        "Provenance: NIST-JANAF Shomate thermochemistry (theoretical) + literature-parameter kinetic model "
        "(1D PBR, GHSV = 14,000 h⁻¹, P = 3 bar). No synthetic points labeled as experimental.",
        fontsize=7.5,
        color="#555555",
    )
    _save_fig(fig, fig_dir, "fig1_equilibrium_and_axial")

    return {
        "wall_x_co2_out": prof_wall.x_co2_out,
        "wall_s_co_out": prof_wall.s_co_out,
        "wall_t_min_c": prof_wall.t_min_c,
        "wall_t_out_c": prof_wall.t_out_c,
        "wall_dp_bar": prof_wall.dp_bar,
        "wall_max_rel_atom_error": max(max_relative_atom_error(prof_wall.molar_flows_mol_s).values()),
        "adiab_coupled_t_min_c": prof_adiab.t_min_c,
        "adiab_rwgs_t_out_c": prof_adiab_rwgs.t_out_c,
        "rwgs_eq_650c": x_eq_wall / 100.0,
    }


def make_fig2(cfg, fig_dir: Path) -> dict[str, object]:
    temps_c = (550.0, 650.0, 700.0)
    colors = {550.0: OI_GREEN, 650.0: OI_BLUE, 700.0: OI_VERMILION}
    results = {}
    for tc in temps_c:
        sub_cfg = cfg.with_feed(temperature_in_c=tc, wall_temperature_c=tc)
        results[tc] = solve_deactivation_tos(sub_cfg)

    base = results[650.0]
    z_norm = base.z_m / cfg.reactor.length_m

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), constrained_layout=True)

    # (a) 2D activity field a(z/L, TOS) at 650 C
    ax = axes[0, 0]
    mesh = ax.pcolormesh(
        base.tos_h,
        z_norm,
        base.activity_map.T,
        shading="auto",
        cmap="viridis",
        vmin=float(np.min(base.activity_map)) - 0.01,
        vmax=1.0,
    )
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("Catalyst activity, a [-]")
    ax.set_xlabel("Time on stream, TOS [h]")
    ax.set_ylabel("Normalized bed position, z/L [-]")
    ax.set_title(r"(a) Catalyst Activity Field at 650 °C ($d=1$)")

    # (b) X_CO2 drift vs TOS
    ax = axes[0, 1]
    for tc in temps_c:
        r = results[tc]
        ax.plot(r.tos_h, 100.0 * r.x_co2_tos, color=colors[tc], lw=2.1, label=f"{tc:.0f} °C")
    ax.set_xlabel("Time on stream, TOS [h]")
    ax.set_ylabel(r"Outlet $\mathrm{CO_2}$ conversion [%]")
    ax.set_title(r"(b) Conversion Drift Over 1,000 h TOS")
    ax.set_ylim(18, 57)
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.42))

    # (c) CO selectivity drift vs TOS
    ax = axes[1, 0]
    for tc in temps_c:
        r = results[tc]
        ax.plot(r.tos_h, 100.0 * r.s_co_tos, color=colors[tc], lw=2.1, label=f"{tc:.0f} °C")
    ax.set_xlabel("Time on stream, TOS [h]")
    ax.set_ylabel("Outlet CO selectivity [%]")
    ax.set_title("(c) CO Selectivity Evolution Over 1,000 h TOS")
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.34))

    # (d) End-of-run axial activity profile at TOS = 1000 h
    ax = axes[1, 1]
    for tc in temps_c:
        r = results[tc]
        ax.plot(z_norm, r.activity_map[-1], color=colors[tc], lw=2.1, label=f"{tc:.0f} °C")
    ax.set_xlabel("Normalized bed position, z/L [-]")
    ax.set_ylabel("Activity at TOS = 1,000 h, a(z) [-]")
    ax.set_title("(d) Axial Sintering Profile at 1,000 h")
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.62))

    fig.text(
        0.01,
        -0.025,
        "Provenance: mechanistic quasi-steady PBR + literature-parameter first-order Arrhenius deactivation "
        "(da/dt = -k_d(T) a, GHSV = 14,000 h⁻¹, P = 3 bar, H₂/CO₂ = 2.5).",
        fontsize=7.5,
        color="#555555",
    )
    _save_fig(fig, fig_dir, "fig2_deactivation_tos")

    summary: dict[str, object] = {}
    for tc in temps_c:
        r = results[tc]
        max_err = max(
            max(max_relative_atom_error(p.molar_flows_mol_s).values()) for p in r.profiles
        )
        summary[f"{int(tc)}C"] = {
            "x_co2_t0": float(r.x_co2_tos[0]),
            "x_co2_1000h": float(r.x_co2_tos[-1]),
            "s_co_t0": float(r.s_co_tos[0]),
            "s_co_1000h": float(r.s_co_tos[-1]),
            "activity_min_1000h": float(r.activity_map[-1].min()),
            "activity_max_1000h": float(r.activity_map[-1].max()),
            "max_rel_atom_error_all_tos": max_err,
        }
    return summary


def make_fig3(cfg, fig_dir: Path) -> dict[str, object]:
    sob = run_sobol_sensitivity(
        cfg, n_base_samples=256, tos_eval_h=500.0, eval_temp_c=580.0, seed=42
    )
    order = np.argsort(sob.st)[::-1]

    labels = [sob.display_labels[i] for i in order]
    s1 = sob.s1[order]
    s1c = sob.s1_conf[order]
    st = sob.st[order]
    stc = sob.st_conf[order]
    names = [sob.names[i] for i in order]

    y_pos = np.arange(len(labels))
    bar_h = 0.36

    fig, ax = plt.subplots(figsize=(8.0, 4.6), constrained_layout=True)
    ax.barh(
        y_pos - bar_h / 2.0,
        s1,
        height=bar_h,
        xerr=s1c,
        color=OI_BLUE,
        capsize=3,
        label="First-order index ($S_1$)",
    )
    ax.barh(
        y_pos + bar_h / 2.0,
        st,
        height=bar_h,
        xerr=stc,
        color=OI_VERMILION,
        capsize=3,
        label="Total-order index ($S_T$)",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Sobol sensitivity index [-]")
    ax.set_title(
        r"Global Sensitivity of $X_{\mathrm{CO}_2}$ (580 °C, TOS = 500 h) "
        f"(SALib Saltelli, N={sob.n_base_samples}, {sob.n_evaluations} runs)"
    )
    ax.set_xlim(min(0.0, float(np.min(s1 - s1c)) - 0.03), max(1.0, float(np.max(st + stc)) + 0.08))
    ax.legend(loc="lower right")

    for i in range(len(labels)):
        ax.text(
            max(st[i] + stc[i], 0.0) + 0.015,
            y_pos[i] + bar_h / 2.0,
            f"{st[i]:.3f}",
            va="center",
            fontsize=8.0,
            color="#333333",
        )

    fig.text(
        0.01,
        -0.035,
        "Provenance: SALib Saltelli/Sobol quasi-Monte Carlo variance decomposition on mechanistic 1D PBR "
        "(580 °C, 3 bar, GHSV = 14,000 h⁻¹). Error bars show 95% bootstrap confidence intervals.",
        fontsize=7.5,
        color="#555555",
    )
    _save_fig(fig, fig_dir, "fig3_sobol_sensitivity")

    return {
        "output": sob.output_name,
        "n_base_samples": sob.n_base_samples,
        "n_evaluations": sob.n_evaluations,
        "ranked_indices": [
            {
                "name": names[i],
                "S1": float(s1[i]),
                "S1_conf": float(s1c[i]),
                "ST": float(st[i]),
                "ST_conf": float(stc[i]),
            }
            for i in range(len(names))
        ],
    }


def make_fig4(cfg, fig_dir: Path, data_dir: Path) -> dict[str, object]:
    camp = generate_synthetic_campaign(
        cfg, n_conditions=200, seed=42, noise_std_x=0.015, noise_std_s=0.012
    )
    # Save clearly labeled synthetic CSV schema example (NOT Mendeley measurements).
    data_dir.mkdir(parents=True, exist_ok=True)
    camp.data[["T_in_C", "GHSV_h1", "H2_CO2_ratio", "P_bar", "TOS_h", "X_CO2", "S_CO", "provenance"]].head(20).to_csv(
        data_dir / "example_synthetic_schema.csv", index=False
    )

    uq = run_uq_coverage_analysis(
        cfg,
        camp.data,
        alpha=0.05,
        n_train=40,
        n_cal=80,
        n_bootstrap=30,
        seed=42,
    )
    tt = uq.test_table
    y_obs = tt["X_CO2"].to_numpy(dtype=float) * 100.0
    y_pred = tt["X_CO2_pred"].to_numpy(dtype=float) * 100.0
    lo = tt["conf_lo"].to_numpy(dtype=float) * 100.0
    hi = tt["conf_hi"].to_numpy(dtype=float) * 100.0
    covered = tt["covered_conformal"].to_numpy(dtype=bool)
    sigma_test = uq.sigma_test
    cal_scores = uq.cal_scores
    pred_f = tt["X_CO2_pred"].to_numpy(dtype=float)
    obs_f = tt["X_CO2"].to_numpy(dtype=float)

    nominals = np.linspace(0.50, 0.99, 25)
    cov_conf_curve = []
    cov_raw_curve = []
    for nom in nominals:
        ql = min(math.ceil((len(cal_scores) + 1) * nom) / len(cal_scores), 1.0)
        qh = float(np.quantile(cal_scores, ql, method="higher"))
        z_n = float(norm.ppf(0.5 + 0.5 * nom))
        lo_c = np.clip(pred_f - qh * sigma_test, 0.0, 1.0)
        hi_c = np.clip(pred_f + qh * sigma_test, 0.0, 1.0)
        lo_r = np.clip(pred_f - z_n * sigma_test, 0.0, 1.0)
        hi_r = np.clip(pred_f + z_n * sigma_test, 0.0, 1.0)
        cov_conf_curve.append(float(np.mean((obs_f >= lo_c) & (obs_f <= hi_c))))
        cov_raw_curve.append(float(np.mean((obs_f >= lo_r) & (obs_f <= hi_r))))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), constrained_layout=True)

    # (a) Parity with 95% split-conformal intervals
    ax = axes[0]
    yerr_lo = np.maximum(y_pred - lo, 0.0)
    yerr_hi = np.maximum(hi - y_pred, 0.0)
    ax.errorbar(
        y_obs[covered],
        y_pred[covered],
        yerr=np.vstack([yerr_lo[covered], yerr_hi[covered]]),
        fmt="o",
        ms=4.5,
        color=OI_BLUE,
        ecolor=OI_SKY,
        elinewidth=1.0,
        capsize=1.8,
        label=f"Covered ({int(covered.sum())}/{len(covered)})",
    )
    if (~covered).any():
        ax.errorbar(
            y_obs[~covered],
            y_pred[~covered],
            yerr=np.vstack([yerr_lo[~covered], yerr_hi[~covered]]),
            fmt="s",
            ms=5.0,
            color=OI_VERMILION,
            ecolor=OI_VERMILION,
            elinewidth=1.2,
            capsize=2.0,
            label=f"Outside 95% PI ({int((~covered).sum())}/{len(covered)})",
        )
    lims = [min(float(y_obs.min()), float(y_pred.min())) - 3.0, max(float(y_obs.max()), float(y_pred.max())) + 3.0]
    ax.plot(lims, lims, color=OI_BLACK, ls="--", lw=1.1, label="1:1 Parity")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"Held-out synthetic observed $X_{\mathrm{CO_2}}$ [%]")
    ax.set_ylabel(r"Predicted $X_{\mathrm{CO_2}}$ with 95% conformal PI [%]")
    ax.set_title("(a) Held-Out Predictions and 95% UQ Intervals")
    ax.legend(loc="upper left")
    ax.text(
        0.97,
        0.05,
        f"RMSE = {100.0 * uq.rmse_test:.2f} pp\n"
        f"MAE = {100.0 * uq.mae_test:.2f} pp\n"
        f"Raw boot. cov. = {100.0 * uq.raw_bootstrap_coverage:.1f}%\n"
        f"Conformal cov. = {100.0 * uq.conformal_coverage:.1f}%\n"
        f"Mean width = {100.0 * uq.conformal_mean_width:.2f} pp\n"
        f"$\\hat{{q}}_{{0.95}}$ = {uq.q_hat_conformal:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
    )

    # (b) Coverage reliability curve
    ax = axes[1]
    ax.plot([50, 99], [50, 99], color=OI_BLACK, ls="--", lw=1.1, label="Ideal calibration")
    ax.plot(100.0 * nominals, 100.0 * np.asarray(cov_raw_curve), color=OI_ORANGE, lw=1.9, label="Parametric bootstrap")
    ax.plot(100.0 * nominals, 100.0 * np.asarray(cov_conf_curve), color=OI_GREEN, lw=2.0, label="Split-conformal (cal.)")
    ax.scatter(
        [95.0],
        [100.0 * uq.conformal_coverage],
        color=OI_BLUE,
        s=55,
        zorder=5,
        label=f"95% test point ({100.0 * uq.conformal_coverage:.1f}%)",
    )
    ax.set_xlabel("Nominal coverage level, 1 - α [%]")
    ax.set_ylabel("Empirical held-out coverage [%]")
    ax.set_title(f"(b) Reliability Diagram ($n_{{cal}}={uq.n_cal}$, $n_{{test}}={uq.n_test}$)")
    ax.set_xlim(49, 100)
    ax.set_ylim(45, 102)
    ax.legend(loc="lower right")

    fig.text(
        0.01,
        -0.035,
        "Provenance: synthetic-disturbance noisy campaign (seed=42, σ_X = 1.5 pp, not Mendeley experimental points). "
        "Split: 40 train / 80 calibration / 80 held-out test.",
        fontsize=7.5,
        color="#555555",
    )
    _save_fig(fig, fig_dir, "fig4_uq_95pct_coverage")

    return {
        "provenance": camp.provenance,
        "true_params": camp.true_params,
        "fitted_params": uq.fitted_params,
        "q_hat_conformal": uq.q_hat_conformal,
        "rmse_test": uq.rmse_test,
        "mae_test": uq.mae_test,
        "raw_bootstrap_coverage": uq.raw_bootstrap_coverage,
        "conformal_coverage": uq.conformal_coverage,
        "raw_mean_width": uq.raw_mean_width,
        "conformal_mean_width": uq.conformal_mean_width,
        "splits": {"train": uq.n_train, "cal": uq.n_cal, "test": uq.n_test},
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "rwgs_fixed_bed.yaml")
    fig_dir = root / "results" / "figures"
    data_dir = root / "data"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _apply_style()

    metrics = {
        "fig1_equilibrium_and_axial": make_fig1(cfg, fig_dir),
        "fig2_deactivation_tos": make_fig2(cfg, fig_dir),
        "fig3_sobol_sensitivity": make_fig3(cfg, fig_dir),
        "fig4_uq_95pct_coverage": make_fig4(cfg, fig_dir, data_dir),
    }
    out_json = root / "results" / "metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
