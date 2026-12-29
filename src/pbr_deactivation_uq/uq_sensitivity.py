"""SALib Sobol global sensitivity analysis and bootstrap/split-conformal 95% UQ."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample
from scipy.optimize import least_squares

from pbr_deactivation_uq.data_loader import split_campaign
from pbr_deactivation_uq.params import SimulationConfig
from pbr_deactivation_uq.pbr_solver import solve_deactivation_tos, solve_steady_state


@dataclass(frozen=True)
class SobolResult:
    """First-order (S1) and total-order (ST) SALib Sobol indices."""

    names: list[str]
    display_labels: list[str]
    s1: np.ndarray
    s1_conf: np.ndarray
    st: np.ndarray
    st_conf: np.ndarray
    output_name: str
    n_base_samples: int
    n_evaluations: int
    output_values: np.ndarray


@dataclass(frozen=True)
class UQCoverageResult:
    """Fitted kinetic/deactivation parameters and held-out 95% UQ metrics."""

    alpha: float
    fitted_params: dict[str, float]
    param_std: dict[str, float]
    q_hat_conformal: float
    residual_sigma_train: float
    rmse_test: float
    mae_test: float
    raw_bootstrap_coverage: float
    conformal_coverage: float
    raw_mean_width: float
    conformal_mean_width: float
    n_train: int
    n_cal: int
    n_test: int
    n_bootstrap: int
    cal_scores: np.ndarray
    sigma_test: np.ndarray
    test_table: pd.DataFrame


def _eval_x_co2_at_tos(
    cfg: SimulationConfig,
    tos_h: float,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    predictor_corrector: bool = False,
) -> float:
    """Evaluate outlet CO2 conversion at operating point `cfg` and time `tos_h`."""
    if tos_h <= 1e-6:
        return solve_steady_state(cfg, rtol=rtol, atol=atol).x_co2_out
    # 3-4 steps over [0, 1000 h] agree with 51-step PC reference to < 0.0002 in X_CO2.
    steps = max(2, int(round(tos_h / 350.0)) + 1)
    step_cfg = replace(
        cfg,
        deactivation=replace(cfg.deactivation, total_tos_h=tos_h, n_tos_steps=steps),
    )
    return float(
        solve_deactivation_tos(
            step_cfg, rtol=rtol, atol=atol, predictor_corrector=predictor_corrector
        ).x_co2_tos[-1]
    )


def _apply_theta(cfg: SimulationConfig, theta: np.ndarray) -> SimulationConfig:
    """Map theta = [log10(k_rwgs_ref), E_a_kJ_mol, log10(kd_ref_h1)] to SimulationConfig."""
    k_ref = 10.0 ** float(theta[0])
    ea_j = float(theta[1]) * 1000.0
    kd_ref = 10.0 ** float(theta[2])
    return replace(
        cfg,
        reactor=replace(cfg.reactor, n_axial_nodes=13),
        kinetics=replace(cfg.kinetics, k_rwgs_ref=k_ref, ea_rwgs_j_mol=ea_j),
        deactivation=replace(cfg.deactivation, kd_ref_h1=kd_ref),
    )


def _predict_dataset(cfg: SimulationConfig, df: pd.DataFrame) -> np.ndarray:
    """Return predicted outlet X_CO2 for each operating point in `df`."""
    preds = np.empty(len(df), dtype=float)
    for idx, row in enumerate(df.itertuples(index=False)):
        cond = cfg.with_feed(
            temperature_in_c=float(row.T_in_C),
            wall_temperature_c=float(row.T_wall_C),
            ghsv_h1=float(row.GHSV_h1),
            h2_co2_ratio=float(row.H2_CO2_ratio),
            pressure_bar=float(row.P_bar),
        )
        preds[idx] = _eval_x_co2_at_tos(cond, float(row.TOS_h), rtol=1e-5, atol=1e-8)
    return preds


def run_sobol_sensitivity(
    cfg: SimulationConfig,
    n_base_samples: int = 128,
    tos_eval_h: float = 500.0,
    eval_temp_c: float | None = 580.0,
    seed: int = 42,
) -> SobolResult:
    """Run SALib Saltelli/Sobol sensitivity on outlet X_CO2 at TOS = `tos_eval_h`.

    Evaluated by default at 580 C (distinct from T_ref = 650 C) so apparent
    activation energy E_a separates cleanly from pre-exponential scale k_0.

    Parameters varied (D = 5):
      - ea_rwgs_kj_mol: apparent rWGS activation energy [kJ/mol]
      - log10_k_rwgs_ref: log10 scale factor on k_0 at T_ref (avoids Arrhenius collinearity)
      - log10_kd_ref_h1: log10 deactivation rate constant at T_ref [h^-1]
      - wall_heat_coeff_w_m2k: overall wall heat transfer coefficient U_wall [W/(m^2*K)]
      - h2_co2_ratio: inlet H2/CO2 molar ratio [-]
    """
    k_ref = cfg.kinetics.k_rwgs_ref
    ea_kj = cfg.kinetics.ea_rwgs_j_mol / 1000.0
    kd_ref = max(cfg.deactivation.kd_ref_h1, 1e-7)
    t_eval_c = cfg.feed.temperature_in_c if eval_temp_c is None else eval_temp_c

    problem = {
        "num_vars": 5,
        "names": [
            "ea_rwgs_kj_mol",
            "log10_k_rwgs_ref",
            "log10_kd_ref_h1",
            "wall_heat_coeff_w_m2k",
            "h2_co2_ratio",
        ],
        "bounds": [
            [ea_kj - 8.0, ea_kj + 8.0],
            [math.log10(0.5 * k_ref), math.log10(2.0 * k_ref)],
            [math.log10(0.25 * kd_ref), math.log10(4.0 * kd_ref)],
            [80.0, 320.0],
            [1.5, 3.5],
        ],
    }
    labels = [
        r"$E_a$ (rWGS)",
        r"$k_0$ (at $T_{\mathrm{ref}}$)",
        r"$k_d$ (deact.)",
        r"$U_{\mathrm{wall}}$",
        r"$\mathrm{H}_2/\mathrm{CO}_2$",
    ]

    samples = sobol_sample.sample(
        problem, n_base_samples, calc_second_order=False, seed=seed
    )
    y = np.empty(samples.shape[0], dtype=float)
    fast_rx = replace(cfg.reactor, n_axial_nodes=13)
    base_cfg = replace(cfg, reactor=fast_rx).with_feed(
        temperature_in_c=t_eval_c, wall_temperature_c=t_eval_c
    )

    for i, row in enumerate(samples):
        ea_val, log_k_val, log_kd_val, u_val, ratio_val = (float(v) for v in row)
        sim_cfg = replace(
            base_cfg,
            reactor=replace(base_cfg.reactor, wall_heat_coeff_w_m2k=u_val),
            kinetics=replace(
                base_cfg.kinetics,
                ea_rwgs_j_mol=ea_val * 1000.0,
                k_rwgs_ref=10.0**log_k_val,
            ),
            deactivation=replace(base_cfg.deactivation, kd_ref_h1=10.0**log_kd_val),
            feed=replace(base_cfg.feed, h2_co2_ratio=ratio_val),
        )
        y[i] = _eval_x_co2_at_tos(sim_cfg, tos_eval_h, rtol=1e-5, atol=1e-8)

    si = sobol_analyze.analyze(
        problem, y, calc_second_order=False, print_to_console=False, seed=seed
    )
    return SobolResult(
        names=list(problem["names"]),
        display_labels=labels,
        s1=np.asarray(si["S1"], dtype=float),
        s1_conf=np.asarray(si["S1_conf"], dtype=float),
        st=np.asarray(si["ST"], dtype=float),
        st_conf=np.asarray(si["ST_conf"], dtype=float),
        output_name=f"X_CO2({t_eval_c:.0f} °C, TOS={tos_eval_h:.0f} h)",
        n_base_samples=n_base_samples,
        n_evaluations=int(samples.shape[0]),
        output_values=y,
    )


def run_uq_coverage_analysis(
    cfg: SimulationConfig,
    campaign_df: pd.DataFrame,
    alpha: float = 0.05,
    n_train: int = 40,
    n_cal: int = 80,
    n_bootstrap: int = 30,
    seed: int = 42,
) -> UQCoverageResult:
    """Fit kinetics on train, bootstrap parameter spread, and calibrate via split-conformal."""
    train_df, cal_df, test_df = split_campaign(
        campaign_df, n_train=n_train, n_cal=n_cal, seed=seed
    )
    y_train = train_df["X_CO2"].to_numpy(dtype=float)
    y_cal = cal_df["X_CO2"].to_numpy(dtype=float)
    y_test = test_df["X_CO2"].to_numpy(dtype=float)

    theta0 = np.array(
        [
            math.log10(cfg.kinetics.k_rwgs_ref),
            cfg.kinetics.ea_rwgs_j_mol / 1000.0,
            math.log10(max(cfg.deactivation.kd_ref_h1, 1e-7)),
        ],
        dtype=float,
    )
    lb = theta0 - np.array([0.8, 15.0, 1.0])
    ub = theta0 + np.array([0.8, 15.0, 1.0])

    def _residuals(theta: np.ndarray) -> np.ndarray:
        return _predict_dataset(_apply_theta(cfg, theta), train_df) - y_train

    fit = least_squares(
        _residuals,
        theta0,
        bounds=(lb, ub),
        diff_step=2e-3,
        ftol=1e-4,
        xtol=1e-4,
        max_nfev=25,
    )
    theta_hat = fit.x
    dof = max(len(y_train) - len(theta_hat), 1)
    s2_res = float(np.sum(fit.fun**2) / dof)
    sigma_res = math.sqrt(s2_res)

    # Regularized Gauss-Newton parameter covariance (J^T J + lambda I)^-1 * s^2.
    jtj = fit.jac.T @ fit.jac
    reg = 1e-6 * max(float(np.trace(jtj)), 1.0) * np.eye(len(theta_hat))
    cov_theta = s2_res * np.linalg.inv(jtj + reg)
    cov_theta = 0.5 * (cov_theta + cov_theta.T)

    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(theta_hat, cov_theta, size=n_bootstrap)
    draws = np.clip(draws, lb, ub)

    fit_cfg = _apply_theta(cfg, theta_hat)
    mu_cal = _predict_dataset(fit_cfg, cal_df)
    mu_test = _predict_dataset(fit_cfg, test_df)

    boot_cal = np.empty((n_bootstrap, len(cal_df)), dtype=float)
    boot_test = np.empty((n_bootstrap, len(test_df)), dtype=float)
    for b, th in enumerate(draws):
        b_cfg = _apply_theta(cfg, th)
        boot_cal[b, :] = _predict_dataset(b_cfg, cal_df)
        boot_test[b, :] = _predict_dataset(b_cfg, test_df)

    sigma_cal = np.sqrt(np.var(boot_cal, axis=0, ddof=1) + s2_res)
    sigma_test = np.sqrt(np.var(boot_test, axis=0, ddof=1) + s2_res)

    # Finite-sample split-conformal normalized nonconformity score (Lei et al., 2018).
    scores_cal = np.abs(y_cal - mu_cal) / np.maximum(sigma_cal, 1e-4)
    q_level = min(math.ceil((len(y_cal) + 1) * (1.0 - alpha)) / len(y_cal), 1.0)
    q_hat = float(np.quantile(scores_cal, q_level, method="higher"))

    # Two-sided normal factor z_(1 - alpha/2).
    z_crit = 1.959963984540054 if abs(alpha - 0.05) < 1e-9 else float(
        np.quantile(rng.standard_normal(200000), 1.0 - 0.5 * alpha)
    )
    raw_lo = np.clip(mu_test - z_crit * sigma_test, 0.0, 1.0)
    raw_hi = np.clip(mu_test + z_crit * sigma_test, 0.0, 1.0)
    conf_lo = np.clip(mu_test - q_hat * sigma_test, 0.0, 1.0)
    conf_hi = np.clip(mu_test + q_hat * sigma_test, 0.0, 1.0)

    in_raw = (y_test >= raw_lo) & (y_test <= raw_hi)
    in_conf = (y_test >= conf_lo) & (y_test <= conf_hi)
    err = y_test - mu_test

    param_std_vec = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))
    test_table = test_df.copy()
    test_table["X_CO2_pred"] = mu_test
    test_table["sigma_pred"] = sigma_test
    test_table["raw_lo"] = raw_lo
    test_table["raw_hi"] = raw_hi
    test_table["conf_lo"] = conf_lo
    test_table["conf_hi"] = conf_hi
    test_table["covered_raw"] = in_raw
    test_table["covered_conformal"] = in_conf

    return UQCoverageResult(
        alpha=alpha,
        fitted_params={
            "k_rwgs_ref": float(10.0 ** theta_hat[0]),
            "ea_rwgs_j_mol": float(theta_hat[1] * 1000.0),
            "kd_ref_h1": float(10.0 ** theta_hat[2]),
        },
        param_std={
            "log10_k_rwgs_ref": float(param_std_vec[0]),
            "ea_rwgs_kj_mol": float(param_std_vec[1]),
            "log10_kd_ref_h1": float(param_std_vec[2]),
        },
        q_hat_conformal=q_hat,
        residual_sigma_train=sigma_res,
        rmse_test=float(np.sqrt(np.mean(err**2))),
        mae_test=float(np.mean(np.abs(err))),
        raw_bootstrap_coverage=float(np.mean(in_raw)),
        conformal_coverage=float(np.mean(in_conf)),
        raw_mean_width=float(np.mean(raw_hi - raw_lo)),
        conformal_mean_width=float(np.mean(conf_hi - conf_lo)),
        n_train=len(train_df),
        n_cal=len(cal_df),
        n_test=len(test_df),
        n_bootstrap=n_bootstrap,
        cal_scores=scores_cal,
        sigma_test=sigma_test,
        test_table=test_table,
    )
