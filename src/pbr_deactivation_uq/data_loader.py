"""External fixed-bed rWGS CSV loader and seeded synthetic campaign generator."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from pbr_deactivation_uq.params import SimulationConfig
from pbr_deactivation_uq.pbr_solver import solve_deactivation_tos, solve_steady_state

REQUIRED_EXP_COLUMNS: tuple[str, ...] = (
    "T_in_C",
    "GHSV_h1",
    "H2_CO2_ratio",
    "P_bar",
    "X_CO2",
    "S_CO",
)


@dataclass(frozen=True)
class ExperimentalDataset:
    """Validated fixed-bed rWGS experimental table."""

    data: pd.DataFrame
    source_path: str
    provenance: str = "public-external-data"


@dataclass(frozen=True)
class SyntheticCampaign:
    """Seeded multi-condition noisy campaign for solver verification and UQ."""

    data: pd.DataFrame
    true_params: dict[str, float]
    noise_std_x: float
    noise_std_s: float
    seed: int
    provenance: str = "synthetic-disturbance"


def load_experimental_csv(path: str | Path) -> ExperimentalDataset:
    """Load and validate an external fixed-bed rWGS CSV dataset.

    Expected columns match typical fixed-bed rWGS tabulations (such as
    Komatz et al., Mendeley Data 2026, doi:10.17632/SW7225G8XR.2):
      T_in_C, GHSV_h1, H2_CO2_ratio, P_bar, X_CO2, S_CO
    Optional columns:
      T_wall_C, TOS_h
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Experimental CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_EXP_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")
    if df.empty:
        raise ValueError(f"Experimental CSV {csv_path} contains no rows.")

    clean = df.copy()
    for col in REQUIRED_EXP_COLUMNS:
        clean[col] = pd.to_numeric(clean[col], errors="raise")
    if clean[list(REQUIRED_EXP_COLUMNS)].isna().any().any():
        raise ValueError("Experimental CSV contains NaN values in required columns.")
    if (clean["GHSV_h1"] <= 0.0).any() or (clean["P_bar"] <= 0.0).any():
        raise ValueError("GHSV_h1 and P_bar must be strictly positive.")
    if (clean["H2_CO2_ratio"] <= 0.0).any():
        raise ValueError("H2_CO2_ratio must be strictly positive.")
    if not ((clean["X_CO2"] >= 0.0) & (clean["X_CO2"] <= 1.0)).all():
        raise ValueError("X_CO2 must be fractional in [0, 1].")
    if not ((clean["S_CO"] >= 0.0) & (clean["S_CO"] <= 1.0)).all():
        raise ValueError("S_CO must be fractional in [0, 1].")

    if "T_wall_C" not in clean.columns:
        clean["T_wall_C"] = clean["T_in_C"]
    if "TOS_h" not in clean.columns:
        clean["TOS_h"] = 0.0
    clean["provenance"] = "public-external-data"
    return ExperimentalDataset(data=clean, source_path=str(csv_path))


def generate_synthetic_campaign(
    cfg: SimulationConfig,
    n_conditions: int = 200,
    seed: int = 42,
    noise_std_x: float = 0.015,
    noise_std_s: float = 0.012,
    param_perturbation: dict[str, float] | None = None,
) -> SyntheticCampaign:
    """Generate a clearly labeled synthetic noisy fixed-bed rWGS campaign.

    Applies small known parameter offsets relative to `cfg` plus zero-mean
    Gaussian measurement noise (representing GC/thermocouple uncertainty) so
    calibration, Sobol ranking, and split-conformal UQ can be tested offline.
    """
    rng = np.random.default_rng(seed)
    offsets = param_perturbation or {
        "k_rwgs_ref_mult": 1.08,
        "ea_rwgs_offset_j_mol": -1800.0,
        "kd_ref_mult": 1.12,
    }
    true_kin = replace(
        cfg.kinetics,
        k_rwgs_ref=cfg.kinetics.k_rwgs_ref * offsets["k_rwgs_ref_mult"],
        ea_rwgs_j_mol=cfg.kinetics.ea_rwgs_j_mol + offsets["ea_rwgs_offset_j_mol"],
    )
    true_deact = replace(
        cfg.deactivation,
        kd_ref_h1=cfg.deactivation.kd_ref_h1 * offsets["kd_ref_mult"],
        n_tos_steps=16,
    )
    true_cfg = replace(
        cfg,
        reactor=replace(cfg.reactor, n_axial_nodes=13),
        kinetics=true_kin,
        deactivation=true_deact,
    )

    temps_c = rng.uniform(550.0, 750.0, size=n_conditions)
    ghsvs = rng.uniform(8000.0, 20000.0, size=n_conditions)
    ratios = rng.uniform(1.8, 3.2, size=n_conditions)
    pressures = rng.uniform(1.0, 8.0, size=n_conditions)
    tos_targets = rng.uniform(0.0, cfg.deactivation.total_tos_h, size=n_conditions)

    rows: list[dict[str, float | str]] = []
    for i in range(n_conditions):
        t_c = float(temps_c[i])
        cond_cfg = true_cfg.with_feed(
            temperature_in_c=t_c,
            wall_temperature_c=t_c,
            ghsv_h1=float(ghsvs[i]),
            h2_co2_ratio=float(ratios[i]),
            pressure_bar=float(pressures[i]),
        )
        t_h = float(tos_targets[i])
        if t_h <= 1e-6:
            prof = solve_steady_state(cond_cfg, rtol=1e-6, atol=1e-9)
            x_true, s_true = prof.x_co2_out, prof.s_co_out
        else:
            step_cfg = replace(
                cond_cfg,
                deactivation=replace(
                    cond_cfg.deactivation,
                    total_tos_h=t_h,
                    n_tos_steps=max(2, int(round(t_h / 350.0)) + 1),
                ),
            )
            res = solve_deactivation_tos(step_cfg, rtol=1e-6, atol=1e-9, predictor_corrector=True)
            x_true = float(res.x_co2_tos[-1])
            s_true = float(res.s_co_tos[-1])

        x_obs = float(np.clip(x_true + rng.normal(0.0, noise_std_x), 0.0, 1.0))
        s_obs = float(np.clip(s_true + rng.normal(0.0, noise_std_s), 0.0, 1.0))
        rows.append(
            {
                "T_in_C": t_c,
                "T_wall_C": t_c,
                "GHSV_h1": float(ghsvs[i]),
                "H2_CO2_ratio": float(ratios[i]),
                "P_bar": float(pressures[i]),
                "TOS_h": t_h,
                "X_CO2_true": x_true,
                "S_CO_true": s_true,
                "X_CO2": x_obs,
                "S_CO": s_obs,
                "provenance": "synthetic-disturbance",
            }
        )

    true_params = {
        "k_rwgs_ref": true_kin.k_rwgs_ref,
        "ea_rwgs_j_mol": true_kin.ea_rwgs_j_mol,
        "kd_ref_h1": true_deact.kd_ref_h1,
    }
    return SyntheticCampaign(
        data=pd.DataFrame(rows),
        true_params=true_params,
        noise_std_x=noise_std_x,
        noise_std_s=noise_std_s,
        seed=seed,
    )


def split_campaign(
    df: pd.DataFrame,
    n_train: int = 40,
    n_cal: int = 80,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministically partition a campaign into (train, cal, test) DataFrames."""
    if n_train + n_cal >= len(df):
        raise ValueError("n_train + n_cal must be strictly smaller than len(df).")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    idx_train = perm[:n_train]
    idx_cal = perm[n_train : n_train + n_cal]
    idx_test = perm[n_train + n_cal :]
    return (
        df.iloc[idx_train].reset_index(drop=True),
        df.iloc[idx_cal].reset_index(drop=True),
        df.iloc[idx_test].reset_index(drop=True),
    )
