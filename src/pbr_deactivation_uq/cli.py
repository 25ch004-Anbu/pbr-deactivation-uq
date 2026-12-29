"""Headless CLI for pbr-deactivation-uq."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pbr_deactivation_uq.data_loader import generate_synthetic_campaign, load_experimental_csv
from pbr_deactivation_uq.params import load_config
from pbr_deactivation_uq.pbr_solver import (
    max_relative_atom_error,
    solve_deactivation_tos,
    solve_steady_state,
)
from pbr_deactivation_uq.uq_sensitivity import run_sobol_sensitivity, run_uq_coverage_analysis


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "rwgs_fixed_bed.yaml"


def _cmd_simulate(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.tos:
        res = solve_deactivation_tos(cfg)
        end_prof = res.profiles[-1]
        errs = max_relative_atom_error(end_prof.molar_flows_mol_s)
        payload = {
            "mode": "tos_deactivation",
            "tos_h_end": float(res.tos_h[-1]),
            "x_co2_t0": float(res.x_co2_tos[0]),
            "x_co2_end": float(res.x_co2_tos[-1]),
            "s_co_t0": float(res.s_co_tos[0]),
            "s_co_end": float(res.s_co_tos[-1]),
            "mean_activity_end": float(np.mean(res.activity_map[-1])),
            "min_activity_end": float(np.min(res.activity_map[-1])),
            "max_rel_atom_error": errs,
        }
    else:
        prof = solve_steady_state(cfg)
        errs = max_relative_atom_error(prof.molar_flows_mol_s)
        payload = {
            "mode": "steady_state",
            "heat_transfer_mode": cfg.reactor.heat_transfer_mode,
            "x_co2_out": prof.x_co2_out,
            "s_co_out": prof.s_co_out,
            "t_in_c": cfg.feed.temperature_in_c,
            "t_min_c": prof.t_min_c,
            "t_out_c": prof.t_out_c,
            "dp_bar": prof.dp_bar,
            "max_rel_atom_error": errs,
        }
    _emit(payload, args.output)


def _cmd_sobol(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    res = run_sobol_sensitivity(
        cfg,
        n_base_samples=args.samples,
        tos_eval_h=args.tos_h,
        eval_temp_c=args.temp_c,
        seed=args.seed,
    )
    payload = {
        "output": res.output_name,
        "n_base_samples": res.n_base_samples,
        "n_evaluations": res.n_evaluations,
        "indices": [
            {
                "parameter": name,
                "S1": float(s1),
                "S1_conf": float(s1c),
                "ST": float(st),
                "ST_conf": float(stc),
            }
            for name, s1, s1c, st, stc in zip(
                res.names, res.s1, res.s1_conf, res.st, res.st_conf, strict=True
            )
        ],
    }
    _emit(payload, args.output)


def _cmd_uq(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    camp = generate_synthetic_campaign(cfg, n_conditions=args.n_conditions, seed=args.seed)
    res = run_uq_coverage_analysis(
        cfg,
        camp.data,
        alpha=args.alpha,
        n_train=args.n_train,
        n_cal=args.n_cal,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    payload = {
        "provenance": camp.provenance,
        "alpha": res.alpha,
        "nominal_coverage": 1.0 - res.alpha,
        "fitted_params": res.fitted_params,
        "q_hat_conformal": res.q_hat_conformal,
        "rmse_test": res.rmse_test,
        "mae_test": res.mae_test,
        "raw_bootstrap_coverage": res.raw_bootstrap_coverage,
        "conformal_coverage": res.conformal_coverage,
        "raw_mean_width": res.raw_mean_width,
        "conformal_mean_width": res.conformal_mean_width,
        "splits": {"train": res.n_train, "cal": res.n_cal, "test": res.n_test},
    }
    _emit(payload, args.output)


def _cmd_eval_csv(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    ds = load_experimental_csv(args.csv)
    preds = []
    for row in ds.data.itertuples(index=False):
        cond = cfg.with_feed(
            temperature_in_c=float(row.T_in_C),
            wall_temperature_c=float(row.T_wall_C),
            ghsv_h1=float(row.GHSV_h1),
            h2_co2_ratio=float(row.H2_CO2_ratio),
            pressure_bar=float(row.P_bar),
        )
        prof = solve_steady_state(cond)
        preds.append(prof.x_co2_out)
    pred_arr = np.asarray(preds, dtype=float)
    obs_arr = ds.data["X_CO2"].to_numpy(dtype=float)
    err = pred_arr - obs_arr
    payload = {
        "source": ds.source_path,
        "provenance": ds.provenance,
        "n_rows": int(len(ds.data)),
        "rmse_x_co2": float(np.sqrt(np.mean(err**2))),
        "mae_x_co2": float(np.mean(np.abs(err))),
    }
    _emit(payload, args.output)


def _emit(payload: dict[str, object], output: str | None) -> None:
    text = json.dumps(payload, indent=2)
    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pbr-deactivation-uq",
        description="1D non-isothermal rWGS PBR simulator with deactivation, Sobol sensitivity, and UQ.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--config",
            default=str(_default_config_path()),
            help="Path to YAML simulation config.",
        )
        p.add_argument("--output", default=None, help="Optional JSON output path.")

    p_sim = sub.add_parser("simulate", help="Run steady-state axial PBR or TOS deactivation.")
    _add_common(p_sim)
    p_sim.add_argument("--tos", action="store_true", help="Run 1000 h TOS deactivation march.")
    p_sim.set_defaults(func=_cmd_simulate)

    p_sob = sub.add_parser("sobol", help="Run SALib Saltelli/Sobol sensitivity analysis.")
    _add_common(p_sob)
    p_sob.add_argument("--samples", type=int, default=128, help="Saltelli base sample count N.")
    p_sob.add_argument("--tos-h", type=float, default=500.0, help="TOS evaluation point [h].")
    p_sob.add_argument("--temp-c", type=float, default=580.0, help="Wall/inlet temperature [C].")
    p_sob.add_argument("--seed", type=int, default=42)
    p_sob.set_defaults(func=_cmd_sobol)

    p_uq = sub.add_parser("uq", help="Run parametric bootstrap + split-conformal 95%% UQ check.")
    _add_common(p_uq)
    p_uq.add_argument("--n-conditions", type=int, default=200)
    p_uq.add_argument("--n-train", type=int, default=40)
    p_uq.add_argument("--n-cal", type=int, default=80)
    p_uq.add_argument("--n-bootstrap", type=int, default=60)
    p_uq.add_argument("--alpha", type=float, default=0.05)
    p_uq.add_argument("--seed", type=int, default=42)
    p_uq.set_defaults(func=_cmd_uq)

    p_csv = sub.add_parser("eval-csv", help="Evaluate model residuals against an external CSV.")
    _add_common(p_csv)
    p_csv.add_argument("--csv", required=True, help="Path to experimental rWGS CSV.")
    p_csv.set_defaults(func=_cmd_eval_csv)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
