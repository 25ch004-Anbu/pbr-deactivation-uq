"""Tests for CSV loader, SALib Sobol sensitivity, and bootstrap/conformal UQ."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pbr_deactivation_uq.cli import main as cli_main
from pbr_deactivation_uq.data_loader import generate_synthetic_campaign, load_experimental_csv
from pbr_deactivation_uq.params import load_config
from pbr_deactivation_uq.pbr_solver import solve_deactivation_tos
from pbr_deactivation_uq.uq_sensitivity import run_sobol_sensitivity, run_uq_coverage_analysis


def _base_cfg():
    return load_config("configs/rwgs_fixed_bed.yaml")


def test_experimental_csv_loader_validates_schema(tmp_path: Path) -> None:
    csv_path = tmp_path / "rwgs_sample.csv"
    csv_path.write_text(
        "T_in_C,GHSV_h1,H2_CO2_ratio,P_bar,X_CO2,S_CO\n"
        "600,14000,2.5,3.0,0.38,0.92\n"
        "700,14000,2.5,3.0,0.58,0.96\n",
        encoding="utf-8",
    )
    ds = load_experimental_csv(csv_path)
    assert ds.provenance == "public-external-data"
    assert len(ds.data) == 2
    assert "T_wall_C" in ds.data.columns

    bad_path = tmp_path / "bad.csv"
    bad_path.write_text("T_in_C,GHSV_h1\n600,14000\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required columns"):
        load_experimental_csv(bad_path)


def test_second_order_coking_deactivation_monotone() -> None:
    base = _base_cfg()
    cfg = replace(
        base,
        reactor=replace(base.reactor, n_axial_nodes=21),
        deactivation=replace(base.deactivation, order=2.0, n_tos_steps=9, total_tos_h=1000.0),
    )
    res = solve_deactivation_tos(cfg)
    assert np.all(np.diff(res.activity_map, axis=0) <= 1e-12)
    assert res.x_co2_tos[-1] < res.x_co2_tos[0]


def test_salib_sobol_indices_finite_and_coherent() -> None:
    cfg = _base_cfg()
    res = run_sobol_sensitivity(
        cfg, n_base_samples=64, tos_eval_h=500.0, eval_temp_c=580.0, seed=42
    )
    assert res.n_evaluations == 64 * (5 + 2)
    assert np.all(np.isfinite(res.s1))
    assert np.all(np.isfinite(res.st))
    # Total-order index >= first-order index within Saltelli finite-sample MC error.
    assert np.all(res.st >= res.s1 - 0.15)
    assert 0.5 < float(np.sum(res.s1)) < 1.35
    assert float(np.sum(res.st)) >= 0.85


def test_bootstrap_conformal_95pct_uq_coverage() -> None:
    cfg = _base_cfg()
    camp = generate_synthetic_campaign(cfg, n_conditions=120, seed=42, noise_std_x=0.015)
    assert camp.provenance == "synthetic-disturbance"
    uq = run_uq_coverage_analysis(
        cfg,
        camp.data,
        alpha=0.05,
        n_train=30,
        n_cal=45,
        n_bootstrap=15,
        seed=42,
    )
    assert uq.n_test == 45
    assert 0.88 <= uq.conformal_coverage <= 1.0
    assert uq.rmse_test < 0.04
    assert uq.conformal_mean_width > 0.0


def test_cli_simulate_and_eval_csv(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_json = tmp_path / "sim.json"
    assert cli_main(["simulate", "--output", str(out_json)]) == 0
    assert out_json.exists()
    out = capsys.readouterr().out
    assert "x_co2_out" in out

    csv_path = tmp_path / "exp.csv"
    csv_path.write_text(
        "T_in_C,GHSV_h1,H2_CO2_ratio,P_bar,X_CO2,S_CO\n"
        "650,14000,2.5,3.0,0.44,0.93\n",
        encoding="utf-8",
    )
    assert cli_main(["eval-csv", "--csv", str(csv_path)]) == 0
    assert "rmse_x_co2" in capsys.readouterr().out
