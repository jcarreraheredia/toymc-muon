"""Pruebas unitarias e integración para la inversión tomográfica 2D de densidad."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from muontoy.cli import main as cli_main
from muontoy.tomography import (
    integrated_guan2015_flux_table,
    invert_density_2d,
    simulate_muography_campaign,
)
from muontoy.ui_plots import make_tomography_inversion_figure
from muontoy.volcano_model import ParametricVolcano3D


def test_flux_table_monotonicity_and_altitude() -> None:
    elev = np.array([5.0, 15.0, 25.0])
    opac_0, f_0 = integrated_guan2015_flux_table(elev, altitude_m=0.0)
    opac_alt, f_alt = integrated_guan2015_flux_table(elev, altitude_m=4500.0)
    assert np.array_equal(opac_0, opac_alt)
    assert f_0.shape == (3, len(opac_0))
    # Monótono no creciente con la opacidad
    assert np.all(np.diff(f_0, axis=1) <= 1e-18)
    # Flujo crece con la altitud (sobretodo a menor opacidad)
    assert np.all(f_alt[:, 0] > f_0[:, 0])


def test_cotopaxi_2d_inversion_recovers_conduit() -> None:
    model = ParametricVolcano3D.cotopaxi_3d(conduit_radius_m=320.0, conduit_density_g_cm3=1.40)
    camp = simulate_muography_campaign(
        model,
        origin_m=[-1550.0, 0.0, 1400.0],
        exposure_months=12.0,
        n_panels=2,
        altitude_m=4800.0,
        filter_mode="residual_dnn",
        seed=42,
    )
    inv = invert_density_2d(camp, smoothing_lambda=1.2, use_gravimetry=False, seed=42)
    m = inv["metrics"]

    assert m["n_rock_pixels"] > 50
    assert m["rmse_inverted_g_cm3"] < m["rmse_raw_g_cm3"]
    assert m["rmse_inverted_g_cm3"] < 0.20
    assert m["pearson_r"] > 0.60
    assert m["conduit_mean_rho_g_cm3"] < m["flank_mean_rho_g_cm3"] - 0.15
    assert m["conduit_snr_sigma"] >= 3.0
    assert m["conduit_detected"] is True


def test_ml_filter_improves_inversion_over_unfiltered() -> None:
    model = ParametricVolcano3D.cotopaxi_3d()
    camp_ml = simulate_muography_campaign(
        model,
        origin_m=[-2300.0, 0.0, 1050.0],
        exposure_months=6.0,
        n_panels=2,
        altitude_m=4500.0,
        filter_mode="residual_dnn",
        raw_bkg_sky_fraction=3.0e-4,
        seed=7,
    )
    camp_raw = simulate_muography_campaign(
        model,
        origin_m=[-2300.0, 0.0, 1050.0],
        exposure_months=6.0,
        n_panels=2,
        altitude_m=4500.0,
        filter_mode="none",
        raw_bkg_sky_fraction=3.0e-4,
        seed=7,
    )
    inv_ml = invert_density_2d(camp_ml, smoothing_lambda=1.5, seed=7)["metrics"]
    inv_raw = invert_density_2d(camp_raw, smoothing_lambda=1.5, seed=7)["metrics"]
    assert inv_ml["total_bkg_counts"] < inv_raw["total_bkg_counts"] * 0.35
    assert inv_ml["rmse_inverted_g_cm3"] < inv_raw["rmse_inverted_g_cm3"]


def test_joint_gravimetry_and_exposure_scaling() -> None:
    model = ParametricVolcano3D.cotopaxi_3d()
    camp_short = simulate_muography_campaign(model, exposure_months=1.0, n_panels=1, seed=11)
    camp_long = simulate_muography_campaign(model, exposure_months=12.0, n_panels=4, seed=11)

    inv_short = invert_density_2d(camp_short, smoothing_lambda=1.5, seed=11)
    inv_long = invert_density_2d(camp_long, smoothing_lambda=1.5, seed=11)
    assert inv_long["metrics"]["mean_posterior_sigma_g_cm3"] < inv_short["metrics"]["mean_posterior_sigma_g_cm3"]
    assert inv_long["metrics"]["rmse_inverted_g_cm3"] <= inv_short["metrics"]["rmse_inverted_g_cm3"] + 0.02

    inv_grav = invert_density_2d(camp_short, smoothing_lambda=1.5, use_gravimetry=True, seed=11)
    assert inv_grav["grav_obs_mgal"] is not None
    assert inv_grav["grav_pred_mgal"] is not None
    assert np.all(np.isfinite(inv_grav["grav_obs_mgal"]))
    assert inv_grav["metrics"]["mean_posterior_sigma_g_cm3"] <= inv_short["metrics"]["mean_posterior_sigma_g_cm3"]


def test_tomography_figure_and_cli(tmp_path: Path) -> None:
    model = ParametricVolcano3D.cotopaxi_3d()
    camp = simulate_muography_campaign(model, exposure_months=6.0, n_panels=2, seed=42)
    inv = invert_density_2d(camp, smoothing_lambda=1.5, use_gravimetry=True, seed=42)
    fig = make_tomography_inversion_figure(inv)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 4

    out_dir = tmp_path / "inv_out"
    rc = cli_main(
        [
            "invert",
            "--volcano",
            "cotopaxi",
            "--months",
            "6",
            "--panels",
            "2",
            "--altitude-m",
            "4500",
            "--filter-mode",
            "residual_dnn",
            "--smoothing",
            "1.5",
            "--gravimetry",
            "--seed",
            "42",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "inversion_summary.json").read_text(encoding="utf-8"))
    assert "rmse_inverted_g_cm3" in summary
    assert summary["use_gravimetry"] is True
    with np.load(out_dir / "inversion_maps.npz", allow_pickle=False) as d:
        assert "inverted_density_g_cm3" in d.files
        assert "posterior_sigma_g_cm3" in d.files
