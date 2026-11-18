"""Pruebas unitarias para muografía casi horizontal en la base del volcán."""

import numpy as np
import pytest

from muontoy.config import load_config
from muontoy.simulate import simulate
from muontoy.volcano import (
    GravimetryCoupling,
    ModularExposureEstimator,
    TimeOfFlightFilter,
    TopographicSurvey,
    calculate_rock_opacity,
)


def test_rock_opacity_base_vs_conduit():
    # 2.5 km de roca en la base plana
    res_base = calculate_rock_opacity(2500.0, density_g_cm3=2.65)
    assert res_base.min_energy_gev > 1500.0  # Requiere E > 1.5 TeV
    assert res_base.opacity_mwe > 6000.0
    assert res_base.transmitted_fraction < 1e-4

    # 800 m en el conducto superior (con tilt de elevación)
    res_conduit = calculate_rock_opacity(800.0, density_g_cm3=2.65)
    assert res_conduit.min_energy_gev < 1000.0  # Mucho más accesible
    assert res_conduit.transmitted_fraction > res_base.transmitted_fraction * 10.0


def test_time_of_flight_filter():
    tof = TimeOfFlightFilter(distance_layers_cm=60.0, sigma_timing_ps=300.0)
    assert np.isclose(tof.expected_tof_ns, 2.001, atol=0.05)

    # Muón que entra por el frente (lado volcán)
    tag_fwd = tof.classify_direction(t_front_ns=10.0, t_back_ns=12.0)
    assert tag_fwd == "FORWARD_VOLCANO"

    # Muón que entra por la espalda (cielo abierto detrás del telescopio)
    tag_bwd = tof.classify_direction(t_front_ns=12.0, t_back_ns=10.0)
    assert tag_bwd == "BACKWARD_SKY"

    # Coincidencia accidental con tiempo disparatado
    tag_noise = tof.classify_direction(t_front_ns=5.0, t_back_ns=15.0)
    assert tag_noise == "AMBIGUOUS"

    # Poder de rechazo
    rejection = tof.backward_rejection_factor()
    assert rejection > 1e4


def test_topographic_survey_tilt_gain():
    survey = TopographicSurvey("cotopaxi", crater_height_m=2000.0, base_radius_m=4000.0)
    path_0deg = survey.rock_path_m(0.0)
    path_10deg = survey.rock_path_m(10.0)

    # Inclinarse +10° hacia arriba debe reducir drásticamente el espesor de roca
    assert path_10deg < path_0deg
    assert path_0deg > 2000.0


def test_modular_exposure_estimator():
    estimator = ModularExposureEstimator(panel_area_m2=1.0, n_panels=1)
    res = estimator.estimate_counts(path_length_m=800.0, exposure_days=180.0)  # 6 meses
    assert res["exposure_months"] == pytest.approx(6.0, rel=0.05)
    assert res["expected_muon_counts"] > 0
    assert 0.0 < res["density_precision_pct"] < 25.0


def test_gravimetry_coupling():
    # Anomalía de placa de Bouguer para un contraste de -0.25 g/cm³ y 200 m de espesor
    anomaly_mgal = GravimetryCoupling.bouguer_slab_mgal(density_contrast_g_cm3=-0.25, thickness_m=200.0)
    assert anomaly_mgal < 0.0  # Déficit de masa
    assert np.isclose(anomaly_mgal, -2.096, atol=0.1)

    sphere_mgal = GravimetryCoupling.sphere_anomaly_mgal(
        density_contrast_g_cm3=-0.3, radius_m=300.0, depth_m=1000.0
    )
    assert sphere_mgal < 0.0


def test_volcano_mode_simulation():
    config = load_config("configs/default.yaml")
    config["volcano_mode"]["enabled"] = True
    config["volcano_mode"]["rock_path_m"] = 800.0
    config["volcano_mode"]["tof_filter"] = True
    config["volcano_mode"]["fast_output_ps"] = 300.0

    res = simulate(config, n_events=50, seed=42, show_progress=False)
    summary = res["summary"]

    assert summary["volcano_mode_enabled"] is True
    assert summary["volcano_e_min_gev"] > 0.0
    assert summary["tof_filter_enabled"] is True
    assert summary["tof_fast_output_ps"] == 300.0
