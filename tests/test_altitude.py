"""Pruebas unitarias y de UI para el escalamiento de flujo cósmico por altitud."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from muontoy.background import generate_environmental_noise
from muontoy.config import load_config, validate_config
from muontoy.geometry import build_detector
from muontoy.shield import LeadShield
from muontoy.simulate import simulate
from muontoy.source import (
    altitude_em_background_factor,
    altitude_muon_flux_factor,
    altitude_overburden_g_cm2,
    guan2015_differential_flux,
    sample_guan2015_muons,
)
from muontoy.volcano import ModularExposureEstimator

ROOT = Path(__file__).resolve().parents[1]


def test_altitude_sea_level_identity_and_monotonicity() -> None:
    assert altitude_overburden_g_cm2(0.0) == pytest.approx(1033.0)
    assert altitude_muon_flux_factor(0.0, 3.0) == 1.0
    assert altitude_em_background_factor(0.0) == 1.0

    # Flujo crece con la altitud (Quito 2850 m < Cotopaxi 4500 m)
    f_0 = float(altitude_muon_flux_factor(0.0, 3.0))
    f_uio = float(altitude_muon_flux_factor(2850.0, 3.0))
    f_coto = float(altitude_muon_flux_factor(4500.0, 3.0))
    assert f_0 < f_uio < f_coto
    assert 1.35 < f_uio < 1.65
    assert 1.70 < f_coto < 2.15

    # Dependencia energética: menor atenuación atmosférica relativa a energías muy altas
    assert float(altitude_muon_flux_factor(4500.0, 1.0)) > float(altitude_muon_flux_factor(4500.0, 3.0))
    assert float(altitude_muon_flux_factor(4500.0, 3.0)) > float(altitude_muon_flux_factor(4500.0, 500.0)) > 1.0

    # Componente electromagnética blanda crece mucho más rápido con la altitud
    assert altitude_em_background_factor(4500.0) > altitude_em_background_factor(2850.0) > 1.0
    assert altitude_overburden_g_cm2(4500.0) < altitude_overburden_g_cm2(2850.0) < 1033.0


def test_altitude_guan2015_and_cos_power_simulation() -> None:
    # Flujo diferencial Guan-2015 escala positivamente con altitud
    fl_0 = float(guan2015_differential_flux(3.0, 0.8, altitude_m=0.0))
    fl_uio = float(guan2015_differential_flux(3.0, 0.8, altitude_m=2850.0))
    fl_coto = float(guan2015_differential_flux(3.0, 0.8, altitude_m=4500.0))
    assert fl_0 < fl_uio < fl_coto

    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    _, _, int_0 = sample_guan2015_muons(200, 1.0, 50.0, 0.0, 60.0, rng1, altitude_m=0.0)
    _, _, int_4500 = sample_guan2015_muons(200, 1.0, 50.0, 0.0, 60.0, rng2, altitude_m=4500.0)
    assert int_4500 > int_0 * 1.2

    # cos_power: identidad exacta a 0 m y aumento de tasa en altura
    cfg0 = load_config(ROOT / "configs" / "default.yaml")
    cfg0["source"]["altitude_m"] = 0.0
    cfg_alt = copy.deepcopy(cfg0)
    cfg_alt["source"]["altitude_m"] = 4500.0

    r0 = simulate(cfg0, n_events=200, seed=42, show_progress=False)
    ra = simulate(cfg_alt, n_events=200, seed=42, show_progress=False)
    assert r0["summary"]["altitude_muon_factor"] == 1.0
    assert ra["summary"]["altitude_muon_factor"] > 1.3
    assert ra["summary"]["source_rate_hz"] > r0["summary"]["source_rate_hz"]
    assert ra["summary"]["weighted_rate_hz"] >= r0["summary"]["weighted_rate_hz"]


def test_altitude_background_and_exposure() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    boxes = build_detector(cfg)
    env_cfg = {"enabled": True, "environment": "cotopaxi", "interaction_prob_per_cm": 0.06}

    n_trials = 5
    window_ns = 5_000_000.0  # 5 ms para estadística Poisson sólida en pocos ensayos
    rng_sea = np.random.default_rng(11)
    rng_alt = np.random.default_rng(11)
    rng_pb = np.random.default_rng(11)
    shield = LeadShield({"enabled": True, "thickness_cm": 4.0, "z_cm": 15.0})

    hits_sea = sum(len(generate_environmental_noise(boxes, window_ns, env_cfg, rng_sea, 1.0, altitude_m=0.0)) for _ in range(n_trials))
    hits_alt = sum(len(generate_environmental_noise(boxes, window_ns, env_cfg, rng_alt, 1.0, altitude_m=4500.0)) for _ in range(n_trials))
    hits_pb = sum(len(generate_environmental_noise(boxes, window_ns, env_cfg, rng_pb, shield, altitude_m=4500.0)) for _ in range(n_trials))
    assert hits_alt > hits_sea
    assert hits_pb < hits_alt

    est = ModularExposureEstimator(panel_area_m2=1.0, n_panels=1)
    c_sea = est.estimate_counts(800.0, 180.0, density_g_cm3=2.65, altitude_m=0.0)
    c_alt = est.estimate_counts(800.0, 180.0, density_g_cm3=2.65, altitude_m=4500.0)
    assert c_alt["expected_muon_counts"] > c_sea["expected_muon_counts"]
    assert c_alt["altitude_m"] == 4500.0


def test_altitude_config_validation() -> None:
    cfg_bad_low = load_config(ROOT / "configs" / "default.yaml")
    cfg_bad_low["source"]["altitude_m"] = -10.0
    with pytest.raises(ValueError, match="altitude_m"):
        validate_config(cfg_bad_low)

    cfg_bad_high = load_config(ROOT / "configs" / "default.yaml")
    cfg_bad_high["source"]["altitude_m"] = 7000.0
    with pytest.raises(ValueError, match="altitude_m"):
        validate_config(cfg_bad_high)


def test_altitude_ui_helpers_presets_and_cli(tmp_path: Path) -> None:
    import json
    import plotly.graph_objects as go

    from muontoy.cli import main as cli_main
    from muontoy.ui_plots import (
        build_history_row,
        explain_summary_plain_language,
        get_presets,
        make_exposure_figure,
    )

    presets = get_presets()
    assert presets["laboratorio"]["config"]["source"]["altitude_m"] == 0.0
    for key in ("cotopaxi_ml_3d", "cotopaxi_tilt", "cotopaxi_base"):
        assert presets[key]["config"]["source"]["altitude_m"] == 4500.0

    fig = make_exposure_figure(800.0, 2.65, 0.15, 1, 6.0, altitude_m=4500.0)
    assert isinstance(fig, go.Figure)

    cfg = load_config(ROOT / "configs" / "default.yaml")
    cfg["source"]["altitude_m"] = 2850.0
    res = simulate(cfg, n_events=40, seed=7, show_progress=False)
    notes = explain_summary_plain_language(res["summary"], res["config"])
    assert 3 <= len(notes) <= 5
    assert "2,850 m s.n.m." in notes[0]

    row = build_history_row(
        {
            "run_id": 1,
            "timestamp": "12:00:00",
            "label": "Quito",
            "config": res["config"],
            "summary": res["summary"],
            "is_reference": False,
        }
    )
    assert row["Altitud [m]"] == 2850

    out_dir = tmp_path / "cli_alt"
    rc = cli_main(
        [
            "run",
            "--config",
            str(ROOT / "configs" / "default.yaml"),
            "--events",
            "40",
            "--seed",
            "7",
            "--altitude-m",
            "2850",
            "--no-plots",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    saved_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved_summary["altitude_m"] == 2850.0
    assert saved_summary["altitude_muon_factor"] > 1.2
