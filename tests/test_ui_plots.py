"""Tests para la capa de visualización Plotly y presets de la app Streamlit."""

from __future__ import annotations

import json

import plotly.graph_objects as go

from muontoy.simulate import simulate
from muontoy.ui_plots import (
    explain_summary_plain_language,
    get_presets,
    list_saved_runs,
    make_angular_res_figure,
    make_detector_3d_figure,
    make_edep_figure,
    make_energy_vs_pe_figure,
    make_exposure_figure,
    make_gravimetry_figure,
    make_hit_map_figure,
    make_pe_figure,
    make_scan_figure,
    make_theta_figure,
    make_tilt_opacity_figure,
    make_tof_figure,
)


def test_presets_simulate_without_error():
    presets = get_presets()
    assert set(presets.keys()) == {
        "laboratorio",
        "cotopaxi_tilt",
        "cotopaxi_base",
        "haz_calibracion",
        "tiles",
    }
    for key, preset in presets.items():
        assert preset["label"]
        assert preset["description"]
        res = simulate(preset["config"], n_events=30, seed=42, show_progress=False)
        assert res["summary"]["n_events"] == 30, f"Preset {key} failed event count"


def test_diagnostic_and_3d_figures():
    presets = get_presets()
    cfg = presets["laboratorio"]["config"]
    res = simulate(cfg, n_events=60, seed=123, show_progress=False)

    fig_geom = make_detector_3d_figure(res["boxes"], res["config"])
    assert isinstance(fig_geom, go.Figure)
    assert len(fig_geom.data) > 0

    triggered = [e for e in res["events"] if e.triggered]
    sample_event = triggered[0] if triggered else res["events"][0]
    sample_hits = [h for h in res["hits"] if h.event_id == sample_event.event_id]
    fig_evt = make_detector_3d_figure(res["boxes"], res["config"], event=sample_event, event_hits=sample_hits)
    assert isinstance(fig_evt, go.Figure)
    assert len(fig_evt.data) > len(fig_geom.data)

    for fig in [
        make_edep_figure(res["events"]),
        make_pe_figure(res["events"]),
        make_energy_vs_pe_figure(res["events"]),
        make_theta_figure(res["events"], res["config"]),
        make_hit_map_figure(res["hits"], res["boxes"]),
        make_angular_res_figure(res["events"]),
    ]:
        assert isinstance(fig, go.Figure)

    notes = explain_summary_plain_language(res["summary"], res["config"])
    assert isinstance(notes, list)
    assert 3 <= len(notes) <= 5


def test_volcano_planner_and_scan_figures():
    for fig in [
        make_tilt_opacity_figure("cotopaxi", 2.65, 10.0),
        make_tof_figure(60.0, 300.0),
        make_exposure_figure(800.0, 2.65, 0.15, 1, 6.0),
        make_gravimetry_figure(-0.4, 500.0, 1200.0),
    ]:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1

    fake_scan = {
        "param_name": "layer_gap",
        "results": [
            {"param_value": 5.0, "weighted_rate_hz": 1.5, "rate_uncertainty_hz": 0.1, "mean_angular_resolution_deg": 12.0},
            {"param_value": 20.0, "weighted_rate_hz": 0.6, "rate_uncertainty_hz": 0.05, "mean_angular_resolution_deg": 3.5},
        ],
    }
    fig_scan = make_scan_figure(fake_scan)
    assert isinstance(fig_scan, go.Figure)
    assert len(fig_scan.data) == 2


def test_list_saved_runs(tmp_path):
    assert list_saved_runs(tmp_path) == []
    run_dir = tmp_path / "demo_run"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(json.dumps({"n_events": 10}), encoding="utf-8")
    runs = list_saved_runs(tmp_path)
    assert len(runs) == 1
    assert runs[0]["name"] == "demo_run"
    assert runs[0]["summary"]["n_events"] == 10
