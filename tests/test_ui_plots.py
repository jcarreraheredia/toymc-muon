"""Tests para la capa de visualización Plotly y presets de la app Streamlit."""

from __future__ import annotations

import plotly.graph_objects as go
import pytest

from muontoy.ml import MLMuonFilter
from muontoy.simulate import simulate
from muontoy.ui_plots import (
    build_history_row,
    event_category_counts,
    explain_summary_plain_language,
    filter_events_by_category,
    get_presets,
    list_saved_runs,
    make_angular_res_figure,
    make_detector_3d_figure,
    make_edep_figure,
    make_energy_vs_pe_figure,
    make_exposure_figure,
    make_gravimetry_figure,
    make_hit_map_figure,
    make_ml_architecture_animation_figure,
    make_ml_feature_importance_figure,
    make_ml_per_geometry_figure,
    make_ml_roc_figure,
    make_ml_score_distribution_figure,
    make_ml_subtype_rejection_figure,
    make_multi_track_3d_figure,
    make_pe_figure,
    make_scan_figure,
    make_theta_figure,
    make_tilt_opacity_figure,
    make_tof_figure,
    make_volcano_opacity_map_figure,
    summarize_activated_scintillators,
)
from muontoy.volcano import ParametricVolcano3D


def test_presets_simulate_without_error():
    presets = get_presets()
    assert set(presets.keys()) == {
        "laboratorio",
        "cotopaxi_ml_3d",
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

    # 3D sin evento y con evento
    fig_geom = make_detector_3d_figure(res["boxes"], res["config"])
    assert isinstance(fig_geom, go.Figure)
    assert len(fig_geom.data) > 0

    triggered = [e for e in res["events"] if e.triggered]
    sample_event = triggered[0] if triggered else res["events"][0]
    sample_hits = [h for h in res["hits"] if h.event_id == sample_event.event_id]
    fig_evt = make_detector_3d_figure(res["boxes"], res["config"], event=sample_event, event_hits=sample_hits)
    assert isinstance(fig_evt, go.Figure)
    assert len(fig_evt.data) > len(fig_geom.data)

    # Figuras diagnósticas
    for fig in [
        make_edep_figure(res["events"]),
        make_pe_figure(res["events"]),
        make_energy_vs_pe_figure(res["events"]),
        make_theta_figure(res["events"], res["config"]),
        make_hit_map_figure(res["hits"], res["boxes"]),
        make_angular_res_figure(res["events"]),
    ]:
        assert isinstance(fig, go.Figure)

    # Explicación en lenguaje claro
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
    import json

    assert list_saved_runs(tmp_path) == []
    run_dir = tmp_path / "demo_run"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(json.dumps({"n_events": 10}), encoding="utf-8")
    runs = list_saved_runs(tmp_path)
    assert len(runs) == 1
    assert runs[0]["name"] == "demo_run"
    assert runs[0]["summary"]["n_events"] == 10


def test_cotopaxi_tilt_transmits_muons():
    presets = get_presets()
    cfg = presets["cotopaxi_tilt"]["config"]
    assert cfg["source"]["e_max_gev"] > 1000.0
    res = simulate(cfg, n_events=150, seed=12345, show_progress=False)
    # Ya no debe morir el 100% de los muones por energía insuficiente
    assert res["summary"]["n_absorbed_in_volcano"] < 150
    assert any(e.n_hits > 0 for e in res["events"])


def test_event_filters_and_scintillator_summary():
    presets = get_presets()
    cfg = presets["laboratorio"]["config"]
    res = simulate(cfg, n_events=150, seed=12345, show_progress=False)
    events = res["events"]

    counts = event_category_counts(events)
    assert counts["todos"] == 150
    assert counts["con_senal"] >= counts["aceptados_ml"]
    assert len(filter_events_by_category(events, "rechazados_ml")) == counts["rechazados_ml"]
    assert len(filter_events_by_category(events, "con_senal")) == counts["con_senal"]

    # Agrupar hits con dos SiPMs en la misma barra no debe duplicar box_id
    ev_with_hits = next((e for e in events if e.n_hits > 0), None)
    assert ev_with_hits is not None
    ev_hits = [h for h in res["hits"] if h.event_id == ev_with_hits.event_id]
    scints = summarize_activated_scintillators(ev_hits)
    box_ids = [s["box_id"] for s in scints]
    assert len(box_ids) == len(set(box_ids))


def test_multi_track_3d_and_history_row():
    presets = get_presets()
    cfg = presets["laboratorio"]["config"]
    res = simulate(cfg, n_events=60, seed=123, show_progress=False)
    ev_id = next((e.event_id for e in res["events"] if e.n_hits > 0), res["events"][0].event_id)

    fig = make_multi_track_3d_figure(
        res["boxes"],
        res["config"],
        res["events"],
        res["hits"],
        max_tracks=20,
        highlighted_event_id=ev_id,
    )
    assert isinstance(fig, go.Figure)
    track_traces = [t for t in fig.data if getattr(t, "customdata", None) is not None]
    assert len(track_traces) >= 1
    assert any(t.customdata[0] == ev_id for t in track_traces)

    row = build_history_row(
        {
            "run_id": 1,
            "timestamp": "12:00:00",
            "label": "Laboratorio",
            "config": cfg,
            "summary": res["summary"],
            "is_reference": True,
        }
    )
    assert row["Ref"] == "Ref"
    assert row["ID"] == "#1"
    assert "Triggers" in row


def test_ml_filter_is_deterministic():
    import numpy as np

    feats = np.array([12.0, 3.0, 5.2, 0.3, 4.0, 20.0, 2.1], dtype=np.float32)
    m1 = MLMuonFilter({"enabled": True, "threshold": 0.5})
    m2 = MLMuonFilter({"enabled": True, "threshold": 0.5})
    assert m1.predict_muon_probability(feats) == pytest.approx(m2.predict_muon_probability(feats))


def test_volcano_3d_map_and_ml_evaluation_figures():
    model = ParametricVolcano3D.cotopaxi_3d()
    fig_map = make_volcano_opacity_map_figure(model, origin_m=[-4200.0, 0.0, 0.0], n_elev=8, n_azim=10)
    assert isinstance(fig_map, go.Figure)
    assert len(fig_map.data) == 1

    fake_report = {
        "models": {
            "residual_dnn": {
                "roc_auc": 0.99,
                "threshold": 0.5,
                "roc_curve": {"fpr": [0.0, 0.1, 1.0], "tpr": [0.0, 0.95, 1.0]},
                "subtype_rejection": {"soft_scattered_muon": 0.9, "backward_sky_muon": 0.99, "gamma_compton_em": 0.98, "accidental_sipm_noise": 0.99},
                "score_hist": {"bin_edges": [0.0, 0.5, 1.0], "signal_counts": [2, 50], "background_counts": [48, 3]},
            },
            "gbdt": {
                "roc_auc": 0.98,
                "roc_curve": {"fpr": [0.0, 0.15, 1.0], "tpr": [0.0, 0.92, 1.0]},
                "subtype_rejection": {"soft_scattered_muon": 0.88, "backward_sky_muon": 0.98, "gamma_compton_em": 0.97, "accidental_sipm_noise": 0.99},
            },
            "classical_cuts": {
                "roc_auc": 0.91,
                "roc_curve": {"fpr": [0.0, 0.3, 1.0], "tpr": [0.0, 0.85, 1.0]},
                "subtype_rejection": {"soft_scattered_muon": 0.70, "backward_sky_muon": 0.95, "gamma_compton_em": 0.82, "accidental_sipm_noise": 0.85},
            },
        },
        "feature_importance": {
            "integrated_gradients_norm": {"tof_signed_ns": 0.5, "chi2_3d": 0.3, "kink_angle_deg": 0.2},
            "permutation_auc_drop": {"tof_signed_ns": 0.12, "chi2_3d": 0.06, "kink_angle_deg": 0.04},
        },
    }
    for fig in [
        make_ml_roc_figure(fake_report),
        make_ml_subtype_rejection_figure(fake_report),
        make_ml_feature_importance_figure(fake_report),
        make_ml_score_distribution_figure(fake_report),
    ]:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 2


def test_ml_architecture_animation_and_per_geometry_figures():
    fake_trace = {
        "raw_features": [float(i) for i in range(16)],
        "zscore_features": [0.1 * i - 0.5 for i in range(16)],
        "proj_activations": [0.2 * i for i in range(12)],
        "res1_activations": [0.15 * i for i in range(12)],
        "res2_activations": [0.1 * i for i in range(12)],
        "res1_delta_norm": 1.25,
        "res2_delta_norm": 0.95,
        "logit": 2.1,
        "temperature": 1.1,
        "prob": 0.87,
        "subtype_name": "signal_volcano_muon",
        "geometry_name": "triangular_bars",
    }
    fake_report = {
        "feature_names": [f"f{i}" for i in range(16)],
        "architecture_spec": {"threshold": 0.5, "temperature": 1.1},
        "sample_traces": {"signal": fake_trace, "background": {**fake_trace, "logit": -2.4, "prob": 0.10, "subtype_name": "gamma_compton_em"}},
        "per_geometry_metrics": {
            "bars": {"residual_dnn": {"roc_auc": 0.97}, "gbdt": {"roc_auc": 0.96}, "classical_cuts": {"roc_auc": 0.74}},
            "triangular_bars": {"residual_dnn": {"roc_auc": 0.98}, "gbdt": {"roc_auc": 0.97}, "classical_cuts": {"roc_auc": 0.75}},
        },
        "logo_generalization": {"bars": {"roc_auc": 0.95}, "triangular_bars": {"roc_auc": 0.96}},
    }
    for kind in ("signal", "background"):
        fig_anim = make_ml_architecture_animation_figure(fake_report, kind)
        assert isinstance(fig_anim, go.Figure)
        assert len(fig_anim.frames) == 6
    fig_geo = make_ml_per_geometry_figure(fake_report)
    assert isinstance(fig_geo, go.Figure)
    assert len(fig_geo.data) == 4
