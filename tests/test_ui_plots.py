"""Tests para presets, mallas 3D de 6 geometrías y ausencia de PyTorch."""

from __future__ import annotations

import json
import sys

import plotly.graph_objects as go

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
    make_hit_map_figure,
    make_multi_track_3d_figure,
    make_pe_figure,
    make_scan_figure,
    make_theta_figure,
    summarize_activated_scintillators,
)


def test_presets_simulate_and_render_3d():
    presets = get_presets()
    assert set(presets.keys()) == {
        "barras",
        "triangulos",
        "tubos",
        "piramides",
        "hexagonos",
        "tiles",
        "haz",
    }
    for key, preset in presets.items():
        assert preset["label"]
        assert preset["description"]
        res = simulate(preset["config"], n_events=30, seed=42, show_progress=False)
        assert res["summary"]["n_events"] == 30, f"Preset {key} failed"
        fig = make_detector_3d_figure(res["boxes"], res["config"])
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0


def test_diagnostic_multi_track_and_filters():
    cfg = get_presets()["triangulos"]["config"]
    res = simulate(cfg, n_events=80, seed=123, show_progress=False)

    counts = event_category_counts(res["events"])
    assert counts["todos"] == 80
    assert counts["con_senal"] >= counts["con_trigger"]
    assert len(filter_events_by_category(res["events"], "con_trigger")) == counts["con_trigger"]

    ev = next((e for e in res["events"] if e.n_hits > 0), res["events"][0])
    ev_hits = [h for h in res["hits"] if h.event_id == ev.event_id]
    scints = summarize_activated_scintillators(ev_hits)
    assert len([s["box_id"] for s in scints]) == len({s["box_id"] for s in scints})

    fig_multi = make_multi_track_3d_figure(res["boxes"], res["config"], res["events"], res["hits"], max_tracks=20, highlighted_event_id=ev.event_id)
    assert isinstance(fig_multi, go.Figure)
    assert any(getattr(t, "customdata", None) is not None and t.customdata[0] == ev.event_id for t in fig_multi.data)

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
    assert 3 <= len(notes) <= 5


def test_scan_figure_and_history_row():
    fake_scan = {
        "param_name": "layer_gap",
        "results": [
            {"param_value": 5.0, "weighted_rate_hz": 1.5, "rate_uncertainty_hz": 0.1, "mean_angular_resolution_deg": 12.0},
            {"param_value": 20.0, "weighted_rate_hz": 0.6, "rate_uncertainty_hz": 0.05, "mean_angular_resolution_deg": 3.5},
        ],
    }
    assert len(make_scan_figure(fake_scan).data) == 2

    cfg = get_presets()["hexagonos"]["config"]
    res = simulate(cfg, n_events=20, seed=1, show_progress=False)
    row = build_history_row({"run_id": 1, "timestamp": "12:00:00", "label": "Hex", "config": cfg, "summary": res["summary"], "is_reference": True})
    assert row["Ref"] == "Ref"
    assert row["Forma"] == "hexagons"
    assert row["Vol. [cm³]"] > 0


def test_list_saved_runs(tmp_path):
    assert list_saved_runs(tmp_path) == []
    d = tmp_path / "demo_run"
    d.mkdir()
    (d / "summary.json").write_text(json.dumps({"n_events": 10}), encoding="utf-8")
    runs = list_saved_runs(tmp_path)
    assert len(runs) == 1
    assert runs[0]["name"] == "demo_run"


def test_no_torch_dependency():
    assert "torch" not in sys.modules
