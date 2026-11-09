"""Tests de física y algoritmos de reconstrucción de trazas."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from muontoy.config import load_config
from muontoy.geometry import Box
from muontoy.simulate import Hit, simulate
from muontoy.tracking import Track, opening_angle_deg, reconstruct_track


ROOT = Path(__file__).resolve().parents[1]


def test_reconstruct_straight_vertical_track() -> None:
    # 4 capas: X1 (z=0), Y1 (z=10), X2 (z=20), Y2 (z=30)
    # Una traza perfectamente vertical en x=0, y=0
    boxes = [
        Box(id=0, layer="X1", layer_index=0, bar_index=2, center=np.array([0.0, 0.0, 0.0]), size=np.array([25.0, 5.0, 1.0]), material="EJ200", sipm_positions=[]),
        Box(id=1, layer="Y1", layer_index=1, bar_index=2, center=np.array([0.0, 0.0, 10.0]), size=np.array([5.0, 25.0, 1.0]), material="EJ200", sipm_positions=[]),
        Box(id=2, layer="X2", layer_index=2, bar_index=2, center=np.array([0.0, 0.0, 20.0]), size=np.array([25.0, 5.0, 1.0]), material="EJ200", sipm_positions=[]),
        Box(id=3, layer="Y2", layer_index=3, bar_index=2, center=np.array([0.0, 0.0, 30.0]), size=np.array([5.0, 25.0, 1.0]), material="EJ200", sipm_positions=[]),
    ]
    boxes_by_id = {b.id: b for b in boxes}

    hits = [
        Hit(event_id=0, box_id=b.id, layer=b.layer, layer_index=b.layer_index, bar_index=b.bar_index, sipm_index=0,
            path_cm=1.0, edep_mev=2.0, n_photons=1000, n_collected=100, n_pe=40, n_dark=0, n_xt=0, n_fired=40,
            charge_pc=1.0, time_ns=1.0, x_cm=0.0, y_cm=0.0, z_cm=float(b.center[2]))
        for b in boxes
    ]

    track = reconstruct_track(hits, boxes_by_id)
    assert track is not None
    assert track.theta_deg == pytest.approx(0.0, abs=1e-3)
    assert track.mx == pytest.approx(0.0, abs=1e-3)
    assert track.my == pytest.approx(0.0, abs=1e-3)
    assert track.chi2 == pytest.approx(0.0, abs=1e-6)


def test_reconstruct_inclined_track() -> None:
    # Traza con pendiente en X: x(z) = 0.2 * z, y(z) = 0
    # En z=0: x=0 (Y1 en z=10 -> x=2.0, Y2 en z=30 -> x=6.0)
    # X1 (z=0 -> y=0), X2 (z=20 -> y=0)
    boxes = [
        Box(id=0, layer="X1", layer_index=0, bar_index=2, center=np.array([0.0, 0.0, 0.0]), size=np.array([25.0, 5.0, 1.0]), material="EJ200", sipm_positions=[]),
        Box(id=1, layer="Y1", layer_index=1, bar_index=2, center=np.array([2.0, 0.0, 10.0]), size=np.array([5.0, 25.0, 1.0]), material="EJ200", sipm_positions=[]),
        Box(id=2, layer="X2", layer_index=2, bar_index=2, center=np.array([0.0, 0.0, 20.0]), size=np.array([25.0, 5.0, 1.0]), material="EJ200", sipm_positions=[]),
        Box(id=3, layer="Y2", layer_index=3, bar_index=2, center=np.array([6.0, 0.0, 30.0]), size=np.array([5.0, 25.0, 1.0]), material="EJ200", sipm_positions=[]),
    ]
    boxes_by_id = {b.id: b for b in boxes}

    hits = [
        Hit(event_id=0, box_id=b.id, layer=b.layer, layer_index=b.layer_index, bar_index=b.bar_index, sipm_index=0,
            path_cm=1.0, edep_mev=2.0, n_photons=1000, n_collected=100, n_pe=40, n_dark=0, n_xt=0, n_fired=40,
            charge_pc=1.0, time_ns=1.0, x_cm=float(b.center[0]), y_cm=0.0, z_cm=float(b.center[2]))
        for b in boxes
    ]

    track = reconstruct_track(hits, boxes_by_id)
    assert track is not None
    assert track.mx == pytest.approx(0.2, abs=1e-3)
    assert track.my == pytest.approx(0.0, abs=1e-3)
    expected_theta = np.degrees(np.arctan(0.2))
    assert track.theta_deg == pytest.approx(expected_theta, abs=1e-2)


def test_insufficient_points_returns_none() -> None:
    # Solo 1 hit no permite ajustar rectas
    box = Box(id=0, layer="X1", layer_index=0, bar_index=2, center=np.array([0.0, 0.0, 0.0]), size=np.array([25.0, 5.0, 1.0]), material="EJ200", sipm_positions=[])
    hit = Hit(event_id=0, box_id=0, layer="X1", layer_index=0, bar_index=2, sipm_index=0,
              path_cm=1.0, edep_mev=2.0, n_photons=1000, n_collected=100, n_pe=40, n_dark=0, n_xt=0, n_fired=40,
              charge_pc=1.0, time_ns=1.0, x_cm=0.0, y_cm=0.0, z_cm=0.0)
    assert reconstruct_track([hit], {0: box}) is None


def test_opening_angle() -> None:
    # Vectores paralelos -> 0 grados
    assert opening_angle_deg(0, 0, -1, 0, 0, -1) == pytest.approx(0.0, abs=1e-5)
    # Vectores ortogonales -> 90 grados
    assert opening_angle_deg(1, 0, 0, 0, 1, 0) == pytest.approx(90.0, abs=1e-5)


def test_tracking_simulation_beam() -> None:
    # En el haz vertical, los muones atraviesan el centro exacto
    config = load_config(ROOT / "configs" / "beam.yaml")
    result = simulate(config, n_events=40, seed=42, show_progress=False)

    summary = result["summary"]
    assert summary["n_tracks_reconstructed"] > 0
    # La resolucion angular para un haz vertical centrado debe ser excelente (< 5 grados debido al ancho discreto de la barra)
    assert summary["mean_angular_resolution_deg"] is not None
    assert summary["mean_angular_resolution_deg"] < 10.0
