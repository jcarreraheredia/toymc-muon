"""Tests geométricos y físicos para las 6 formas de centelladores y el pivote en plomo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from muontoy.config import load_config
from muontoy.geometry import Box, build_detector, element_volume_cm3, ray_element_path
from muontoy.simulate import simulate
from muontoy.tracking import reconstruct_track

ROOT = Path(__file__).resolve().parents[1]


def test_triangular_bar_intersection_and_volume() -> None:
    tri = Box(
        id=0,
        layer="X1",
        layer_index=0,
        bar_index=0,
        center=np.zeros(3),
        size=np.array([20.0, 4.0, 2.0]),
        material="EJ200",
        shape="triangular_bar",
        params={"axis": "x", "width_cm": 4.0, "thickness_cm": 2.0, "length_cm": 20.0, "orientation": 1},
    )
    # Rayo vertical exacto por el vértice/centro -> longitud = altura completa (2.0 cm)
    hit = ray_element_path(np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -1.0]), tri)
    assert hit is not None
    assert hit[2] == pytest.approx(2.0, abs=1e-6)

    # Rayo vertical a mitad del ala (y = 1.0) -> altura = 1.0 cm
    hit_half = ray_element_path(np.array([0.0, 1.0, 10.0]), np.array([0.0, 0.0, -1.0]), tri)
    assert hit_half is not None
    assert hit_half[2] == pytest.approx(1.0, abs=1e-6)

    # Rayo en esquina vacía del rectángulo envolvente (y = 1.9, z = 0.8) -> None
    assert ray_element_path(np.array([-20.0, 1.9, 0.8]), np.array([1.0, 0.0, 0.0]), tri) is None
    assert element_volume_cm3(tri) == pytest.approx(0.5 * 4.0 * 2.0 * 20.0)


def test_tube_solid_and_hollow_intersection_and_volume() -> None:
    solid = Box(
        id=0,
        layer="X1",
        layer_index=0,
        bar_index=0,
        center=np.zeros(3),
        size=np.array([20.0, 4.0, 4.0]),
        material="EJ200",
        shape="tube",
        params={"axis": "x", "radius_cm": 2.0, "inner_radius_cm": 0.0, "length_cm": 20.0},
    )
    hit_s = ray_element_path(np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -1.0]), solid)
    assert hit_s is not None
    assert hit_s[2] == pytest.approx(4.0, abs=1e-6)
    assert element_volume_cm3(solid) == pytest.approx(np.pi * 4.0 * 20.0)

    hollow = Box(
        id=1,
        layer="X1",
        layer_index=0,
        bar_index=0,
        center=np.zeros(3),
        size=np.array([20.0, 4.0, 4.0]),
        material="EJ200",
        shape="tube",
        params={"axis": "x", "radius_cm": 2.0, "inner_radius_cm": 1.0, "length_cm": 20.0},
    )
    # Rayo vertical por el centro atraviesa dos paredes de 1.0 cm -> path = 2.0 cm
    hit_h = ray_element_path(np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -1.0]), hollow)
    assert hit_h is not None
    assert hit_h[2] == pytest.approx(2.0, abs=1e-6)
    assert element_volume_cm3(hollow) == pytest.approx(np.pi * (4.0 - 1.0) * 20.0)


def test_pyramid_frustum_intersection_and_volume() -> None:
    pyr = Box(
        id=0,
        layer="P1",
        layer_index=0,
        bar_index=0,
        center=np.zeros(3),
        size=np.array([8.0, 8.0, 4.0]),
        material="EJ200",
        shape="pyramid",
        params={"base_cm": 8.0, "top_cm": 2.0, "height_cm": 4.0, "orientation": 1},
    )
    hit = ray_element_path(np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -1.0]), pyr)
    assert hit is not None
    assert hit[2] == pytest.approx(4.0, abs=1e-6)
    # Rayo vertical en x=3.5, y=3.5 cruza solo el faldón inclinado cerca de la base: w(z)=2.5-0.75z=3.5 -> z=-4/3 hasta z=-2
    hit_skirt = ray_element_path(np.array([3.5, 3.5, 10.0]), np.array([0.0, 0.0, -1.0]), pyr)
    assert hit_skirt is not None
    assert hit_skirt[2] == pytest.approx(2.0 / 3.0, abs=1e-6)
    # Rayo horizontal en z=1.5 con y=2.0 queda fuera de la cara truncada (semiancho 1.375 cm)
    assert ray_element_path(np.array([-10.0, 2.0, 1.5]), np.array([1.0, 0.0, 0.0]), pyr) is None
    # Rayo horizontal en z=1.5 por el eje cruza exactamente 2.75 cm
    hit_h = ray_element_path(np.array([-10.0, 0.0, 1.5]), np.array([1.0, 0.0, 0.0]), pyr)
    assert hit_h is not None
    assert hit_h[2] == pytest.approx(2.75, abs=1e-6)
    assert element_volume_cm3(pyr) == pytest.approx((4.0 / 3.0) * (64.0 + 16.0 + 4.0))


def test_hexagon_intersection_and_volume() -> None:
    hx = Box(
        id=0,
        layer="H1",
        layer_index=0,
        bar_index=0,
        center=np.zeros(3),
        size=np.array([8.0, 8.0 * np.sqrt(3.0) / 2.0, 2.0]),
        material="EJ200",
        shape="hexagon",
        params={"radius_cm": 4.0, "thickness_cm": 2.0},
    )
    hit = ray_element_path(np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -1.0]), hx)
    assert hit is not None
    assert hit[2] == pytest.approx(2.0, abs=1e-6)
    # Esquina del bounding box fuera del hexágono
    assert ray_element_path(np.array([3.8, 3.3, 10.0]), np.array([0.0, 0.0, -1.0]), hx) is None
    assert element_volume_cm3(hx) == pytest.approx(1.5 * np.sqrt(3.0) * 16.0 * 2.0)


@pytest.mark.parametrize(
    "config_name",
    [
        "default.yaml",
        "tiles.yaml",
        "triangular_bars.yaml",
        "tubes.yaml",
        "pyramids.yaml",
        "hexagons.yaml",
    ],
)
def test_all_six_geometries_simulate(config_name: str) -> None:
    cfg = load_config(ROOT / "configs" / config_name)
    res = simulate(cfg, n_events=80, seed=42, show_progress=False)
    assert res["summary"]["n_events"] == 80
    assert res["summary"]["scintillator_volume_cm3"] > 0.0
    assert res["summary"]["n_boxes"] > 0


def test_lead_shield_bends_at_lead_plane_without_pivot() -> None:
    # Un muón vertical de baja energía atraviesa z=15 cm (plomo de 4 cm) y no debe
    # saltar abruptamente en las capas superiores antes del plomo.
    cfg = load_config(ROOT / "configs" / "beam.yaml")
    cfg["source"]["beam_energy_gev"] = 0.25
    cfg["lead_shield"] = {"enabled": True, "thickness_cm": 4.0, "z_cm": 15.0}
    res = simulate(cfg, n_events=25, seed=7, show_progress=False)
    for h in res["hits"]:
        if h.path_cm > 0 and h.z_cm > 15.0:
            # Capas por encima del plomo siguen perfectamente centradas
            assert abs(h.x_cm) < 1e-6
            assert abs(h.y_cm) < 1e-6


def test_tracking_weighted_centroid_triangular() -> None:
    cfg = load_config(ROOT / "configs" / "triangular_bars.yaml")
    boxes = build_detector(cfg)
    by_id = {b.id: b for b in boxes}
    # Encender dos barras triangulares adyacentes en cada capa con pesos distintos
    from muontoy.simulate import Hit

    hits = []
    for li in range(4):
        layer_boxes = [b for b in boxes if b.layer_index == li]
        b0, b1 = layer_boxes[4], layer_boxes[5]
        hits.append(Hit(0, b0.id, b0.layer, li, b0.bar_index, 0, 1.0, 1.0, 100, 10, 10, 0, 0, 100, 1.0, 1.0, float(b0.center[0]), float(b0.center[1]), float(b0.center[2])))
        hits.append(Hit(0, b1.id, b1.layer, li, b1.bar_index, 0, 1.0, 3.0, 300, 30, 30, 0, 0, 300, 1.0, 1.0, float(b1.center[0]), float(b1.center[1]), float(b1.center[2])))
    track = reconstruct_track(hits, by_id)
    assert track is not None
    assert track.n_points_x == 2
    assert track.n_points_y == 2
