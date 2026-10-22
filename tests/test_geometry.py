"""Tests de geometría: intersección rayo-caja y construcción del detector."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from muontoy.config import load_config
from muontoy.geometry import Box, build_detector, detector_bounds, ray_box_intersection


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "default.yaml"


def make_box() -> Box:
    return Box(
        id=0,
        layer="L0",
        layer_index=0,
        bar_index=0,
        center=np.zeros(3),
        size=np.array([10.0, 10.0, 10.0]),
        material="EJ200",
        sipm_positions=[],
    )


def test_ray_through_box() -> None:
    box = make_box()
    result = ray_box_intersection(
        np.array([0.0, 0.0, -20.0]),
        np.array([0.0, 0.0, 1.0]),
        box,
    )
    assert result is not None
    t_enter, t_exit = result
    assert t_enter == pytest.approx(15.0)
    assert t_exit == pytest.approx(25.0)


def test_ray_starts_inside_box() -> None:
    box = make_box()
    result = ray_box_intersection(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        box,
    )
    assert result is not None
    t_enter, t_exit = result
    assert t_enter == pytest.approx(0.0)
    assert t_exit == pytest.approx(5.0)


def test_ray_misses_box() -> None:
    box = make_box()
    result = ray_box_intersection(
        np.array([20.0, 0.0, -20.0]),
        np.array([0.0, 0.0, 1.0]),
        box,
    )
    assert result is None


def test_ray_parallel_outside_box() -> None:
    box = make_box()
    result = ray_box_intersection(
        np.array([20.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        box,
    )
    assert result is None


def test_build_default_detector() -> None:
    config = load_config(CONFIG_PATH)
    boxes = build_detector(config)

    assert len(boxes) == 20  # 4 capas x 5 barras
    assert sum(len(box.sipm_positions) for box in boxes) == 40
    assert all(len(box.sipm_positions) == 2 for box in boxes)

    bounds = detector_bounds(boxes)
    assert bounds["zmin"] == pytest.approx(-0.5)
    assert bounds["zmax"] == pytest.approx(30.5)
    assert bounds["xmin"] == pytest.approx(-12.9)
    assert bounds["xmax"] == pytest.approx(12.9)


def test_single_ended_sipm() -> None:
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["detector"]["layers"][0]["sipm_ends"] = "positive"

    boxes = build_detector(config)
    first_layer = [box for box in boxes if box.layer_index == 0]

    assert len(first_layer) == 5
    assert all(len(box.sipm_positions) == 1 for box in first_layer)
    assert first_layer[0].sipm_positions[0][0] > first_layer[0].center[0]


def test_tiles_layout() -> None:
    config = load_config(ROOT / "configs" / "tiles.yaml")
    boxes = build_detector(config)

    assert len(boxes) == 36  # 4 capas x 9 tiles
    assert all(len(box.sipm_positions) == 1 for box in boxes)
