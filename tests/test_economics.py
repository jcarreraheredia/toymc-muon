"""Pruebas para el comparador verificable de costo vs. rendimiento (Bloque 5)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from muontoy.cli import main as cli_main
from muontoy.config import load_config
from muontoy.economics import (
    GEOMETRY_CONFIG_MAP,
    box_volume_cm3,
    compare_geometries_cost_performance,
    compute_detector_quantities,
    compute_pareto_frontier,
    estimate_detector_bom,
    get_profile_assumptions,
)
from muontoy.geometry import build_detector
from muontoy.ui_plots import make_cost_pareto_figure


def test_exact_solid_volumes_and_verifiable_bom() -> None:
    expected_sipm = {
        "bars": 40,
        "triangular_bars": 88,
        "tubes": 56,
        "pyramids": 36,
        "hexagons": 36,
        "tiles": 36,
    }
    assumptions = get_profile_assumptions("verifiable_only")
    assert assumptions.daq_usd_per_ch == 0.0
    assert assumptions.custom_machining_usd_per_piece == 0.0
    assert assumptions.fixed_field_usd == 0.0

    for gkey, yaml_path in GEOMETRY_CONFIG_MAP.items():
        cfg = load_config(yaml_path)
        boxes = build_detector(cfg)
        for b in boxes:
            vol = box_volume_cm3(b)
            assert vol > 0.0 and math.isfinite(vol)

        qty = compute_detector_quantities(cfg)
        assert qty["n_sipm"] == expected_sipm[gkey], f"Unexpected SiPM count for {gkey}"
        assert qty["scint_mass_kg"] > 0.0

        bom = estimate_detector_bom(cfg, assumptions=assumptions)
        assert bom["configurable_rfq_cost_usd"] == 0.0
        assert bom["total_cost_usd"] == bom["verifiable_cost_usd"]
        assert bom["verifiable_cost_usd"] > 0.0
        assert bom["cost_per_channel_usd"] > 0.0

    # Comprobar separacion clara entre extruido y colado
    tri_cfg = load_config(GEOMETRY_CONFIG_MAP["triangular_bars"])
    hex_cfg = load_config(GEOMETRY_CONFIG_MAP["hexagons"])
    assert estimate_detector_bom(tri_cfg, assumptions)["scint_process"] == "extruded"
    assert estimate_detector_bom(hex_cfg, assumptions)["scint_process"] == "cast"

    # Verificar frontera de Pareto basica
    sample = [
        {"cost": 100.0, "perf": 0.80},
        {"cost": 150.0, "perf": 0.90},
        {"cost": 160.0, "perf": 0.85},  # dominado por (150, 0.90)
    ]
    assert compute_pareto_frontier(sample, cost_key="cost", perf_key="perf", maximize_perf=True) == [
        True,
        True,
        False,
    ]


def test_compare_six_geometries_pareto_and_plot() -> None:
    comp = compare_geometries_cost_performance(
        assumptions=get_profile_assumptions("verifiable_only"),
        n_events=120,
        seed=42,
        include_lead=False,
    )
    rows = comp["rows"]
    assert len(rows) == 6
    assert any(r["pareto_ml"] for r in rows)
    assert any(r["pareto_efficiency"] for r in rows)
    assert all(r["total_cost_usd"] > 0.0 for r in rows)
    assert all(r["n_triggered"] > 0 for r in rows)

    fig = make_cost_pareto_figure(comp, y_metric="dnn_roc_auc")
    assert len(fig.data) >= 2


def test_cli_cost_compare(tmp_path: Path) -> None:
    out_file = tmp_path / "cost_cmp.json"
    rc = cli_main(
        [
            "cost-compare",
            "--profile",
            "verifiable_only",
            "--events",
            "80",
            "--seed",
            "7",
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(data["rows"]) == 6
    assert data["profile_key"] == "verifiable_only"
