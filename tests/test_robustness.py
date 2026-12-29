"""Pruebas unitarias e integración para la evaluación de robustez en campo (domain shift)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from muontoy.cli import main as cli_main
from muontoy.config import load_config
from muontoy.robustness import (
    DEFAULT_FIELD_SCENARIOS,
    apply_field_perturbation,
    evaluate_model_under_domain_shift,
)
from muontoy.ui_plots import make_ml_robustness_figure

ROOT = Path(__file__).resolve().parents[1]


def test_apply_field_perturbation_bounds() -> None:
    base = load_config(ROOT / "configs" / "volcano_cotopaxi_ml.yaml")
    orig_temp = base["sipm"]["temperature_c"]
    orig_pde = base["sipm"]["pde"]

    p_cfg = apply_field_perturbation(
        base,
        {
            "key": "extreme",
            "temperature_c": 20.0,
            "dcr_scale": 5.0,
            "pde_scale": 0.01,
            "coupling_scale": 20.0,
            "environment": "fumarole_radon",
            "fast_output_ps": 10.0,
        },
    )
    # No muta la configuración base
    assert base["sipm"]["temperature_c"] == orig_temp
    assert base["sipm"]["pde"] == orig_pde
    # Límites físicos aplicados
    assert p_cfg["sipm"]["temperature_c"] == 20.0
    assert p_cfg["sipm"]["dcr_hz"] == base["sipm"]["dcr_hz"] * 5.0
    assert p_cfg["sipm"]["pde"] == 0.05
    assert p_cfg["light"]["coupling_efficiency"] == 0.95
    assert p_cfg["environmental_background"]["environment"] == "fumarole_radon"
    assert p_cfg["volcano_mode"]["fast_output_ps"] == 50.0


def test_domain_shift_evaluation_on_production_checkpoint(tmp_path: Path) -> None:
    keys = {"nominal_0c", "warm_15c", "combined_stress"}
    subset = [s for s in DEFAULT_FIELD_SCENARIOS if s["key"] in keys]
    out_file = tmp_path / "rob_test.json"

    rep = evaluate_model_under_domain_shift(
        model_path=ROOT / "models" / "muon_dnn_volcano.pt",
        scenarios=subset,
        n_events_per_scenario=120,
        seed=42,
        output_path=out_file,
    )
    assert out_file.exists()
    rs = rep["robustness_summary"]
    assert rs["nominal_auc"] > 0.85
    assert rs["status"] in {"ROBUSTO", "SENSIBLE", "DEGRADADO"}
    assert len(rep["scenarios"]) == 3

    stress = next(s for s in rep["scenarios"] if s["key"] == "combined_stress")
    assert stress["residual_dnn"]["roc_auc"] > stress["classical_cuts"]["roc_auc"]
    for s in rep["scenarios"]:
        assert np.isfinite(s["residual_dnn"]["roc_auc"])
        assert np.isfinite(s["delta_auc_vs_nominal"])


def test_robustness_figure_and_cli(tmp_path: Path) -> None:
    out_file = tmp_path / "rob_cli.json"
    rc = cli_main(
        [
            "robustness",
            "--events",
            "80",
            "--quick",
            "--seed",
            "17",
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    assert out_file.exists()
    rep = json.loads(out_file.read_text(encoding="utf-8"))
    assert "robustness_summary" in rep
    assert len(rep["scenarios"]) == 4

    fig = make_ml_robustness_figure(rep)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 4
