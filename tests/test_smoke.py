"""Test de humo: una simulación pequeña de principio a fin."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from muontoy.config import load_config
from muontoy.output import save_run
from muontoy.simulate import simulate


ROOT = Path(__file__).resolve().parents[1]


def test_smoke_default_config(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    result = simulate(config, n_events=300, seed=11, show_progress=False)

    assert len(result["events"]) == 300
    assert result["summary"]["n_boxes"] == 20
    assert result["summary"]["n_sipm"] == 40
    assert result["summary"]["n_events"] == 300
    assert result["summary"]["overall_efficiency_uncertainty"] is not None
    assert result["summary"]["overall_efficiency_uncertainty"] > 0.0
    assert result["summary"]["rate_uncertainty_hz"] is not None
    assert result["summary"]["rate_uncertainty_hz"] > 0.0

    output_dir = save_run(result, tmp_path / "run", make_plots=False)
    assert (output_dir / "events.npz").exists()
    assert (output_dir / "summary.json").exists()

    with np.load(output_dir / "events.npz") as data:
        assert "event_energy_gev" in data
        assert len(data["event_energy_gev"]) == 300
        assert "event_theta_reco_deg" in data
        assert "event_angular_error_deg" in data


def test_smoke_beam_config() -> None:
    config = load_config(ROOT / "configs" / "beam.yaml")
    result = simulate(config, n_events=50, seed=12, show_progress=False)

    assert len(result["events"]) == 50
    # Un haz vertical por el centro debe atravesar las cuatro capas.
    assert result["summary"]["n_cross_all_layers"] > 0
    assert result["summary"]["n_triggered"] > 0
