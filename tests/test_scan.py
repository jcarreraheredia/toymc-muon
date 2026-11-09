"""Tests de barridos de geometría y parámetros de simulación."""

from __future__ import annotations

from pathlib import Path

import pytest

from muontoy.config import load_config
from muontoy.scan import run_scan

ROOT = Path(__file__).resolve().parents[1]


def test_scan_pitch(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    out_dir = tmp_path / "scan_out"
    scan_data = run_scan(
        config,
        param_name="pitch_cm",
        values=[5.0, 7.0],
        n_events=60,
        seed=10,
        output_dir=out_dir,
    )

    assert len(scan_data["results"]) == 2
    assert (out_dir / "scan_pitch_cm.json").exists()
    assert (out_dir / "scan_pitch_cm.png").exists()

    res0 = scan_data["results"][0]
    res1 = scan_data["results"][1]
    assert res0["param_value"] == 5.0
    assert res1["param_value"] == 7.0


def test_scan_unknown_param() -> None:
    config = load_config(ROOT / "configs" / "default.yaml")
    with pytest.raises(ValueError, match="Parámetro de barrido desconocido"):
        run_scan(config, param_name="parametro_inexistente", values=[1.0, 2.0], n_events=10)
