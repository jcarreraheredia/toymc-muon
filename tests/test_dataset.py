"""Pruebas del extractor de 16 features y generador de dataset multiclase."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from muontoy.cli import main as cli_main
from muontoy.config import load_config
from muontoy.dataset import generate_ml_dataset
from muontoy.features import FEATURE_NAMES, SUBTYPE_NAMES

ROOT = Path(__file__).resolve().parents[1]


def test_generate_ml_dataset_structure_and_finiteness(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "volcano_cotopaxi_ml.yaml")
    out_dir = tmp_path / "ds"
    bundle = generate_ml_dataset(
        cfg,
        n_events=300,
        signal_fraction=0.45,
        seed=99,
        output_dir=out_dir,
        show_progress=False,
    )

    assert len(FEATURE_NAMES) == 16
    assert bundle["X_train"].shape == (210, 16)
    assert bundle["X_val"].shape == (45, 16)
    assert bundle["X_test"].shape == (45, 16)
    for split in ("X_train", "X_val", "X_test"):
        assert np.all(np.isfinite(bundle[split]))

    all_sub = np.concatenate([bundle["subtype_train"], bundle["subtype_val"], bundle["subtype_test"]])
    assert set(int(v) for v in np.unique(all_sub)) == set(SUBTYPE_NAMES.keys())
    assert (out_dir / "dataset.npz").exists()
    assert (out_dir / "metadata.json").exists()
    assert (out_dir / "sample_preview.csv").exists()


def test_cli_dataset_subcommand(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_ds"
    rc = cli_main([
        "dataset",
        "--config", str(ROOT / "configs" / "volcano_cotopaxi_ml.yaml"),
        "--events", "150",
        "--seed", "7",
        "--out", str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "dataset.npz").exists()
