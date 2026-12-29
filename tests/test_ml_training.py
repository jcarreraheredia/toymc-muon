"""Pruebas de entrenamiento real PyTorch Residual DNN, calibración, benchmarks e inferencia."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from muontoy.config import load_config
from muontoy.dataset import generate_ml_dataset
from muontoy.ml import (
    MLMuonFilter,
    MuonResidualDNN,
    calibrate_temperature,
    resolve_device,
    train_and_benchmark,
)
from muontoy.simulate import simulate

ROOT = Path(__file__).resolve().parents[1]


def test_resolve_device_and_residual_dnn() -> None:
    dev = resolve_device("auto")
    assert isinstance(dev, torch.device)
    net = MuonResidualDNN(input_dim=16, hidden_dim=32, n_blocks=2)
    net.eval()
    x = torch.randn(8, 16)
    out = net(x)
    assert out.shape == (8,)

    logits = np.array([-3.0, -1.5, 0.2, 1.8, 3.2])
    y = np.array([0, 0, 0, 1, 1])
    t = calibrate_temperature(logits, y)
    assert 0.05 <= t <= 20.0


def test_mini_train_and_benchmark_and_inference(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "volcano_cotopaxi_ml.yaml")
    bundle = generate_ml_dataset(cfg, n_events=600, signal_fraction=0.45, seed=123, show_progress=False)
    out_dir = tmp_path / "models"
    res = train_and_benchmark(bundle, output_dir=out_dir, device="auto", epochs=6, batch_size=64, seed=42)

    ckpt = out_dir / "muon_dnn_volcano.pt"
    rep_file = out_dir / "ml_evaluation_report.json"
    assert ckpt.exists()
    assert rep_file.exists()

    rep = json.loads(rep_file.read_text(encoding="utf-8"))
    for key in ("residual_dnn", "gbdt", "classical_cuts"):
        assert key in rep["models"]
        assert rep["models"][key]["roc_auc"] > 0.70
    assert "permutation_auc_drop" in rep["feature_importance"]
    assert "integrated_gradients_norm" in rep["feature_importance"]

    # Verificar que MLMuonFilter carga el checkpoint entrenado e infiere dentro de simulate()
    ml = MLMuonFilter({"enabled": True, "model_path": str(ckpt)})
    assert ml.loaded_model_kind == "residual_dnn"
    prob = ml.predict_muon_probability(bundle["X_test"][0])
    assert 0.0 <= prob <= 1.0

    cfg["ml_filter"]["enabled"] = True
    cfg["ml_filter"]["model_path"] = str(ckpt)
    sim_res = simulate(cfg, n_events=40, seed=11, show_progress=False)
    assert sim_res["summary"]["ml_model_loaded"] == "residual_dnn"
