"""Pruebas de preparacion para despliegue en Streamlit Community Cloud (Bloque 6)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import torch

from muontoy.features import FEATURE_NAMES
from muontoy.ml import MLMuonFilter

ROOT = Path(__file__).resolve().parents[1]


def test_requirements_uses_cpu_pytorch_index_and_upper_bounds() -> None:
    req_path = ROOT / "requirements.txt"
    assert req_path.exists()
    lines = [
        ln.strip()
        for ln in req_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert lines[0] == "--extra-index-url https://download.pytorch.org/whl/cpu"

    pkg_lines = [ln for ln in lines if not ln.startswith("-")]
    assert pkg_lines
    torch_lines = [ln for ln in pkg_lines if ln.lower().startswith("torch")]
    assert torch_lines and "<3.0" in torch_lines[0]
    for ln in pkg_lines:
        assert "<" in ln, f"Missing upper bound in requirement: {ln}"


def test_streamlit_config_toml_cloud_ready() -> None:
    cfg_path = ROOT / ".streamlit" / "config.toml"
    assert cfg_path.exists()
    data = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert data.get("browser", {}).get("gatherUsageStats") is False
    server = data.get("server", {})
    assert int(server.get("maxUploadSize", 999)) <= 15
    assert server.get("enableXsrfProtection") is True
    assert "port" not in server
    assert "headless" not in server


def test_cloud_required_assets_exist_and_lightweight() -> None:
    required = [
        ROOT / "app.py",
        ROOT / "models" / "muon_dnn_volcano.pt",
        ROOT / "models" / "muon_dnn_volcano.pt2",
        ROOT / "models" / "ml_evaluation_report.json",
        ROOT / "models" / "ml_robustness_report.json",
        ROOT / "docs" / "arquitectura_ml_muontoy.png",
        ROOT / "docs" / "DEPLOY_CLOUD_ES.md",
        ROOT / "configs" / "default.yaml",
        ROOT / "configs" / "triangular_bars.yaml",
        ROOT / "configs" / "tubes.yaml",
        ROOT / "configs" / "pyramids.yaml",
        ROOT / "configs" / "hexagons.yaml",
        ROOT / "configs" / "tiles.yaml",
    ]
    for p in required:
        assert p.exists(), f"Missing cloud-required asset: {p}"

    models_dir = ROOT / "models"
    total_mb = sum(p.stat().st_size for p in models_dir.iterdir() if p.is_file()) / (1024.0 * 1024.0)
    assert total_mb < 2.0, f"models/ too large for lightweight cloud deploy: {total_mb:.2f} MB"


def test_cpu_only_inference_without_cuda() -> None:
    ckpt_path = ROOT / "models" / "muon_dnn_volcano.pt"
    pt2_path = ROOT / "models" / "muon_dnn_volcano.pt2"
    ml_filter = MLMuonFilter({"enabled": True, "model_path": str(ckpt_path), "device": "cpu"})
    assert ml_filter.loaded_model_kind == "residual_dnn"

    exported = torch.export.load(str(pt2_path)).module()
    rng = np.random.default_rng(101)
    samples = np.abs(rng.normal(loc=4.5, scale=2.0, size=(8, len(FEATURE_NAMES)))).astype(np.float32)
    samples[:, FEATURE_NAMES.index("n_fired_layers")] = 3.0

    with torch.no_grad():
        exp_probs = exported(torch.from_numpy(samples)).numpy()
    py_probs = np.array([ml_filter.predict_muon_probability(row) for row in samples], dtype=np.float32)

    assert np.all((exp_probs >= 0.0) & (exp_probs <= 1.0))
    assert float(np.max(np.abs(exp_probs - py_probs))) < 1e-4
