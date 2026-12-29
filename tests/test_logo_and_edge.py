"""Pruebas para observables invariantes, ensemble DNN+GBDT, LOGO y exportación edge torch.export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from muontoy.features import FEATURE_NAMES
from muontoy.ml import (
    INVARIANT_FEATURE_NAMES,
    MLMuonFilter,
    augment_invariant_features,
)

ROOT = Path(__file__).resolve().parents[1]


def test_augment_invariant_features_shapes_and_triangular_invariance() -> None:
    rng = np.random.default_rng(7)
    raw = np.abs(rng.normal(loc=5.0, scale=2.0, size=(12, len(FEATURE_NAMES)))).astype(np.float32)
    raw[:, FEATURE_NAMES.index("n_fired_layers")] = 4.0
    aug = augment_invariant_features(raw)
    assert aug.shape == (12, len(FEATURE_NAMES) + len(INVARIANT_FEATURE_NAMES))
    assert np.all(np.isfinite(aug))

    # Entrada 1D
    one = augment_invariant_features(raw[0])
    assert one.shape == (len(FEATURE_NAMES) + len(INVARIANT_FEATURE_NAMES),)

    # Invariancia de `mult_excess` ante un desplazamiento común (+1.0) en barras triangulares intercaladas
    shifted = raw.copy()
    shifted[:, FEATURE_NAMES.index("mean_layer_multiplicity")] += 1.0
    shifted[:, FEATURE_NAMES.index("max_layer_multiplicity")] += 1.0
    aug_shifted = augment_invariant_features(shifted)
    idx_mult_excess = len(FEATURE_NAMES) + INVARIANT_FEATURE_NAMES.index("mult_excess")
    assert np.allclose(aug[:, idx_mult_excess], aug_shifted[:, idx_mult_excess], atol=1e-6)


def test_torch_export_edge_parity_and_latency() -> None:
    pt2_path = ROOT / "models" / "muon_dnn_volcano.pt2"
    ckpt_path = ROOT / "models" / "muon_dnn_volcano.pt"
    assert pt2_path.exists()
    assert ckpt_path.exists()

    exported = torch.export.load(str(pt2_path)).module()
    ml_filter = MLMuonFilter({"enabled": True, "model_path": str(ckpt_path), "device": "cpu"})
    assert ml_filter.loaded_model_kind == "residual_dnn"

    rng = np.random.default_rng(2026)
    samples = np.abs(rng.normal(loc=4.0, scale=2.5, size=(16, len(FEATURE_NAMES)))).astype(np.float32)
    samples[:, FEATURE_NAMES.index("n_fired_layers")] = 3.0
    with torch.no_grad():
        exp_probs = exported(torch.from_numpy(samples)).numpy()
    py_probs = np.array([ml_filter.predict_muon_probability(row) for row in samples], dtype=np.float32)

    assert np.all((exp_probs >= 0.0) & (exp_probs <= 1.0))
    assert float(np.max(np.abs(exp_probs - py_probs))) < 1e-4


def test_ensemble_and_logo_report_structure() -> None:
    report_path = ROOT / "models" / "ml_evaluation_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert "ensemble_dnn_gbdt" in report["models"]
    assert report["models"]["ensemble_dnn_gbdt"]["roc_auc"] > 0.90
    assert "edge_export" in report
    edge = report["edge_export"]
    assert edge["export_format"] == "torch.export (.pt2)"
    assert edge["artifact_path"] == "muon_dnn_volcano.pt2"
    assert edge["artifact_size_kb"] > 10.0
    assert edge["cpu_single_us_per_event"] > 0.0
    assert edge["parity_max_abs_diff"] < 1e-4

    logo = report["logo_generalization"]
    assert len(logo) == 6
    for gname, vals in logo.items():
        assert 0.5 < vals["roc_auc"] <= 1.0, f"Invalid LOGO AUC for {gname}"
        assert "ensemble_roc_auc" in vals
        assert 0.5 < vals["ensemble_roc_auc"] <= 1.0
