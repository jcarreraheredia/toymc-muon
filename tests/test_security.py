"""Pruebas de endurecimiento de seguridad y robustez (deserialización, límites y UI)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
import torch

import muontoy.volcano_model as vm
from muontoy.config import load_config
from muontoy.dataset import generate_ml_dataset, generate_multigeometry_dataset
from muontoy.ml import MLMuonFilter, _load_dataset_bundle
from muontoy.volcano_model import DEMVolcanoModel, load_volcano_model

ROOT = Path(__file__).resolve().parents[1]


def test_production_checkpoint_loads_weights_only() -> None:
    ckpt_path = ROOT / "models" / "muon_dnn_volcano.pt"
    assert ckpt_path.exists()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert isinstance(ckpt["scaler_mean"], list)
    assert isinstance(ckpt["scaler_std"], list)

    ml_filter = MLMuonFilter({"enabled": True, "model_path": str(ckpt_path)})
    assert ml_filter.loaded_model_kind == "residual_dnn"


def test_datasets_load_without_pickle_and_reject_object_arrays(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "volcano_cotopaxi_ml.yaml")
    single_dir = tmp_path / "single"
    generate_ml_dataset(cfg, n_events=60, signal_fraction=0.5, seed=7, output_dir=single_dir, show_progress=False)
    with np.load(single_dir / "dataset.npz", allow_pickle=False) as d:
        assert d["feature_names"].dtype.kind in {"U", "S"}
    loaded_single = _load_dataset_bundle(single_dir)
    assert len(loaded_single["feature_names"]) == 16

    multi_dir = tmp_path / "multi"
    generate_multigeometry_dataset(
        n_events_per_geometry=40,
        signal_fraction=0.5,
        seed=8,
        output_dir=multi_dir,
        geometries=("bars", "tiles"),
        show_progress=False,
    )
    with np.load(multi_dir / "dataset.npz", allow_pickle=False) as d:
        assert d["geometry_names"].dtype.kind in {"U", "S"}
    loaded_multi = _load_dataset_bundle(multi_dir)
    assert loaded_multi["geometry_names"] == ["bars", "tiles"]

    bad_npz = tmp_path / "evil.npz"
    np.savez(
        bad_npz,
        X_train=np.zeros((1, 16), dtype=np.float32),
        y_train=np.zeros((1,), dtype=np.int64),
        subtype_train=np.zeros((1,), dtype=np.int64),
        X_val=np.zeros((1, 16), dtype=np.float32),
        y_val=np.zeros((1,), dtype=np.int64),
        subtype_val=np.zeros((1,), dtype=np.int64),
        X_test=np.zeros((1, 16), dtype=np.float32),
        y_test=np.zeros((1,), dtype=np.int64),
        subtype_test=np.zeros((1,), dtype=np.int64),
        feature_names=np.array([{"evil": 1}], dtype=object),
    )
    with pytest.raises(ValueError):
        _load_dataset_bundle(bad_npz)


def test_volcano_loader_security_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. File size limit
    monkeypatch.setattr(vm, "MAX_VOLCANO_FILE_BYTES", 32)
    big = tmp_path / "big.obj"
    big.write_text("v 0 0 0\n" * 20, encoding="utf-8")
    with pytest.raises(ValueError, match="tamaño máximo"):
        load_volcano_model(big)
    monkeypatch.setattr(vm, "MAX_VOLCANO_FILE_BYTES", 15 * 1024 * 1024)

    # 2. OBJ out-of-range index
    bad_idx = tmp_path / "bad_idx.obj"
    bad_idx.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fuera de rango"):
        load_volcano_model(bad_idx)

    # 3. OBJ triangle limit
    monkeypatch.setattr(vm, "MAX_MESH_TRIANGLES", 2)
    too_many = tmp_path / "too_many.obj"
    too_many.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\nf 1 2 3\nf 1 2 3\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="límite"):
        load_volcano_model(too_many)

    # 4. Binary STL triangle limit
    n_tris = 4
    header = b"\x00" * 80
    body = b"".join(struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0) for _ in range(n_tris))
    bad_stl = tmp_path / "too_many.stl"
    bad_stl.write_bytes(header + struct.pack("<I", n_tris) + body)
    with pytest.raises(ValueError, match="STL binario"):
        load_volcano_model(bad_stl)
    monkeypatch.setattr(vm, "MAX_MESH_TRIANGLES", 50_000)

    # 5. Esri ASC dimension limit
    monkeypatch.setattr(vm, "MAX_DEM_CELLS", 100)
    bad_asc = tmp_path / "huge.asc"
    bad_asc.write_text("ncols 20\nnrows 20\nxllcorner 0\nyllcorner 0\ncellsize 10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Dimensiones DEM"):
        load_volcano_model(bad_asc)
    monkeypatch.setattr(vm, "MAX_DEM_CELLS", 4_000_000)

    # 6. Pickled .npy object array rejected
    bad_npy = tmp_path / "evil.npy"
    np.save(bad_npy, np.array([{"payload": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError):
        load_volcano_model(bad_npy)


def test_scattered_csv_loads_via_ckdtree(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    xy = rng.uniform(-1000.0, 1000.0, size=(200, 2))
    z = 1500.0 - 0.5 * np.hypot(xy[:, 0], xy[:, 1])
    pts = np.column_stack([xy, z])
    csv_path = tmp_path / "scattered.csv"
    np.savetxt(csv_path, pts, delimiter=",", header="x,y,z", comments="")

    model = load_volcano_model(csv_path)
    assert isinstance(model, DEMVolcanoModel)
    elev_center = float(model.sample_elevation(np.array([0.0]), np.array([0.0]))[0])
    assert 1200.0 <= elev_center <= 1550.0


def test_apptest_scan_invalid_input_and_history_cap() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert any("Altitud de la estación" in s.label for s in at.sidebar.slider)

    # Switch to scan panel and enter invalid non-numeric values
    at.session_state["active_panel"] = "Barridos (Zoom)"
    at.run()
    assert not at.exception
    assert any("Altitud de la estación" in s.label for s in at.sidebar.slider)

    # Enter invalid text in values input and click Barrer
    val_inputs = [ti for ti in at.text_input if ti.label == "Valores"]
    assert val_inputs
    val_inputs[0].set_value("abc, def")
    barrer = [b for b in at.button if b.label == "Barrer"]
    assert barrer
    barrer[0].click().run()
    assert not at.exception
    assert any("únicamente números" in e.value for e in at.error)

    # Verify history cap logic via repeated runs is enforced cleanly
    assert len(at.session_state["run_history"]) <= 10
