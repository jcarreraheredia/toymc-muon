"""Pruebas para flujo continuo Guan-2015, volcán 3D heterogéneo y cargador multi-formato."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from muontoy.config import load_config
from muontoy.simulate import simulate
from muontoy.source import guan2015_differential_flux, modified_cos_theta_star, sample_guan2015_muons
from muontoy.volcano import (
    ParametricVolcano3D,
    load_volcano_model,
    propagate_muon_through_rock,
)

ROOT = Path(__file__).resolve().parents[1]


def test_guan2015_flux_physics() -> None:
    ct_vert = np.array([1.0])
    ct_horiz = np.array([0.05])

    assert float(modified_cos_theta_star(ct_horiz)[0]) > float(ct_horiz[0])
    f_low = float(guan2015_differential_flux(5.0, ct_vert)[0])
    f_high = float(guan2015_differential_flux(500.0, ct_vert)[0])
    assert f_low > f_high > 0.0

    # A muy alta energía (~2 TeV) los muones casi horizontales dominan (efecto secante)
    f_tev_vert = float(guan2015_differential_flux(2000.0, ct_vert)[0])
    f_tev_horiz = float(guan2015_differential_flux(2000.0, np.array([0.15]))[0])
    assert f_tev_horiz > f_tev_vert

    rng = np.random.default_rng(7)
    e, th, flux = sample_guan2015_muons(2000, 10.0, 2000.0, 60.0, 89.0, rng)
    assert e.shape == (2000,)
    assert th.shape == (2000,)
    assert np.all((e >= 10.0) & (e <= 2000.0))
    th_deg = np.degrees(th)
    assert np.all((th_deg >= 60.0) & (th_deg <= 89.0))
    assert flux > 0.0


def test_parametric_volcano_3d_conduit_vs_flank_and_sky() -> None:
    volc = ParametricVolcano3D.cotopaxi_3d()
    origin = np.array([-4500.0, 0.0, 0.0])

    # Rayo atravesando el conducto/cámara de baja densidad
    d_conduit = np.array([np.cos(np.radians(12.0)), 0.0, np.sin(np.radians(12.0))])
    res_conduit = volc.ray_opacity(origin, d_conduit)

    # Rayo lateral atravesando flanco andesítico sólido
    d_flank = np.array([
        np.cos(np.radians(12.0)) * np.cos(np.radians(18.0)),
        np.cos(np.radians(12.0)) * np.sin(np.radians(18.0)),
        np.sin(np.radians(12.0)),
    ])
    res_flank = volc.ray_opacity(origin, d_flank)

    # Rayo por encima de la cumbre -> cielo abierto
    d_sky = np.array([np.cos(np.radians(55.0)), 0.0, np.sin(np.radians(55.0))])
    res_sky = volc.ray_opacity(origin, d_sky)

    assert res_conduit["path_length_m"] > 0.0
    assert res_conduit["mean_density_g_cm3"] < res_flank["mean_density_g_cm3"]
    assert res_sky["path_length_m"] == 0.0
    assert res_sky["opacity_mwe"] == 0.0


def test_propagate_muon_through_rock() -> None:
    rng = np.random.default_rng(123)
    # 1000 m de roca a 2.65 g/cm³ -> X = 265,000 g/cm² -> E_min ~ 990 GeV
    e_out_low, abs_low, _ = propagate_muon_through_rock(200.0, 265_000.0, rng, stochastic=False)
    assert abs_low is True
    assert e_out_low == 0.0

    e_out_high, abs_high, sigma_rad = propagate_muon_through_rock(3000.0, 265_000.0, rng, stochastic=False)
    assert abs_high is False
    assert 0.0 < e_out_high < 3000.0
    assert sigma_rad > 0.0


def _write_unit_cube_obj(path: Path, half: float = 500.0, z_max: float = 1000.0) -> None:
    verts = [
        (-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0),
        (-half, -half, z_max), (half, -half, z_max), (half, half, z_max), (-half, half, z_max),
    ]
    faces = [
        (1, 2, 3), (1, 3, 4),
        (5, 6, 7), (5, 7, 8),
        (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6),
        (3, 4, 8), (3, 8, 7),
        (4, 1, 5), (4, 5, 8),
    ]
    lines = [f"v {x} {y} {z}" for x, y, z in verts] + [f"f {a} {b} {c}" for a, b, c in faces]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_unit_cube_stl_binary(path: Path, half: float = 500.0, z_max: float = 1000.0) -> None:
    verts = np.array([
        [-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0],
        [-half, -half, z_max], [half, -half, z_max], [half, half, z_max], [-half, half, z_max],
    ], dtype=np.float32)
    tris = [
        (0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
    ]
    buf = bytearray(80)
    buf += struct.pack("<I", len(tris))
    for i0, i1, i2 in tris:
        buf += struct.pack("<3f", 0.0, 0.0, 0.0)
        for idx in (i0, i1, i2):
            buf += struct.pack("<3f", *verts[idx])
        buf += struct.pack("<H", 0)
    path.write_bytes(bytes(buf))


def test_load_volcano_multi_formats(tmp_path: Path) -> None:
    origin = np.array([-2000.0, 0.0, 500.0])
    direction = np.array([1.0, 0.0, 0.0])

    # 1. Esri ASCII Grid (.asc)
    asc = tmp_path / "cone.asc"
    grid = np.full((10, 10), 1000.0)
    lines = ["ncols 10", "nrows 10", "xllcorner -500", "yllcorner -500", "cellsize 100", "NODATA_value -9999"]
    for row in grid:
        lines.append(" ".join(str(v) for v in row))
    asc.write_text("\n".join(lines), encoding="utf-8")
    m_asc = load_volcano_model(asc, base_z_m=0.0)
    assert m_asc.ray_opacity(origin, direction)["path_length_m"] > 800.0

    # 2. CSV XYZ (.csv)
    csv_p = tmp_path / "cone.csv"
    xs = np.linspace(-500.0, 500.0, 6)
    ys = np.linspace(-500.0, 500.0, 6)
    rows = ["x,y,z"]
    for y in ys:
        for x in xs:
            rows.append(f"{x},{y},1000.0")
    csv_p.write_text("\n".join(rows), encoding="utf-8")
    assert load_volcano_model(csv_p, base_z_m=0.0).ray_opacity(origin, direction)["path_length_m"] > 800.0

    # 3. NPZ DEM & NPZ Voxel 3D
    npz_dem = tmp_path / "dem.npz"
    np.savez(npz_dem, x_m=xs, y_m=ys, elevation_m=np.full((6, 6), 1000.0))
    assert load_volcano_model(npz_dem, base_z_m=0.0).ray_opacity(origin, direction)["path_length_m"] > 800.0

    npz_vox = tmp_path / "vox.npz"
    vox = np.full((10, 10, 10), 2.5)
    np.savez(npz_vox, density_g_cm3=vox, x_bounds_m=[-500, 500], y_bounds_m=[-500, 500], z_bounds_m=[0, 1000])
    res_vox = load_volcano_model(npz_vox).ray_opacity(origin, direction)
    assert res_vox["path_length_m"] == pytest.approx(1000.0, rel=0.05)
    assert res_vox["mean_density_g_cm3"] == pytest.approx(2.5, rel=0.05)

    # 4. GeoTIFF / TIFF via PIL
    tif_p = tmp_path / "dem.tif"
    Image.fromarray(np.full((12, 12), 1000.0, dtype=np.float32)).save(tif_p)
    assert load_volcano_model(tif_p, extent_m=1000.0, base_z_m=0.0).ray_opacity(origin, direction)["path_length_m"] > 800.0

    # 5. Wavefront OBJ & Binary STL
    obj_p = tmp_path / "cube.obj"
    _write_unit_cube_obj(obj_p)
    res_obj = load_volcano_model(obj_p).ray_opacity(origin, direction)
    assert res_obj["path_length_m"] == pytest.approx(1000.0, abs=1.0)

    stl_p = tmp_path / "cube.stl"
    _write_unit_cube_stl_binary(stl_p)
    res_stl = load_volcano_model(stl_p).ray_opacity(origin, direction)
    assert res_stl["path_length_m"] == pytest.approx(1000.0, abs=1.0)


def test_simulate_volcano_cotopaxi_ml_config() -> None:
    cfg = load_config(ROOT / "configs" / "volcano_cotopaxi_ml.yaml")
    res = simulate(cfg, n_events=300, seed=42, show_progress=False)
    s = res["summary"]
    assert s["geometry_kind"] == "triangular_bars"
    assert s["flux_model"] == "guan2015"
    assert s["volcano_model_type"] == "parametric_3d"
    assert s["lead_n_plates"] == 3
    assert s["volcano_e_min_gev"] < 5000.0
    assert s["n_absorbed_in_volcano"] > 0
    assert s["n_cross_all_layers"] > 0
    assert s["n_triggered"] > 0
    assert s["mean_angular_resolution_deg"] is not None
    assert s["mean_angular_resolution_deg"] < 20.0
