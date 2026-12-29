"""Modelos 3D heterogéneos de edificios volcánicos y cargador multi-formato.

Permite pasar desde un volcán paramétrico heterogéneo (basamento denso + edificio
andesítico + conducto/cámara de menor densidad) hasta modelos topográficos reales
(DEM) o volumétricos/malla 3D cargados desde disco:
- Esri ASCII Grid (`.asc`)
- CSV / XYZ (`.csv`, `.xyz`)
- NumPy (`.npz`, `.npy`) para DEM o volumen voxel 3D
- GeoTIFF (`.tif`, `.tiff`) vía rasterio / tifffile / Pillow
- Malla triangular 3D Wavefront OBJ (`.obj`) y STL ASCII/binario (`.stl`)
"""

from __future__ import annotations

import struct
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

SUPPORTED_VOLCANO_FORMATS = (".asc", ".csv", ".xyz", ".npz", ".npy", ".tif", ".tiff", ".obj", ".stl")

MAX_VOLCANO_FILE_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_DEM_CELLS = 4_000_000  # p. ej. 2000 x 2000
MAX_VOXEL_CELLS = 16_777_216  # 256^3
MAX_MESH_TRIANGLES = 50_000
MAX_CSV_POINTS = 500_000

A_ION_GEV_CM2_G = 2.1e-3
B_RAD_CM2_G = 4.0e-6


def _e_min_from_opacity_g_cm2(opacity_g_cm2: np.ndarray | float) -> np.ndarray | float:
    bx = B_RAD_CM2_G * np.asarray(opacity_g_cm2, dtype=float)
    out = np.where(
        bx <= 0.0,
        0.0,
        np.where(bx > 25.0, np.inf, (A_ION_GEV_CM2_G / B_RAD_CM2_G) * np.expm1(np.minimum(bx, 25.0))),
    )
    if np.ndim(opacity_g_cm2) == 0:
        return float(out)
    return out


def _ray_aabb_interval(
    origin: np.ndarray,
    direction: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> tuple[float, float] | None:
    """Intersección rayo-AABB (slab method); solo distancias t >= 0."""
    t_enter = 0.0
    t_exit = float("inf")
    for axis in range(3):
        o = float(origin[axis])
        d = float(direction[axis])
        lo = float(bmin[axis])
        hi = float(bmax[axis])
        if abs(d) < 1e-12:
            if o < lo or o > hi:
                return None
        else:
            t0 = (lo - o) / d
            t1 = (hi - o) / d
            if t0 > t1:
                t0, t1 = t1, t0
            t_enter = max(t_enter, t0)
            t_exit = min(t_exit, t1)
            if t_enter > t_exit:
                return None
    if t_exit <= t_enter + 1e-9:
        return None
    return float(t_enter), float(t_exit)


def _evaluate_density_zones(
    points_m: np.ndarray,
    basement_height_m: float,
    basement_density_g_cm3: float,
    edifice_density_g_cm3: float,
    conduit_radius_m: float,
    conduit_density_g_cm3: float,
    anomalies: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Asigna densidad [g/cm³] a un conjunto de puntos 3D (N, 3) dentro del volcán."""
    z = points_m[:, 2]
    r_xy = np.hypot(points_m[:, 0], points_m[:, 1])

    rho = np.where(z <= basement_height_m, basement_density_g_cm3, edifice_density_g_cm3).astype(float)
    if conduit_radius_m > 0.0:
        rho = np.where(r_xy <= conduit_radius_m, conduit_density_g_cm3, rho)

    if anomalies:
        for anom in anomalies:
            center = np.asarray(anom.get("center_m", [0.0, 0.0, 0.0]), dtype=float)
            radii = anom.get("radii_m", None)
            if radii is None:
                rad = float(anom.get("radius_m", 200.0))
                radii_arr = np.array([rad, rad, rad], dtype=float)
            else:
                radii_arr = np.asarray(radii, dtype=float)
            d_rel = (points_m - center) / np.maximum(radii_arr, 1.0)
            inside = np.sum(d_rel * d_rel, axis=1) <= 1.0
            rho = np.where(inside, float(anom.get("density_g_cm3", 1.8)), rho)

    return rho


class VolcanoModel(ABC):
    """Interfaz común para modelos volcánicos 3D heterogéneos."""

    model_type: str = "base"
    name: str = "volcano"

    @abstractmethod
    def ray_opacity(self, origin_m: np.ndarray, direction: np.ndarray) -> dict[str, float]:
        """Calcula opacidad a lo largo del rayo `origin_m + t * direction` (t >= 0)."""

    def opacity_map(
        self,
        origin_m: np.ndarray | list[float],
        elev_deg: np.ndarray,
        azim_deg: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Genera mapas 2D de espesor, opacidad [m.w.e.], densidad media y E_min [GeV].

        Convención: azim = 0° apunta a +X (desde el detector ubicado en x < 0 hacia el volcán).
        """
        orig = np.asarray(origin_m, dtype=float)
        elev_arr = np.asarray(elev_deg, dtype=float)
        azim_arr = np.asarray(azim_deg, dtype=float)
        n_el = len(elev_arr)
        n_az = len(azim_arr)

        path_grid = np.zeros((n_el, n_az), dtype=float)
        opac_g_grid = np.zeros((n_el, n_az), dtype=float)
        rho_grid = np.zeros((n_el, n_az), dtype=float)

        for i, el in enumerate(elev_arr):
            el_rad = np.radians(float(el))
            ce = np.cos(el_rad)
            se = np.sin(el_rad)
            for j, az in enumerate(azim_arr):
                az_rad = np.radians(float(az))
                d = np.array([ce * np.cos(az_rad), ce * np.sin(az_rad), se], dtype=float)
                res = self.ray_opacity(orig, d)
                path_grid[i, j] = res["path_length_m"]
                opac_g_grid[i, j] = res["opacity_g_cm2"]
                rho_grid[i, j] = res["mean_density_g_cm3"]

        return {
            "elev_deg": elev_arr,
            "azim_deg": azim_arr,
            "path_length_m": path_grid,
            "opacity_g_cm2": opac_g_grid,
            "opacity_mwe": opac_g_grid / 100.0,
            "mean_density_g_cm3": rho_grid,
            "e_min_gev": np.asarray(_e_min_from_opacity_g_cm2(opac_g_grid), dtype=float),
        }


class ParametricVolcano3D(VolcanoModel):
    """Volcán 3D paramétrico (cono truncado) con zonación interna de densidades."""

    model_type = "parametric_3d"

    def __init__(
        self,
        name: str = "cotopaxi_3d",
        crater_height_m: float = 2000.0,
        base_radius_m: float = 4000.0,
        crater_radius_m: float = 400.0,
        basement_height_m: float = 600.0,
        basement_density_g_cm3: float = 2.85,
        edifice_density_g_cm3: float = 2.50,
        conduit_radius_m: float = 220.0,
        conduit_density_g_cm3: float = 1.60,
        anomalies: list[dict[str, Any]] | None = None,
        n_steps: int = 80,
    ) -> None:
        self.name = str(name)
        self.crater_height_m = float(crater_height_m)
        self.base_radius_m = float(base_radius_m)
        self.crater_radius_m = float(crater_radius_m)
        self.basement_height_m = float(basement_height_m)
        self.basement_density_g_cm3 = float(basement_density_g_cm3)
        self.edifice_density_g_cm3 = float(edifice_density_g_cm3)
        self.conduit_radius_m = float(conduit_radius_m)
        self.conduit_density_g_cm3 = float(conduit_density_g_cm3)
        self.anomalies = list(anomalies) if anomalies else []
        self.n_steps = int(max(n_steps, 16))
        self._slope = (self.base_radius_m - self.crater_radius_m) / max(self.crater_height_m, 1.0)
        self._bmin = np.array([-self.base_radius_m, -self.base_radius_m, 0.0], dtype=float)
        self._bmax = np.array([self.base_radius_m, self.base_radius_m, self.crater_height_m], dtype=float)

    def radius_at_z(self, z_m: np.ndarray | float) -> np.ndarray:
        z = np.asarray(z_m, dtype=float)
        return self.base_radius_m - self._slope * z

    def is_inside(self, points_m: np.ndarray) -> np.ndarray:
        z = points_m[:, 2]
        r_xy = np.hypot(points_m[:, 0], points_m[:, 1])
        r_cone = self.radius_at_z(z)
        return (z >= 0.0) & (z <= self.crater_height_m) & (r_xy <= r_cone)

    def density_at(self, points_m: np.ndarray) -> np.ndarray:
        inside = self.is_inside(points_m)
        rho = _evaluate_density_zones(
            points_m,
            basement_height_m=self.basement_height_m,
            basement_density_g_cm3=self.basement_density_g_cm3,
            edifice_density_g_cm3=self.edifice_density_g_cm3,
            conduit_radius_m=self.conduit_radius_m,
            conduit_density_g_cm3=self.conduit_density_g_cm3,
            anomalies=self.anomalies,
        )
        return np.where(inside, rho, 0.0)

    def ray_opacity(self, origin_m: np.ndarray, direction: np.ndarray) -> dict[str, float]:
        orig = np.asarray(origin_m, dtype=float)
        d = np.asarray(direction, dtype=float)
        norm = float(np.linalg.norm(d))
        if norm <= 0.0:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}
        d = d / norm

        box_hit = _ray_aabb_interval(orig, d, self._bmin, self._bmax)
        if box_hit is None:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}

        t0, t1 = box_hit
        # Muestreo vectorizado dentro de la caja envolvente del cono
        edges = np.linspace(t0, t1, self.n_steps + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        dt = float(edges[1] - edges[0])
        pts = orig[None, :] + mids[:, None] * d[None, :]
        rho = self.density_at(pts)
        inside = rho > 0.0

        path_m = float(np.sum(inside) * dt)
        if path_m <= 0.0:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}

        # 1 m con densidad 1 g/cm³ = 100 g/cm²
        opacity_g_cm2 = float(np.sum(rho) * dt * 100.0)
        mean_rho = opacity_g_cm2 / (path_m * 100.0)
        return {
            "path_length_m": path_m,
            "opacity_g_cm2": opacity_g_cm2,
            "opacity_mwe": opacity_g_cm2 / 100.0,
            "mean_density_g_cm3": float(mean_rho),
        }

    @classmethod
    def cotopaxi_3d(cls, **overrides: Any) -> "ParametricVolcano3D":
        params: dict[str, Any] = {
            "name": "cotopaxi_3d",
            "crater_height_m": 2000.0,
            "base_radius_m": 4000.0,
            "crater_radius_m": 400.0,
            "basement_height_m": 600.0,
            "basement_density_g_cm3": 2.85,
            "edifice_density_g_cm3": 2.50,
            "conduit_radius_m": 260.0,
            "conduit_density_g_cm3": 1.55,
            "anomalies": [
                {"center_m": [0.0, 0.0, 950.0], "radii_m": [420.0, 420.0, 260.0], "density_g_cm3": 1.75}
            ],
        }
        params.update(overrides)
        return cls(**params)

    @classmethod
    def antisana_3d(cls, **overrides: Any) -> "ParametricVolcano3D":
        params: dict[str, Any] = {
            "name": "antisana_3d",
            "crater_height_m": 1800.0,
            "base_radius_m": 3800.0,
            "crater_radius_m": 500.0,
            "basement_height_m": 550.0,
            "basement_density_g_cm3": 2.80,
            "edifice_density_g_cm3": 2.55,
            "conduit_radius_m": 200.0,
            "conduit_density_g_cm3": 1.70,
            "anomalies": [],
        }
        params.update(overrides)
        return cls(**params)


class DEMVolcanoModel(VolcanoModel):
    """Volcán definido por un modelo digital de elevación (DEM) 2D `H(x, y)`."""

    model_type = "dem"

    def __init__(
        self,
        x_m: np.ndarray,
        y_m: np.ndarray,
        elevation_m: np.ndarray,
        name: str = "dem_volcano",
        base_z_m: float | None = None,
        basement_height_m: float = 600.0,
        basement_density_g_cm3: float = 2.85,
        edifice_density_g_cm3: float = 2.50,
        conduit_radius_m: float = 0.0,
        conduit_density_g_cm3: float = 1.60,
        density_grid: np.ndarray | None = None,
        n_steps: int = 96,
    ) -> None:
        self.name = str(name)
        self.x_m = np.asarray(x_m, dtype=float)
        self.y_m = np.asarray(y_m, dtype=float)
        self.elevation_m = np.asarray(elevation_m, dtype=float)
        if self.elevation_m.shape != (len(self.y_m), len(self.x_m)):
            raise ValueError(
                f"elevation_m debe tener forma (len(y), len(x)) = {(len(self.y_m), len(self.x_m))}; "
                f"recibí {self.elevation_m.shape}."
            )
        # Asegurar orden ascendente en x e y
        if self.x_m[0] > self.x_m[-1]:
            self.x_m = self.x_m[::-1]
            self.elevation_m = self.elevation_m[:, ::-1]
            if density_grid is not None:
                density_grid = density_grid[:, ::-1]
        if self.y_m[0] > self.y_m[-1]:
            self.y_m = self.y_m[::-1]
            self.elevation_m = self.elevation_m[::-1, :]
            if density_grid is not None:
                density_grid = density_grid[::-1, :]

        self.density_grid = np.asarray(density_grid, dtype=float) if density_grid is not None else None
        self.base_z_m = float(np.nanmin(self.elevation_m) if base_z_m is None else base_z_m)
        self.max_z_m = float(np.nanmax(self.elevation_m))
        self.basement_height_m = float(basement_height_m)
        self.basement_density_g_cm3 = float(basement_density_g_cm3)
        self.edifice_density_g_cm3 = float(edifice_density_g_cm3)
        self.conduit_radius_m = float(conduit_radius_m)
        self.conduit_density_g_cm3 = float(conduit_density_g_cm3)
        self.n_steps = int(max(n_steps, 16))
        self._bmin = np.array([float(self.x_m[0]), float(self.y_m[0]), self.base_z_m], dtype=float)
        self._bmax = np.array([float(self.x_m[-1]), float(self.y_m[-1]), self.max_z_m], dtype=float)

    def sample_elevation(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Interpolación bilineal vectorizada de `H(x, y)`."""
        nx = len(self.x_m)
        ny = len(self.y_m)
        fx = np.interp(xs, self.x_m, np.arange(nx, dtype=float))
        fy = np.interp(ys, self.y_m, np.arange(ny, dtype=float))

        ix0 = np.clip(np.floor(fx).astype(int), 0, nx - 2)
        iy0 = np.clip(np.floor(fy).astype(int), 0, ny - 2)
        wx = np.clip(fx - ix0, 0.0, 1.0)
        wy = np.clip(fy - iy0, 0.0, 1.0)

        h00 = self.elevation_m[iy0, ix0]
        h10 = self.elevation_m[iy0, ix0 + 1]
        h01 = self.elevation_m[iy0 + 1, ix0]
        h11 = self.elevation_m[iy0 + 1, ix0 + 1]
        return (1.0 - wy) * ((1.0 - wx) * h00 + wx * h10) + wy * ((1.0 - wx) * h01 + wx * h11)

    def ray_opacity(self, origin_m: np.ndarray, direction: np.ndarray) -> dict[str, float]:
        orig = np.asarray(origin_m, dtype=float)
        d = np.asarray(direction, dtype=float)
        norm = float(np.linalg.norm(d))
        if norm <= 0.0:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}
        d = d / norm

        box_hit = _ray_aabb_interval(orig, d, self._bmin, self._bmax)
        if box_hit is None:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}

        t0, t1 = box_hit
        edges = np.linspace(t0, t1, self.n_steps + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        dt = float(edges[1] - edges[0])
        pts = orig[None, :] + mids[:, None] * d[None, :]

        surf_z = self.sample_elevation(pts[:, 0], pts[:, 1])
        inside = (pts[:, 2] >= self.base_z_m) & (pts[:, 2] <= surf_z)
        if not np.any(inside):
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}

        if self.density_grid is not None:
            nx, ny = len(self.x_m), len(self.y_m)
            ix = np.clip(np.round(np.interp(pts[:, 0], self.x_m, np.arange(nx - 1))).astype(int), 0, nx - 1)
            iy = np.clip(np.round(np.interp(pts[:, 1], self.y_m, np.arange(ny - 1))).astype(int), 0, ny - 1)
            rho = np.where(inside, self.density_grid[iy, ix], 0.0)
        else:
            rho_raw = _evaluate_density_zones(
                pts,
                basement_height_m=self.base_z_m + self.basement_height_m,
                basement_density_g_cm3=self.basement_density_g_cm3,
                edifice_density_g_cm3=self.edifice_density_g_cm3,
                conduit_radius_m=self.conduit_radius_m,
                conduit_density_g_cm3=self.conduit_density_g_cm3,
            )
            rho = np.where(inside, rho_raw, 0.0)

        path_m = float(np.sum(inside) * dt)
        opacity_g_cm2 = float(np.sum(rho) * dt * 100.0)
        mean_rho = opacity_g_cm2 / (path_m * 100.0)
        return {
            "path_length_m": path_m,
            "opacity_g_cm2": opacity_g_cm2,
            "opacity_mwe": opacity_g_cm2 / 100.0,
            "mean_density_g_cm3": float(mean_rho),
        }


class VoxelVolcanoModel(VolcanoModel):
    """Volcán definido por un volumen 3D de densidades `density_g_cm3[nx, ny, nz]`."""

    model_type = "voxel_3d"

    def __init__(
        self,
        density_g_cm3: np.ndarray,
        x_bounds_m: tuple[float, float],
        y_bounds_m: tuple[float, float],
        z_bounds_m: tuple[float, float],
        name: str = "voxel_volcano",
        n_steps: int = 96,
    ) -> None:
        self.name = str(name)
        self.density = np.asarray(density_g_cm3, dtype=float)
        if self.density.ndim != 3:
            raise ValueError(f"density_g_cm3 debe ser 3D (nx, ny, nz); recibí forma {self.density.shape}.")
        self.x_bounds_m = (float(x_bounds_m[0]), float(x_bounds_m[1]))
        self.y_bounds_m = (float(y_bounds_m[0]), float(y_bounds_m[1]))
        self.z_bounds_m = (float(z_bounds_m[0]), float(z_bounds_m[1]))
        self._bmin = np.array([self.x_bounds_m[0], self.y_bounds_m[0], self.z_bounds_m[0]], dtype=float)
        self._bmax = np.array([self.x_bounds_m[1], self.y_bounds_m[1], self.z_bounds_m[1]], dtype=float)
        self._span = np.maximum(self._bmax - self._bmin, 1e-6)
        self.n_steps = int(max(n_steps, 16))

    def ray_opacity(self, origin_m: np.ndarray, direction: np.ndarray) -> dict[str, float]:
        orig = np.asarray(origin_m, dtype=float)
        d = np.asarray(direction, dtype=float)
        norm = float(np.linalg.norm(d))
        if norm <= 0.0:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}
        d = d / norm

        box_hit = _ray_aabb_interval(orig, d, self._bmin, self._bmax)
        if box_hit is None:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}

        t0, t1 = box_hit
        edges = np.linspace(t0, t1, self.n_steps + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        dt = float(edges[1] - edges[0])
        pts = orig[None, :] + mids[:, None] * d[None, :]

        nx, ny, nz = self.density.shape
        rel = (pts - self._bmin[None, :]) / self._span[None, :]
        ix = np.clip((rel[:, 0] * nx).astype(int), 0, nx - 1)
        iy = np.clip((rel[:, 1] * ny).astype(int), 0, ny - 1)
        iz = np.clip((rel[:, 2] * nz).astype(int), 0, nz - 1)
        rho = self.density[ix, iy, iz]
        inside = rho > 0.0
        path_m = float(np.sum(inside) * dt)
        if path_m <= 0.0:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}

        opacity_g_cm2 = float(np.sum(np.where(inside, rho, 0.0)) * dt * 100.0)
        return {
            "path_length_m": path_m,
            "opacity_g_cm2": opacity_g_cm2,
            "opacity_mwe": opacity_g_cm2 / 100.0,
            "mean_density_g_cm3": float(opacity_g_cm2 / (path_m * 100.0)),
        }


class MeshVolcanoModel(VolcanoModel):
    """Volcán definido por una malla triangular cerrada (`.obj` o `.stl`).

    Usa intersección rayo-triángulo vectorizada (Möller–Trumbore) para emparejar
    segmentos de entrada/salida dentro del sólido.
    """

    model_type = "mesh_3d"

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        name: str = "mesh_volcano",
        default_density_g_cm3: float = 2.55,
        basement_height_m: float = 600.0,
        basement_density_g_cm3: float = 2.85,
        conduit_radius_m: float = 0.0,
        conduit_density_g_cm3: float = 1.60,
        n_substeps: int = 24,
    ) -> None:
        self.name = str(name)
        self.vertices = np.asarray(vertices, dtype=float)
        self.faces = np.asarray(faces, dtype=int)
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError("faces debe tener forma (M, 3).")
        self.v0 = self.vertices[self.faces[:, 0]]
        self.e1 = self.vertices[self.faces[:, 1]] - self.v0
        self.e2 = self.vertices[self.faces[:, 2]] - self.v0
        self._bmin = np.min(self.vertices, axis=0)
        self._bmax = np.max(self.vertices, axis=0)
        self.default_density_g_cm3 = float(default_density_g_cm3)
        self.basement_height_m = float(basement_height_m)
        self.basement_density_g_cm3 = float(basement_density_g_cm3)
        self.conduit_radius_m = float(conduit_radius_m)
        self.conduit_density_g_cm3 = float(conduit_density_g_cm3)
        self.n_substeps = int(max(n_substeps, 4))

    def ray_opacity(self, origin_m: np.ndarray, direction: np.ndarray) -> dict[str, float]:
        orig = np.asarray(origin_m, dtype=float)
        d = np.asarray(direction, dtype=float)
        norm = float(np.linalg.norm(d))
        if norm <= 0.0:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}
        d = d / norm

        if _ray_aabb_interval(orig, d, self._bmin, self._bmax) is None:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}

        # Möller–Trumbore vectorizado
        h = np.cross(d[None, :], self.e2)
        a = np.einsum("ij,ij->i", self.e1, h)
        valid = np.abs(a) > 1e-10
        f = np.zeros_like(a)
        f[valid] = 1.0 / a[valid]
        s = orig[None, :] - self.v0
        u = f * np.einsum("ij,ij->i", s, h)
        valid &= (u >= 0.0) & (u <= 1.0)
        q = np.cross(s, self.e1)
        v = f * np.einsum("ij,ij->i", d[None, :], q)
        valid &= (v >= 0.0) & (u + v <= 1.0)
        t = f * np.einsum("ij,ij->i", self.e2, q)
        valid &= t > 1e-7

        ts = np.sort(t[valid])
        if len(ts) < 2:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}

        # Deduplicar impactos en aristas compartidas
        dedup = [float(ts[0])]
        for val in ts[1:]:
            if float(val) - dedup[-1] > 1e-4:
                dedup.append(float(val))
        if len(dedup) < 2:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}

        total_path = 0.0
        total_opacity_g_cm2 = 0.0
        for k in range(0, len(dedup) - 1, 2):
            ta, tb = dedup[k], dedup[k + 1]
            seg_len = tb - ta
            if seg_len <= 1e-6:
                continue
            total_path += seg_len
            if self.conduit_radius_m > 0.0:
                edges = np.linspace(ta, tb, self.n_substeps + 1)
                mids = 0.5 * (edges[:-1] + edges[1:])
                dt = float(edges[1] - edges[0])
                pts = orig[None, :] + mids[:, None] * d[None, :]
                rho = _evaluate_density_zones(
                    pts,
                    basement_height_m=self._bmin[2] + self.basement_height_m,
                    basement_density_g_cm3=self.basement_density_g_cm3,
                    edifice_density_g_cm3=self.default_density_g_cm3,
                    conduit_radius_m=self.conduit_radius_m,
                    conduit_density_g_cm3=self.conduit_density_g_cm3,
                )
                total_opacity_g_cm2 += float(np.sum(rho) * dt * 100.0)
            else:
                total_opacity_g_cm2 += seg_len * self.default_density_g_cm3 * 100.0

        if total_path <= 0.0:
            return {"path_length_m": 0.0, "opacity_g_cm2": 0.0, "opacity_mwe": 0.0, "mean_density_g_cm3": 0.0}

        return {
            "path_length_m": float(total_path),
            "opacity_g_cm2": float(total_opacity_g_cm2),
            "opacity_mwe": float(total_opacity_g_cm2 / 100.0),
            "mean_density_g_cm3": float(total_opacity_g_cm2 / (total_path * 100.0)),
        }


# ---------------------------------------------------------------------------
# Parsers multi-formato (puro NumPy + fallbacks opcionales para GeoTIFF)
# ---------------------------------------------------------------------------

def _load_esri_asc(path: Path, **kwargs: Any) -> DEMVolcanoModel:
    header: dict[str, float] = {}
    data_lines: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) == 2 and parts[0].lower() in {
                "ncols", "nrows", "xllcorner", "yllcorner", "xllcenter", "yllcenter",
                "cellsize", "nodata_value",
            }:
                header[parts[0].lower()] = float(parts[1])
            else:
                data_lines.append(stripped)

    if "ncols" not in header or "nrows" not in header:
        raise ValueError("El archivo .asc debe incluir 'ncols' y 'nrows' en el encabezado.")
    ncols = int(header["ncols"])
    nrows = int(header["nrows"])
    if not (1 <= ncols <= 4000) or not (1 <= nrows <= 4000) or ncols * nrows > MAX_DEM_CELLS:
        raise ValueError(
            f"Dimensiones DEM inválidas o excesivas ({nrows} x {ncols}); máximo {MAX_DEM_CELLS:,} celdas."
        )
    cellsize = float(header["cellsize"])
    nodata = header.get("nodata_value", -9999.0)
    if "xllcenter" in header:
        x0 = header["xllcenter"]
    else:
        x0 = header.get("xllcorner", 0.0) + 0.5 * cellsize
    if "yllcenter" in header:
        y0 = header["yllcenter"]
    else:
        y0 = header.get("yllcorner", 0.0) + 0.5 * cellsize

    arr = np.loadtxt(data_lines, dtype=float)
    arr = arr.reshape((nrows, ncols))
    # En Esri ASC la fila 0 es el norte (y más alto)
    arr = arr[::-1, :]
    valid_mask = arr != nodata
    fill_val = float(np.nanmin(arr[valid_mask])) if np.any(valid_mask) else 0.0
    arr = np.where(valid_mask, arr, fill_val)

    x_m = x0 + np.arange(ncols, dtype=float) * cellsize
    y_m = y0 + np.arange(nrows, dtype=float) * cellsize
    return DEMVolcanoModel(x_m, y_m, arr, name=path.stem, **kwargs)


def _load_csv_xyz(path: Path, **kwargs: Any) -> DEMVolcanoModel:
    raw = path.read_text(encoding="utf-8").strip().splitlines()
    if not raw:
        raise ValueError("El archivo CSV/XYZ está vacío.")
    delim = "," if ("," in raw[0]) else None
    # Detectar si hay encabezado textual
    skip = 0
    try:
        [float(v) for v in raw[0].split(delim)]
    except ValueError:
        skip = 1

    data = np.loadtxt(path, delimiter=delim, skiprows=skip, dtype=float)
    if data.ndim == 2 and data.shape[1] == 3:
        if len(data) > MAX_CSV_POINTS:
            raise ValueError(f"El CSV/XYZ excede el límite de {MAX_CSV_POINTS:,} puntos.")
        xs = np.unique(data[:, 0])
        ys = np.unique(data[:, 1])
        if len(xs) * len(ys) == len(data):
            if len(xs) * len(ys) > MAX_DEM_CELLS:
                raise ValueError(f"La malla DEM excede el límite de {MAX_DEM_CELLS:,} celdas.")
            grid = np.zeros((len(ys), len(xs)), dtype=float)
            x_idx = {float(v): i for i, v in enumerate(xs)}
            y_idx = {float(v): i for i, v in enumerate(ys)}
            for row in data:
                grid[y_idx[float(row[1])], x_idx[float(row[0])]] = float(row[2])
            return DEMVolcanoModel(xs, ys, grid, name=path.stem, **kwargs)
        # Fallback: interpolación al vecino más cercano usando cKDTree
        from scipy.spatial import cKDTree

        n = min(max(int(np.sqrt(len(data))), 8), 256)
        xg = np.linspace(float(data[:, 0].min()), float(data[:, 0].max()), n)
        yg = np.linspace(float(data[:, 1].min()), float(data[:, 1].max()), n)
        xx, yy = np.meshgrid(xg, yg, indexing="xy")
        tree = cKDTree(data[:, :2])
        _, idx = tree.query(np.column_stack([xx.ravel(), yy.ravel()]))
        grid = data[idx, 2].reshape((n, n)).astype(float)
        return DEMVolcanoModel(xg, yg, grid, name=path.stem, **kwargs)

    # Formato matriz regular H[ny, nx]
    if data.ndim != 2:
        raise ValueError(f"Formato CSV no soportado: se esperaba matriz 2D o 3 columnas, recibí {data.ndim}D.")
    ny, nx = data.shape
    if ny * nx > MAX_DEM_CELLS:
        raise ValueError(f"La matriz DEM excede el límite de {MAX_DEM_CELLS:,} celdas.")
    span_x = float(kwargs.pop("extent_x_m", nx * 50.0))
    span_y = float(kwargs.pop("extent_y_m", ny * 50.0))
    xs = np.linspace(-0.5 * span_x, 0.5 * span_x, nx)
    ys = np.linspace(-0.5 * span_y, 0.5 * span_y, ny)
    return DEMVolcanoModel(xs, ys, data, name=path.stem, **kwargs)


def _load_numpy(path: Path, **kwargs: Any) -> VolcanoModel:
    if path.suffix.lower() == ".npy":
        arr = np.load(path, allow_pickle=False)
        if arr.ndim == 2:
            if arr.size > MAX_DEM_CELLS:
                raise ValueError(f"El arreglo DEM .npy excede {MAX_DEM_CELLS:,} celdas.")
            if not np.all(np.isfinite(arr)):
                raise ValueError("El arreglo DEM .npy contiene valores NaN o infinitos.")
            ny, nx = arr.shape
            span = float(kwargs.pop("extent_m", 8000.0))
            xs = np.linspace(-0.5 * span, 0.5 * span, nx)
            ys = np.linspace(-0.5 * span, 0.5 * span, ny)
            return DEMVolcanoModel(xs, ys, arr, name=path.stem, **kwargs)
        if arr.ndim == 3:
            if arr.size > MAX_VOXEL_CELLS:
                raise ValueError(f"El volumen voxel .npy excede {MAX_VOXEL_CELLS:,} celdas.")
            if not np.all(np.isfinite(arr)):
                raise ValueError("El volumen voxel .npy contiene valores NaN o infinitos.")
            half = float(kwargs.pop("half_extent_m", 4000.0))
            zmax = float(kwargs.pop("height_m", 2000.0))
            return VoxelVolcanoModel(
                arr,
                x_bounds_m=(-half, half),
                y_bounds_m=(-half, half),
                z_bounds_m=(0.0, zmax),
                name=path.stem,
            )
        raise ValueError(f"Arreglo .npy debe ser 2D (DEM) o 3D (voxel); recibí {arr.ndim}D.")

    with np.load(path, allow_pickle=False) as bundle:
        keys = set(bundle.files)
        if "density_g_cm3" in keys:
            dens_arr = bundle["density_g_cm3"]
            if dens_arr.size > MAX_VOXEL_CELLS:
                raise ValueError(f"El volumen voxel .npz excede {MAX_VOXEL_CELLS:,} celdas.")
            if not np.all(np.isfinite(dens_arr)):
                raise ValueError("density_g_cm3 en .npz contiene valores NaN o infinitos.")
            return VoxelVolcanoModel(
                density_g_cm3=dens_arr,
                x_bounds_m=tuple(float(v) for v in bundle["x_bounds_m"]),
                y_bounds_m=tuple(float(v) for v in bundle["y_bounds_m"]),
                z_bounds_m=tuple(float(v) for v in bundle["z_bounds_m"]),
                name=path.stem,
            )
        if "elevation_m" in keys:
            elev = bundle["elevation_m"]
            if elev.size > MAX_DEM_CELLS:
                raise ValueError(f"El arreglo elevation_m .npz excede {MAX_DEM_CELLS:,} celdas.")
            if not np.all(np.isfinite(elev)):
                raise ValueError("elevation_m en .npz contiene valores NaN o infinitos.")
            ny, nx = elev.shape
            xs = bundle["x_m"] if "x_m" in keys else np.linspace(-4000.0, 4000.0, nx)
            ys = bundle["y_m"] if "y_m" in keys else np.linspace(-4000.0, 4000.0, ny)
            dens = bundle["density_grid"] if "density_grid" in keys else None
            return DEMVolcanoModel(xs, ys, elev, name=path.stem, density_grid=dens, **kwargs)
        raise ValueError(f"El archivo .npz debe contener 'elevation_m' o 'density_g_cm3'; claves: {sorted(keys)}")


def _load_geotiff(path: Path, **kwargs: Any) -> DEMVolcanoModel:
    extent_m = float(kwargs.pop("extent_m", 8000.0))
    # 1. Intentar rasterio si está instalado (conserva CRS y transform real)
    try:
        import rasterio  # type: ignore

        with rasterio.open(path) as src:
            if src.width * src.height > MAX_DEM_CELLS:
                raise ValueError(f"El GeoTIFF excede el límite de {MAX_DEM_CELLS:,} píxeles.")
            elev = src.read(1).astype(float)
            b = src.bounds
            xs = np.linspace(b.left, b.right, elev.shape[1])
            ys = np.linspace(b.top, b.bottom, elev.shape[0])
            return DEMVolcanoModel(xs, ys, elev, name=path.stem, **kwargs)
    except ImportError:
        pass

    # 2. Intentar tifffile
    elev = None
    try:
        import tifffile  # type: ignore

        elev = np.asarray(tifffile.imread(path), dtype=float)
    except ImportError:
        pass

    # 3. Fallback a Pillow (PIL) con límite contra decompression bombs
    if elev is None:
        try:
            from PIL import Image

            prev_max = Image.MAX_IMAGE_PIXELS
            Image.MAX_IMAGE_PIXELS = MAX_DEM_CELLS
            try:
                with Image.open(path) as img:
                    elev = np.asarray(img, dtype=float)
            finally:
                Image.MAX_IMAGE_PIXELS = prev_max
        except Exception as exc:
            raise RuntimeError(
                f"No se pudo leer el GeoTIFF {path}. Instala 'rasterio', 'tifffile' o 'Pillow'."
            ) from exc

    if elev.ndim == 3:
        elev = elev[:, :, 0]
    if elev.shape[0] * elev.shape[1] > MAX_DEM_CELLS:
        raise ValueError(f"El GeoTIFF excede el límite de {MAX_DEM_CELLS:,} píxeles.")
    ny, nx = elev.shape
    # Intentar archivo .tfw acompañante si existe
    tfw = path.with_suffix(".tfw")
    if tfw.exists():
        vals = [float(line.strip()) for line in tfw.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(vals) >= 6:
            dx, _, _, dy, x0, y0 = vals[:6]
            xs = x0 + np.arange(nx, dtype=float) * dx
            ys = y0 + np.arange(ny, dtype=float) * dy
            return DEMVolcanoModel(xs, ys, elev, name=path.stem, **kwargs)

    xs = np.linspace(-0.5 * extent_m, 0.5 * extent_m, nx)
    ys = np.linspace(-0.5 * extent_m, 0.5 * extent_m, ny)
    return DEMVolcanoModel(xs, ys, elev, name=path.stem, **kwargs)


def _load_obj(path: Path, **kwargs: Any) -> MeshVolcanoModel:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if parts[0] == "v" and len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f" and len(parts) >= 4:
                n_v = len(verts)
                idxs: list[int] = []
                for tok in parts[1:]:
                    raw_idx = int(tok.split("/")[0])
                    idx = raw_idx + n_v if raw_idx < 0 else raw_idx - 1
                    if not (0 <= idx < n_v):
                        raise ValueError(f"Índice de vértice fuera de rango en OBJ: {raw_idx} (vértices={n_v}).")
                    idxs.append(idx)
                # Triangular polígonos de >3 vértices en abanico
                for k in range(1, len(idxs) - 1):
                    faces.append([idxs[0], idxs[k], idxs[k + 1]])
                    if len(faces) > MAX_MESH_TRIANGLES:
                        raise ValueError(
                            f"La malla OBJ excede el límite de {MAX_MESH_TRIANGLES:,} triángulos."
                        )
    if not verts or not faces:
        raise ValueError("El archivo OBJ no contiene vértices ni caras válidas.")
    return MeshVolcanoModel(np.asarray(verts, dtype=float), np.asarray(faces, dtype=int), name=path.stem, **kwargs)


def _load_stl(path: Path, **kwargs: Any) -> MeshVolcanoModel:
    data = path.read_bytes()
    is_binary = False
    if len(data) >= 84:
        n_tris = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n_tris == len(data):
            is_binary = True

    if is_binary:
        n_tris = struct.unpack("<I", data[80:84])[0]
        if n_tris <= 0 or n_tris > MAX_MESH_TRIANGLES:
            raise ValueError(
                f"Número de triángulos inválido o excesivo en STL binario: {n_tris:,} (máximo {MAX_MESH_TRIANGLES:,})."
            )
        verts = np.empty((n_tris * 3, 3), dtype=float)
        offset = 84
        for i in range(n_tris):
            vals = struct.unpack_from("<12fH", data, offset)
            verts[3 * i] = vals[3:6]
            verts[3 * i + 1] = vals[6:9]
            verts[3 * i + 2] = vals[9:12]
            offset += 50
        faces = np.arange(n_tris * 3, dtype=int).reshape((n_tris, 3))
        return MeshVolcanoModel(verts, faces, name=path.stem, **kwargs)

    # STL ASCII
    verts_list: list[list[float]] = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if len(verts_list) // 3 > MAX_MESH_TRIANGLES:
                raise ValueError(
                    f"La malla STL ASCII excede el límite de {MAX_MESH_TRIANGLES:,} triángulos."
                )
    verts = np.asarray(verts_list, dtype=float)
    n_tris = len(verts) // 3
    if n_tris <= 0:
        raise ValueError("El archivo STL ASCII no contiene triángulos válidos.")
    faces = np.arange(n_tris * 3, dtype=int).reshape((n_tris, 3))
    return MeshVolcanoModel(verts[: n_tris * 3], faces, name=path.stem, **kwargs)


def load_volcano_model(source: str | Path | dict[str, Any], **kwargs: Any) -> VolcanoModel:
    """Factoría unificada para crear o cargar modelos volcánicos 3D multi-formato."""
    if isinstance(source, dict):
        model_type = str(source.get("model_type", "parametric_3d")).lower()
        model_path = source.get("model_path", None)
        if model_path:
            return load_volcano_model(Path(model_path), **kwargs)
        target = str(source.get("target", "cotopaxi")).lower()
        overrides = {
            k: source[k]
            for k in (
                "crater_height_m",
                "base_radius_m",
                "crater_radius_m",
                "basement_height_m",
                "basement_density_g_cm3",
                "edifice_density_g_cm3",
                "conduit_radius_m",
                "conduit_density_g_cm3",
            )
            if k in source
        }
        overrides.update(kwargs)
        if "antisana" in target:
            return ParametricVolcano3D.antisana_3d(**overrides)
        return ParametricVolcano3D.cotopaxi_3d(**overrides)

    path = Path(source)
    if not path.exists():
        key = str(source).lower().strip()
        if key in {"cotopaxi", "cotopaxi_3d", "parametric_3d"}:
            return ParametricVolcano3D.cotopaxi_3d(**kwargs)
        if key in {"antisana", "antisana_3d"}:
            return ParametricVolcano3D.antisana_3d(**kwargs)
        raise FileNotFoundError(f"No se encontró el archivo de modelo volcánico: {path}")

    if path.stat().st_size > MAX_VOLCANO_FILE_BYTES:
        raise ValueError(
            f"El archivo excede el tamaño máximo permitido ({MAX_VOLCANO_FILE_BYTES // (1024 * 1024)} MB)."
        )

    ext = path.suffix.lower()
    if ext == ".asc":
        return _load_esri_asc(path, **kwargs)
    if ext in {".csv", ".xyz"}:
        return _load_csv_xyz(path, **kwargs)
    if ext in {".npz", ".npy"}:
        return _load_numpy(path, **kwargs)
    if ext in {".tif", ".tiff"}:
        return _load_geotiff(path, **kwargs)
    if ext == ".obj":
        return _load_obj(path, **kwargs)
    if ext == ".stl":
        return _load_stl(path, **kwargs)

    valid = ", ".join(SUPPORTED_VOLCANO_FORMATS)
    raise ValueError(f"Formato de modelo volcánico no soportado: {ext!r}. Soportados: {valid}")
