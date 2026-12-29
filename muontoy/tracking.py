"""Reconstrucción de trazas 3D por mínimos cuadrados con soporte para 6 geometrías.

- Elementos lineales a lo largo de X (`bars`, `triangular_bars`, `tubes` con axis='x') miden Y.
- Elementos lineales a lo largo de Y (`bars`, `triangular_bars`, `tubes` con axis='y') miden X.
- Elementos 2D (`tiles`, `pyramids`, `hexagons`, `tubes` con axis='z') miden (X, Y).

Cuando múltiples elementos de la misma capa se activan (por ejemplo en barras
triangulares intercaladas o tubos adyacentes), se calcula el centroide ponderado
por la señal (`n_fired`, con respaldo en `edep_mev`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Track:
    """Parámetros de la traza reconstruida."""

    x0_cm: float
    mx: float  # dx/dz
    y0_cm: float
    my: float  # dy/dz
    theta_deg: float
    phi_deg: float
    chi2: float
    n_points_x: int
    n_points_y: int


def _fit_line(z_coords: np.ndarray, pos_coords: np.ndarray) -> tuple[float, float, float]:
    """Ajuste de recta por mínimos cuadrados: pos(z) = intercept + slope * z."""
    if len(z_coords) < 2:
        return 0.0, 0.0, float("inf")
    A = np.vstack([np.ones_like(z_coords), z_coords]).T
    (intercept, slope), residuals, _, _ = np.linalg.lstsq(A, pos_coords, rcond=None)
    chi2 = float(residuals[0]) if len(residuals) > 0 else 0.0
    return float(intercept), float(slope), chi2


def _measured_axes(box: Any) -> tuple[bool, bool]:
    """Indica qué coordenadas (mide_x, mide_y) proporciona un elemento centellador."""
    shape = str(getattr(box, "shape", "box")).lower()
    params = getattr(box, "params", {}) or {}
    axis = str(params.get("axis", "")).lower()

    if shape in ("triangular_bar", "tube"):
        if axis == "x":
            return False, True
        if axis == "y":
            return True, False
        return True, True  # tubos verticales z
    if shape in ("pyramid", "hexagon"):
        return True, True

    # Forma 'box': respetar axis explícito si existe, o inferir por relación de aspecto
    if axis == "x":
        return False, True
    if axis == "y":
        return True, False
    size = box.size
    ratio = float(size[0]) / float(size[1]) if float(size[1]) > 0 else 1.0
    if ratio > 2.0:
        return False, True
    if ratio < 0.5:
        return True, False
    return True, True


def reconstruct_track(
    event_hits: list[Any],
    boxes_by_id: dict[int, Any],
) -> Track | None:
    """Reconstruye la trayectoria 3D a partir de los hits con señal (`n_fired > 0`)."""

    # Agregar señal por elemento (box_id) para no duplicar barras con dos SiPMs
    box_weights: dict[int, float] = {}
    for hit in event_hits:
        nf = float(getattr(hit, "n_fired", 0.0))
        if nf <= 0.0:
            continue
        bid = int(hit.box_id)
        if bid not in boxes_by_id:
            continue
        box_weights[bid] = box_weights.get(bid, 0.0) + nf

    if len(box_weights) < 2:
        return None

    # Acumular centroides ponderados por capa en X y en Y
    layer_x: dict[int, list[tuple[float, float, float]]] = {}
    layer_y: dict[int, list[tuple[float, float, float]]] = {}

    for bid, weight in box_weights.items():
        box = boxes_by_id[bid]
        li = int(box.layer_index)
        w = max(weight, 1e-6)
        m_x, m_y = _measured_axes(box)
        if m_x:
            layer_x.setdefault(li, []).append((float(box.center[0]), float(box.center[2]), w))
        if m_y:
            layer_y.setdefault(li, []).append((float(box.center[1]), float(box.center[2]), w))

    if len(layer_x) < 2 or len(layer_y) < 2:
        return None

    zx, x_coords = [], []
    for li in sorted(layer_x):
        pts = layer_x[li]
        ws = np.array([p[2] for p in pts], dtype=float)
        xs = np.array([p[0] for p in pts], dtype=float)
        zs = np.array([p[1] for p in pts], dtype=float)
        x_coords.append(float(np.sum(xs * ws) / np.sum(ws)))
        zx.append(float(np.sum(zs * ws) / np.sum(ws)))

    zy, y_coords = [], []
    for li in sorted(layer_y):
        pts = layer_y[li]
        ws = np.array([p[2] for p in pts], dtype=float)
        ys = np.array([p[0] for p in pts], dtype=float)
        zs = np.array([p[1] for p in pts], dtype=float)
        y_coords.append(float(np.sum(ys * ws) / np.sum(ws)))
        zy.append(float(np.sum(zs * ws) / np.sum(ws)))

    x0, mx, chi2_x = _fit_line(np.array(zx), np.array(x_coords))
    y0, my, chi2_y = _fit_line(np.array(zy), np.array(y_coords))

    tan_theta = np.sqrt(mx**2 + my**2)
    theta_deg = float(np.degrees(np.arctan(tan_theta)))
    phi_rad = float(np.arctan2(-my, -mx))
    phi_deg = float(np.degrees(phi_rad)) % 360.0

    return Track(
        x0_cm=x0,
        mx=mx,
        y0_cm=y0,
        my=my,
        theta_deg=theta_deg,
        phi_deg=phi_deg,
        chi2=chi2_x + chi2_y,
        n_points_x=len(zx),
        n_points_y=len(zy),
    )


def opening_angle_deg(
    dx1: float, dy1: float, dz1: float,
    dx2: float, dy2: float, dz2: float,
) -> float:
    """Calcula el ángulo 3D (en grados) entre dos vectores directores."""
    v1 = np.array([dx1, dy1, dz1], dtype=float)
    v2 = np.array([dx2, dy2, dz2], dtype=float)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 <= 0 or norm2 <= 0:
        return 0.0
    cos_angle = float(np.dot(v1, v2) / (norm1 * norm2))
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))
