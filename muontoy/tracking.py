"""Reconstrucción de trazas de muones a partir de hits en el detector.

Para detectores con planos cruzados X-Y o tiles:
- Capas con barras orientadas a lo largo de X miden la coordenada Y.
- Capas con barras orientadas a lo largo de Y miden la coordenada X.
- Tiles miden simultáneamente (X, Y).

Con los puntos medidos (z, x) y (z, y) en las capas que registraron señal,
se realiza un ajuste por mínimos cuadrados (straight-line fit) para obtener:
x(z) = x0 + mx * z
y(z) = y0 + my * z

A partir de las pendientes (mx, my), se reconstruye la dirección tridimensional,
el ángulo cenital theta_reco y el ángulo azimutal phi_reco.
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
    """Ajuste de recta por mínimos cuadrados: pos(z) = intercept + slope * z.

    Devuelve (intercept, slope, chi2).
    """
    if len(z_coords) < 2:
        return 0.0, 0.0, float("inf")

    # Si hay 2 puntos exactos o más
    A = np.vstack([np.ones_like(z_coords), z_coords]).T
    # Solución de mínimos cuadrados
    (intercept, slope), residuals, rank, s = np.linalg.lstsq(A, pos_coords, rcond=None)
    chi2 = float(residuals[0]) if len(residuals) > 0 else 0.0
    return float(intercept), float(slope), chi2


def reconstruct_track(
    event_hits: list[Any],
    boxes_by_id: dict[int, Any],
) -> Track | None:
    """Reconstruye la trayectoria 3D a partir de los hits con señal (n_fired > 0)."""

    # Agrupamos por caja para no duplicar si una barra tiene 2 SiPMs
    seen_boxes: set[int] = set()
    hit_boxes: list[Any] = []
    for hit in event_hits:
        if hit.n_fired > 0 and hit.box_id not in seen_boxes:
            seen_boxes.add(hit.box_id)
            if hit.box_id in boxes_by_id:
                hit_boxes.append(boxes_by_id[hit.box_id])

    if len(hit_boxes) < 2:
        return None

    zx: list[float] = []
    x_coords: list[float] = []
    zy: list[float] = []
    y_coords: list[float] = []

    for box in hit_boxes:
        size = box.size
        center = box.center
        # Si size[0] > size[1], la longitud es a lo largo de X -> mide Y con precisión
        # Si size[1] > size[0], la longitud es a lo largo de Y -> mide X con precisión
        # Si son similares (tiles), mide ambos
        ratio = size[0] / size[1] if size[1] > 0 else 1.0

        if ratio > 2.0:
            # Barra a lo largo de X -> mide Y
            zy.append(float(center[2]))
            y_coords.append(float(center[1]))
        elif ratio < 0.5:
            # Barra a lo largo de Y -> mide X
            zx.append(float(center[2]))
            x_coords.append(float(center[0]))
        else:
            # Tile: mide tanto X como Y
            zx.append(float(center[2]))
            x_coords.append(float(center[0]))
            zy.append(float(center[2]))
            y_coords.append(float(center[1]))

    # Necesitamos al menos 2 capas diferentes para X y 2 para Y
    if len(set(zx)) < 2 or len(set(zy)) < 2:
        return None

    x0, mx, chi2_x = _fit_line(np.array(zx), np.array(x_coords))
    y0, my, chi2_y = _fit_line(np.array(zy), np.array(y_coords))

    # Vector director del muón que se propaga hacia abajo (-z)
    # dx/dz = mx, dy/dz = my -> vector v = (mx, my, 1) en dirección z creciente,
    # o (-mx, -my, -1) en dirección descendente del muón cósmico.
    tan_theta = np.sqrt(mx**2 + my**2)
    theta_rad = float(np.arctan(tan_theta))
    theta_deg = float(np.degrees(theta_rad))

    # Azimut: dz < 0, dx = mx * dz = -mx * |dz|, dy = my * dz = -my * |dz|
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
