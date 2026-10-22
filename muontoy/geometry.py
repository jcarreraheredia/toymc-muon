"""Geometría del detector: cajas, barras, tiles e intersección rayo-caja.

Cada centellador se representa como una caja rectangular alineada con los
ejes. Para un muón que viaja en línea recta, calculamos cuánto recorre
dentro de cada caja. Ese "path length" es lo que luego convertimos en
energía depositada.

La intersección usa el método de las losas ("slab method"): para cada eje
se calcula el intervalo de tiempo en el que el rayo está dentro de la
franja de la caja. La intersección de los tres intervalos es el tramo
dentro de la caja.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Box:
    """Un centellador rectangular."""

    id: int
    layer: str
    layer_index: int
    bar_index: int
    center: np.ndarray
    size: np.ndarray
    material: str
    sipm_positions: list[np.ndarray] = field(default_factory=list)


def _sipm_positions_bars(
    center: np.ndarray,
    axis: str,
    length_cm: float,
    sipm_ends: str,
) -> list[np.ndarray]:
    """Posiciones de los SiPM en los extremos de una barra."""

    if sipm_ends == "none":
        return []

    offsets = {
        "both": [-length_cm / 2.0, length_cm / 2.0],
        "positive": [length_cm / 2.0],
        "negative": [-length_cm / 2.0],
    }[sipm_ends]

    positions: list[np.ndarray] = []
    for offset in offsets:
        if axis == "x":
            positions.append(center + np.array([offset, 0.0, 0.0]))
        else:
            positions.append(center + np.array([0.0, offset, 0.0]))
    return positions


def _sipm_positions_tiles(
    center: np.ndarray,
    tile_size_cm: tuple[float, float],
    thickness_cm: float,
    sipm: str,
) -> list[np.ndarray]:
    """Posiciones de los SiPM en un tile."""

    if sipm == "none":
        return []

    sx, sy = tile_size_cm
    if sipm == "face":
        offset = np.array([0.0, 0.0, thickness_cm / 2.0])
    else:  # "corner"
        inset = min(0.5, 0.1 * min(sx, sy))
        offset = np.array([sx / 2.0 - inset, sy / 2.0 - inset, thickness_cm / 2.0])
    return [center + offset]


def build_detector(config: dict[str, Any]) -> list[Box]:
    """Construye todas las cajas del detector a partir del YAML."""

    material = str(config["detector"]["material"])
    boxes: list[Box] = []

    for layer_index, layer in enumerate(config["detector"]["layers"]):
        name = str(layer.get("name", f"capa_{layer_index}"))
        kind = str(layer.get("kind", "bars")).lower()
        z_cm = float(layer["z_cm"])
        thickness_cm = float(layer["thickness_cm"])

        if kind == "bars":
            axis = str(layer.get("axis", "x")).lower()
            count = int(layer["count"])
            width_cm = float(layer["width_cm"])
            length_cm = float(layer["length_cm"])
            pitch_cm = float(layer["pitch_cm"])
            sipm_ends = str(layer.get("sipm_ends", "both")).lower()

            for index in range(count):
                offset = (index - (count - 1) / 2.0) * pitch_cm
                if axis == "x":
                    center = np.array([0.0, offset, z_cm])
                    size = np.array([length_cm, width_cm, thickness_cm])
                else:
                    center = np.array([offset, 0.0, z_cm])
                    size = np.array([width_cm, length_cm, thickness_cm])

                sipm_positions = _sipm_positions_bars(
                    center, axis, length_cm, sipm_ends
                )
                boxes.append(
                    Box(
                        id=len(boxes),
                        layer=name,
                        layer_index=layer_index,
                        bar_index=index,
                        center=center,
                        size=size,
                        material=material,
                        sipm_positions=sipm_positions,
                    )
                )

        elif kind == "tiles":
            nx, ny = (int(value) for value in layer["grid"])
            sx, sy = (float(value) for value in layer["tile_size_cm"])
            px, py = (float(value) for value in layer["pitch_cm"])
            sipm = str(layer.get("sipm", "face")).lower()

            for ix in range(nx):
                for iy in range(ny):
                    x = (ix - (nx - 1) / 2.0) * px
                    y = (iy - (ny - 1) / 2.0) * py
                    center = np.array([x, y, z_cm])
                    size = np.array([sx, sy, thickness_cm])
                    sipm_positions = _sipm_positions_tiles(
                        center, (sx, sy), thickness_cm, sipm
                    )
                    boxes.append(
                        Box(
                            id=len(boxes),
                            layer=name,
                            layer_index=layer_index,
                            bar_index=ix * ny + iy,
                            center=center,
                            size=size,
                            material=material,
                            sipm_positions=sipm_positions,
                        )
                    )

        else:  # ya lo valida config.py, pero dejamos el error explícito
            raise ValueError(f"Tipo de capa desconocido: {kind!r}")

    if not boxes:
        raise ValueError("La geometría no generó ningún centellador.")
    return boxes


def detector_bounds(boxes: list[Box]) -> dict[str, float]:
    """Devuelve los extremos del detector en x, y, z (cm)."""

    centers = np.array([box.center for box in boxes])
    sizes = np.array([box.size for box in boxes])
    mins = (centers - sizes / 2.0).min(axis=0)
    maxs = (centers + sizes / 2.0).max(axis=0)
    return {
        "xmin": float(mins[0]),
        "xmax": float(maxs[0]),
        "ymin": float(mins[1]),
        "ymax": float(maxs[1]),
        "zmin": float(mins[2]),
        "zmax": float(maxs[2]),
    }


def ray_box_intersection(
    origin: np.ndarray,
    direction: np.ndarray,
    box: Box,
) -> tuple[float, float] | None:
    """Intersección de un rayo con una caja.

    Parámetros
    ----------
    origin:
        Punto de partida del rayo, en cm.
    direction:
        Vector dirección unitario.
    box:
        Caja a intersectar.

    Devuelve
    --------
    (t_enter, t_exit) en cm, o None si el rayo no toca la caja.
    El segmento dentro de la caja mide t_exit - t_enter.
    """

    center = box.center
    half_size = box.size / 2.0

    t_min = -np.inf
    t_max = np.inf

    for axis in range(3):
        if abs(direction[axis]) < 1e-12:
            # Rayo paralelo a esta cara: o está dentro de la franja, o no toca.
            if abs(origin[axis] - center[axis]) > half_size[axis]:
                return None
            continue

        t1 = (center[axis] - half_size[axis] - origin[axis]) / direction[axis]
        t2 = (center[axis] + half_size[axis] - origin[axis]) / direction[axis]
        if t1 > t2:
            t1, t2 = t2, t1

        t_min = max(t_min, t1)
        t_max = min(t_max, t2)
        if t_min > t_max:
            return None

    t_enter = max(t_min, 0.0)
    if t_max <= t_enter:
        return None
    return float(t_enter), float(t_max)
