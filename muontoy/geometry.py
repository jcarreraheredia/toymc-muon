"""Geometría del detector: 6 formas de centelladores e intersecciones rayo-sólido exactas.

Formas soportadas:
- `box` (`bars` y `tiles`): prismas rectangulares (método de las losas).
- `triangular_bar` (`triangular_bars`): barras isósceles intercaladas (tipo MURAVES / MINOS).
- `tube` (`tubes`): cilindros sólidos o tubos huecos en eje x, y o z.
- `pyramid` (`pyramids`): pirámides cuadradas o troncos de pirámide en cuadrícula.
- `hexagon` (`hexagons`): prismas hexagonales regulares dispuestos en panal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Box:
    """Elemento centellador (rectángulo, barra triangular, tubo, pirámide o hexágono)."""

    id: int
    layer: str
    layer_index: int
    bar_index: int
    center: np.ndarray
    size: np.ndarray
    material: str
    sipm_positions: list[np.ndarray] = field(default_factory=list)
    shape: str = "box"
    params: dict[str, Any] = field(default_factory=dict)


def _sipm_positions_bars(
    center: np.ndarray,
    axis: str,
    length_cm: float,
    sipm_ends: str,
) -> list[np.ndarray]:
    """Posiciones de los SiPM en los extremos longitudinales de una barra o tubo."""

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
        elif axis == "y":
            positions.append(center + np.array([0.0, offset, 0.0]))
        else:
            positions.append(center + np.array([0.0, 0.0, offset]))
    return positions


def _sipm_positions_tiles(
    center: np.ndarray,
    tile_size_cm: tuple[float, float],
    thickness_cm: float,
    sipm: str,
) -> list[np.ndarray]:
    """Posiciones de los SiPM en un tile o hexágono."""

    if sipm == "none":
        return []

    sx, sy = tile_size_cm
    if sipm == "face":
        offset = np.array([0.0, 0.0, thickness_cm / 2.0])
    else:  # "corner"
        inset = min(0.5, 0.1 * min(sx, sy))
        offset = np.array([sx / 2.0 - inset, sy / 2.0 - inset, thickness_cm / 2.0])
    return [center + offset]


def _sipm_positions_pyramid(
    center: np.ndarray,
    height_cm: float,
    orientation: int,
    sipm: str,
) -> list[np.ndarray]:
    """Posición del SiPM en una pirámide (base o vértice/cara truncada)."""

    if sipm == "none":
        return []
    if sipm == "base":
        z_off = -orientation * (height_cm / 2.0)
    else:  # "apex"
        z_off = orientation * (height_cm / 2.0)
    return [center + np.array([0.0, 0.0, z_off])]


def build_detector(config: dict[str, Any]) -> list[Box]:
    """Construye todas las cajas/elementos del detector a partir del YAML."""

    material = str(config["detector"]["material"])
    boxes: list[Box] = []

    for layer_index, layer in enumerate(config["detector"]["layers"]):
        name = str(layer.get("name", f"capa_{layer_index}"))
        kind = str(layer.get("kind", "bars")).lower()
        z_cm = float(layer["z_cm"])
        thickness_cm = float(layer.get("thickness_cm", layer.get("height_cm", 1.0)))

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

                sipm_positions = _sipm_positions_bars(center, axis, length_cm, sipm_ends)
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
                        shape="box",
                        params={"axis": axis, "kind": "bars"},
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
                    sipm_positions = _sipm_positions_tiles(center, (sx, sy), thickness_cm, sipm)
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
                            shape="box",
                            params={"kind": "tiles"},
                        )
                    )

        elif kind == "triangular_bars":
            axis = str(layer.get("axis", "x")).lower()
            count = int(layer["count"])
            width_cm = float(layer["width_cm"])
            length_cm = float(layer["length_cm"])
            pitch_cm = float(layer.get("pitch_cm", width_cm / 2.0))
            alternating = bool(layer.get("alternating", True))
            sipm_ends = str(layer.get("sipm_ends", "both")).lower()

            for index in range(count):
                orientation = 1 if (not alternating or index % 2 == 0) else -1
                offset = (index - (count - 1) / 2.0) * pitch_cm
                if axis == "x":
                    center = np.array([0.0, offset, z_cm])
                    size = np.array([length_cm, width_cm, thickness_cm])
                else:
                    center = np.array([offset, 0.0, z_cm])
                    size = np.array([width_cm, length_cm, thickness_cm])

                sipm_positions = _sipm_positions_bars(center, axis, length_cm, sipm_ends)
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
                        shape="triangular_bar",
                        params={
                            "axis": axis,
                            "width_cm": width_cm,
                            "thickness_cm": thickness_cm,
                            "length_cm": length_cm,
                            "orientation": orientation,
                            "alternating": alternating,
                            "kind": "triangular_bars",
                        },
                    )
                )

        elif kind == "tubes":
            axis = str(layer.get("axis", "x")).lower()
            radius_cm = float(layer["radius_cm"])
            inner_radius_cm = float(layer.get("inner_radius_cm", 0.0))
            length_cm = float(layer.get("length_cm", thickness_cm))
            sipm_ends = str(layer.get("sipm_ends", "both")).lower()
            diam = 2.0 * radius_cm

            if axis in ("x", "y"):
                count = int(layer["count"])
                pitch_cm = float(layer.get("pitch_cm", diam + 0.2))
                for index in range(count):
                    offset = (index - (count - 1) / 2.0) * pitch_cm
                    if axis == "x":
                        center = np.array([0.0, offset, z_cm])
                        size = np.array([length_cm, diam, diam])
                    else:
                        center = np.array([offset, 0.0, z_cm])
                        size = np.array([diam, length_cm, diam])
                    sipm_positions = _sipm_positions_bars(center, axis, length_cm, sipm_ends)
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
                            shape="tube",
                            params={
                                "axis": axis,
                                "radius_cm": radius_cm,
                                "inner_radius_cm": inner_radius_cm,
                                "length_cm": length_cm,
                                "kind": "tubes",
                            },
                        )
                    )
            else:  # axis == "z" (tubos verticales en cuadrícula)
                nx, ny = (int(v) for v in layer.get("grid", [3, 3]))
                raw_pitch = layer.get("pitch_cm", [diam + 0.2, diam + 0.2])
                if isinstance(raw_pitch, (int, float)):
                    px, py = float(raw_pitch), float(raw_pitch)
                else:
                    px, py = float(raw_pitch[0]), float(raw_pitch[1])
                for ix in range(nx):
                    for iy in range(ny):
                        x = (ix - (nx - 1) / 2.0) * px
                        y = (iy - (ny - 1) / 2.0) * py
                        center = np.array([x, y, z_cm])
                        size = np.array([diam, diam, length_cm])
                        sipm_positions = _sipm_positions_bars(center, "z", length_cm, sipm_ends)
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
                                shape="tube",
                                params={
                                    "axis": "z",
                                    "radius_cm": radius_cm,
                                    "inner_radius_cm": inner_radius_cm,
                                    "length_cm": length_cm,
                                    "kind": "tubes",
                                },
                            )
                        )

        elif kind == "pyramids":
            nx, ny = (int(v) for v in layer["grid"])
            base_cm = float(layer["base_cm"])
            top_cm = float(layer.get("top_cm", 0.0))
            height_cm = float(layer.get("thickness_cm", layer.get("height_cm", 4.0)))
            orientation = 1 if int(layer.get("orientation", 1)) >= 0 else -1
            px, py = (float(v) for v in layer.get("pitch_cm", [base_cm + 0.4, base_cm + 0.4]))
            sipm = str(layer.get("sipm", "base")).lower()

            for ix in range(nx):
                for iy in range(ny):
                    x = (ix - (nx - 1) / 2.0) * px
                    y = (iy - (ny - 1) / 2.0) * py
                    center = np.array([x, y, z_cm])
                    size = np.array([base_cm, base_cm, height_cm])
                    sipm_positions = _sipm_positions_pyramid(center, height_cm, orientation, sipm)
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
                            shape="pyramid",
                            params={
                                "base_cm": base_cm,
                                "top_cm": top_cm,
                                "height_cm": height_cm,
                                "orientation": orientation,
                                "kind": "pyramids",
                            },
                        )
                    )

        elif kind == "hexagons":
            nx, ny = (int(v) for v in layer["grid"])
            radius_cm = float(layer["radius_cm"])
            gap_cm = float(layer.get("gap_cm", 0.2))
            sipm = str(layer.get("sipm", "face")).lower()
            dx = 1.5 * radius_cm + gap_cm
            dy = float(np.sqrt(3.0) * radius_cm) + gap_cm

            # Centrar el panal en (0, 0)
            coords = []
            for ix in range(nx):
                y_shift = 0.5 * dy if (ix % 2 == 1) else 0.0
                for iy in range(ny):
                    coords.append((ix, iy, ix * dx, iy * dy + y_shift))
            mean_x = float(np.mean([c[2] for c in coords]))
            mean_y = float(np.mean([c[3] for c in coords]))

            for ix, iy, raw_x, raw_y in coords:
                center = np.array([raw_x - mean_x, raw_y - mean_y, z_cm])
                size = np.array([2.0 * radius_cm, float(np.sqrt(3.0) * radius_cm), thickness_cm])
                sipm_positions = _sipm_positions_tiles(center, (size[0], size[1]), thickness_cm, sipm)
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
                        shape="hexagon",
                        params={
                            "radius_cm": radius_cm,
                            "thickness_cm": thickness_cm,
                            "gap_cm": gap_cm,
                            "kind": "hexagons",
                        },
                    )
                )

        else:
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


def _ray_halfspaces_intersection(
    origin_loc: np.ndarray,
    direction: np.ndarray,
    planes: list[tuple[np.ndarray, float]],
) -> tuple[float, float] | None:
    """Recorte exacto de un rayo contra un poliedro convexo definido por n_i · p <= d_i."""
    t_min = -np.inf
    t_max = np.inf
    for normal, rhs in planes:
        nd = float(np.dot(normal, direction))
        no = float(np.dot(normal, origin_loc))
        diff = rhs - no
        if abs(nd) < 1e-12:
            if diff < -1e-12:
                return None
            continue
        t = diff / nd
        if nd > 0.0:
            t_max = min(t_max, t)
        else:
            t_min = max(t_min, t)
        if t_min > t_max:
            return None

    t_enter = max(t_min, 0.0)
    if t_max <= t_enter + 1e-12:
        return None
    return float(t_enter), float(t_max)


def ray_box_intersection(
    origin: np.ndarray,
    direction: np.ndarray,
    box: Box,
) -> tuple[float, float] | None:
    """Intersección de un rayo con una caja alineada a los ejes."""

    center = box.center
    half_size = box.size / 2.0

    t_min = -np.inf
    t_max = np.inf

    for axis in range(3):
        if abs(direction[axis]) < 1e-12:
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


def _ray_triangular_bar_path(origin: np.ndarray, direction: np.ndarray, box: Box) -> tuple[float, float, float] | None:
    p = origin - box.center
    axis = str(box.params.get("axis", "x")).lower()
    width = float(box.params.get("width_cm", box.size[1] if axis == "x" else box.size[0]))
    height = float(box.params.get("thickness_cm", box.size[2]))
    length = float(box.params.get("length_cm", box.size[0] if axis == "x" else box.size[1]))
    ori = 1.0 if int(box.params.get("orientation", 1)) >= 0 else -1.0

    if axis == "x":
        o_loc = np.array([p[0], p[1], p[2]], dtype=float)
        d_loc = np.array([direction[0], direction[1], direction[2]], dtype=float)
    else:
        o_loc = np.array([p[1], p[0], p[2]], dtype=float)
        d_loc = np.array([direction[1], direction[0], direction[2]], dtype=float)

    planes = [
        (np.array([1.0, 0.0, 0.0]), length / 2.0),
        (np.array([-1.0, 0.0, 0.0]), length / 2.0),
        (np.array([0.0, 0.0, -ori]), height / 2.0),
        (np.array([0.0, height, ori * width / 2.0]), width * height / 4.0),
        (np.array([0.0, -height, ori * width / 2.0]), width * height / 4.0),
    ]
    hit = _ray_halfspaces_intersection(o_loc, d_loc, planes)
    if hit is None:
        return None
    t0, t1 = hit
    return t0, t1, float(t1 - t0)


def _infinite_cylinder_interval(ov: float, ow: float, dv: float, dw: float, radius: float) -> tuple[float, float] | None:
    a = dv * dv + dw * dw
    c = ov * ov + ow * ow - radius * radius
    if a < 1e-15:
        if c <= 0.0:
            return -np.inf, np.inf
        return None
    b = 2.0 * (ov * dv + ow * dw)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    sq = float(np.sqrt(disc))
    return (-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)


def _ray_tube_path(origin: np.ndarray, direction: np.ndarray, box: Box) -> tuple[float, float, float] | None:
    p = origin - box.center
    axis = str(box.params.get("axis", "x")).lower()
    radius = float(box.params.get("radius_cm", 1.5))
    inner_r = float(box.params.get("inner_radius_cm", 0.0))
    length = float(box.params.get("length_cm", box.size[0] if axis == "x" else (box.size[1] if axis == "y" else box.size[2])))

    if axis == "x":
        ou, ov, ow = p[0], p[1], p[2]
        du, dv, dw = direction[0], direction[1], direction[2]
    elif axis == "y":
        ou, ov, ow = p[1], p[0], p[2]
        du, dv, dw = direction[1], direction[0], direction[2]
    else:
        ou, ov, ow = p[2], p[0], p[1]
        du, dv, dw = direction[2], direction[0], direction[1]

    ext = _infinite_cylinder_interval(float(ov), float(ow), float(dv), float(dw), radius)
    if ext is None:
        return None
    t_min, t_max = ext

    half_l = length / 2.0
    if abs(du) < 1e-12:
        if abs(ou) > half_l:
            return None
    else:
        ta = (-half_l - ou) / du
        tb = (half_l - ou) / du
        if ta > tb:
            ta, tb = tb, ta
        t_min = max(t_min, ta)
        t_max = min(t_max, tb)
        if t_min > t_max:
            return None

    t_enter = max(float(t_min), 0.0)
    t_exit = float(t_max)
    if t_exit <= t_enter + 1e-12:
        return None

    path = t_exit - t_enter
    if inner_r > 0.0:
        inn = _infinite_cylinder_interval(float(ov), float(ow), float(dv), float(dw), inner_r)
        if inn is not None:
            ti0 = max(t_enter, float(inn[0]))
            ti1 = min(t_exit, float(inn[1]))
            if ti1 > ti0:
                path -= ti1 - ti0

    if path <= 1e-12:
        return None
    return t_enter, t_exit, float(path)


def _ray_pyramid_path(origin: np.ndarray, direction: np.ndarray, box: Box) -> tuple[float, float, float] | None:
    p = origin - box.center
    wb = float(box.params.get("base_cm", box.size[0]))
    wt = float(box.params.get("top_cm", 0.0))
    h = float(box.params.get("height_cm", box.size[2]))
    ori = 1.0 if int(box.params.get("orientation", 1)) >= 0 else -1.0

    s = (wb - wt) / (2.0 * h)
    r0 = (wb + wt) / 4.0
    planes = [
        (np.array([0.0, 0.0, 1.0]), h / 2.0),
        (np.array([0.0, 0.0, -1.0]), h / 2.0),
        (np.array([1.0, 0.0, ori * s]), r0),
        (np.array([-1.0, 0.0, ori * s]), r0),
        (np.array([0.0, 1.0, ori * s]), r0),
        (np.array([0.0, -1.0, ori * s]), r0),
    ]
    hit = _ray_halfspaces_intersection(p, direction, planes)
    if hit is None:
        return None
    t0, t1 = hit
    return t0, t1, float(t1 - t0)


def _ray_hexagon_path(origin: np.ndarray, direction: np.ndarray, box: Box) -> tuple[float, float, float] | None:
    p = origin - box.center
    radius = float(box.params.get("radius_cm", box.size[0] / 2.0))
    h = float(box.params.get("thickness_cm", box.size[2]))
    apothem = radius * float(np.sqrt(3.0)) / 2.0

    planes: list[tuple[np.ndarray, float]] = [
        (np.array([0.0, 0.0, 1.0]), h / 2.0),
        (np.array([0.0, 0.0, -1.0]), h / 2.0),
    ]
    for k in range(6):
        alpha = np.pi / 6.0 + k * (np.pi / 3.0)
        planes.append((np.array([float(np.cos(alpha)), float(np.sin(alpha)), 0.0]), apothem))

    hit = _ray_halfspaces_intersection(p, direction, planes)
    if hit is None:
        return None
    t0, t1 = hit
    return t0, t1, float(t1 - t0)


def ray_element_path(
    origin: np.ndarray,
    direction: np.ndarray,
    box: Box,
) -> tuple[float, float, float] | None:
    """Devuelve `(t_enter, t_exit, path_cm)` exactos dentro de cualquier centellador."""

    shape = str(getattr(box, "shape", "box")).lower()
    if shape == "box":
        hit = ray_box_intersection(origin, direction, box)
        if hit is None:
            return None
        return hit[0], hit[1], float(hit[1] - hit[0])
    if shape == "triangular_bar":
        return _ray_triangular_bar_path(origin, direction, box)
    if shape == "tube":
        return _ray_tube_path(origin, direction, box)
    if shape == "pyramid":
        return _ray_pyramid_path(origin, direction, box)
    if shape == "hexagon":
        return _ray_hexagon_path(origin, direction, box)
    raise ValueError(f"Forma de centellador desconocida: {shape!r}")


def ray_element_intersection(
    origin: np.ndarray,
    direction: np.ndarray,
    box: Box,
) -> tuple[float, float] | None:
    """Devuelve `(t_enter, t_exit)` en cm o `None` si el rayo no toca el elemento."""

    hit = ray_element_path(origin, direction, box)
    if hit is None:
        return None
    return hit[0], hit[1]


def element_volume_cm3(box: Box) -> float:
    """Volumen analítico exacto en cm³ del centellador según su forma."""

    shape = str(getattr(box, "shape", "box")).lower()
    if shape == "box":
        return float(np.prod(box.size))
    if shape == "triangular_bar":
        w = float(box.params.get("width_cm", box.size[1]))
        h = float(box.params.get("thickness_cm", box.size[2]))
        l = float(box.params.get("length_cm", box.size[0]))
        return float(0.5 * w * h * l)
    if shape == "tube":
        r = float(box.params.get("radius_cm", 1.0))
        r_in = float(box.params.get("inner_radius_cm", 0.0))
        l = float(box.params.get("length_cm", box.size[0]))
        return float(np.pi * max(r * r - r_in * r_in, 0.0) * l)
    if shape == "pyramid":
        wb = float(box.params.get("base_cm", box.size[0]))
        wt = float(box.params.get("top_cm", 0.0))
        h = float(box.params.get("height_cm", box.size[2]))
        return float((h / 3.0) * (wb * wb + wb * wt + wt * wt))
    if shape == "hexagon":
        r = float(box.params.get("radius_cm", box.size[0] / 2.0))
        h = float(box.params.get("thickness_cm", box.size[2]))
        return float((1.5 * np.sqrt(3.0)) * r * r * h)
    return float(np.prod(box.size))
