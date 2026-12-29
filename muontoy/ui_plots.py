"""Presets, utilidades de análisis y gráficas interactivas Plotly para 6 geometrías de centelladores."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import load_config
from .tracking import reconstruct_track

LAYER_COLORS = ["#1D4ED8", "#0D9488", "#6D28D9", "#D97706", "#BE123C", "#0F766E"]
PRIMARY_BLUE = "#1A365D"
ACCENT_BLUE = "#2B6CB0"
ACCENT_TEAL = "#0D9488"
ACCENT_AMBER = "#D97706"
ACCENT_RED = "#C53030"
ACCENT_GREEN = "#15803D"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SHAPE_LABELS: dict[str, str] = {
    "bars": "Barras rectangulares (X-Y)",
    "triangular_bars": "Barras triangulares intercaladas",
    "tubes": "Tubos / cilindros",
    "pyramids": "Pirámides / troncos (cuadrícula)",
    "hexagons": "Prismas hexagonales (panal)",
    "tiles": "Baldosas cuadradas (tiles)",
}


def get_presets() -> dict[str, dict[str, Any]]:
    """Devuelve 7 escenarios preconfigurados para comparar geometrías de centelladores."""

    bars_cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    bars_cfg["run"]["n_events"] = 500
    bars_cfg["source"]["cos_power"] = 2.0
    bars_cfg["energy_loss"]["model"] = "landau"
    bars_cfg["lead_shield"]["enabled"] = False

    tri_cfg = load_config(PROJECT_ROOT / "configs" / "triangular_bars.yaml")
    tri_cfg["run"]["n_events"] = 500

    tube_cfg = load_config(PROJECT_ROOT / "configs" / "tubes.yaml")
    tube_cfg["run"]["n_events"] = 500

    pyr_cfg = load_config(PROJECT_ROOT / "configs" / "pyramids.yaml")
    pyr_cfg["run"]["n_events"] = 500

    hex_cfg = load_config(PROJECT_ROOT / "configs" / "hexagons.yaml")
    hex_cfg["run"]["n_events"] = 500

    tiles_cfg = load_config(PROJECT_ROOT / "configs" / "tiles.yaml")
    tiles_cfg["run"]["n_events"] = 500
    tiles_cfg["energy_loss"]["model"] = "landau"
    tiles_cfg["lead_shield"]["enabled"] = False

    beam_cfg = load_config(PROJECT_ROOT / "configs" / "beam.yaml")
    beam_cfg["run"]["n_events"] = 300
    beam_cfg["energy_loss"]["model"] = "landau"
    beam_cfg["lead_shield"]["enabled"] = False

    return {
        "barras": {
            "label": "Barras rectangulares (X-Y-X-Y)",
            "description": "Cuatro capas cruzadas de 5 barras de plástico EJ-200 con lectura SiPM en ambos extremos y flujo cósmico cos²θ.",
            "config": bars_cfg,
        },
        "triangulos": {
            "label": "Barras triangulares intercaladas",
            "description": "Arreglo compacto tipo MURAVES/MINOS: triángulos isósceles alternados arriba y abajo para eliminar zonas muertas y mejorar la posición por reparto de luz.",
            "config": tri_cfg,
        },
        "tubos": {
            "label": "Tubos cilíndricos (X-Y-X-Y)",
            "description": "Varillas cilíndricas (o tubos huecos configurables) donde la longitud de trayectoria depende de qué tan cerca del eje pasa el muón.",
            "config": tube_cfg,
        },
        "piramides": {
            "label": "Pirámides truncadas (3x3)",
            "description": "Cuadrícula 3x3 de troncos de pirámide que permiten estudiar cómo cambia la energía depositada con la altura y el ángulo de entrada.",
            "config": pyr_cfg,
        },
        "hexagonos": {
            "label": "Panal hexagonal (3x3)",
            "description": "Prismas hexagonales regulares empacados en panal para maximizar la cobertura 2D con menor distancia promedio entre centros.",
            "config": hex_cfg,
        },
        "tiles": {
            "label": "Baldosas cuadradas (tiles 3x3)",
            "description": "Cuadrícula plana 3x3 de baldosas de 10x10x1 cm³ con un SiPM en la cara superior.",
            "config": tiles_cfg,
        },
        "haz": {
            "label": "Haz de calibración (4 GeV vertical)",
            "description": "Todos los muones entran derechos por el centro a 4 GeV para verificar energía depositada, señal SiPM y resolución sin dispersión angular.",
            "config": beam_cfg,
        },
    }


def _events_to_columns(events: list[Any] | dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Convierte una lista de `Event` o un diccionario NPZ a arreglos homogéneos."""
    if isinstance(events, dict):
        def _arr(key: str, default_dtype: Any = float) -> np.ndarray:
            if key in events:
                return np.asarray(events[key])
            if f"event_{key}" in events:
                return np.asarray(events[f"event_{key}"])
            return np.asarray([], dtype=default_dtype)

        return {
            "event_id": _arr("event_id", int),
            "energy_gev": _arr("energy_gev", float),
            "theta_deg": _arr("theta_deg", float),
            "triggered": _arr("triggered", bool).astype(bool),
            "total_edep_mev": _arr("total_edep_mev", float),
            "total_n_fired": _arr("total_n_fired", float),
            "angular_error_deg": _arr("angular_error_deg", float),
        }

    if not events:
        return {
            "event_id": np.asarray([], dtype=int),
            "energy_gev": np.asarray([], dtype=float),
            "theta_deg": np.asarray([], dtype=float),
            "triggered": np.asarray([], dtype=bool),
            "total_edep_mev": np.asarray([], dtype=float),
            "total_n_fired": np.asarray([], dtype=float),
            "angular_error_deg": np.asarray([], dtype=float),
        }

    return {
        "event_id": np.array([int(e.event_id) for e in events]),
        "energy_gev": np.array([float(e.energy_gev) for e in events]),
        "theta_deg": np.array([float(e.theta_deg) for e in events]),
        "triggered": np.array([bool(e.triggered) for e in events]),
        "total_edep_mev": np.array([float(e.total_edep_mev) for e in events]),
        "total_n_fired": np.array([float(e.total_n_fired) for e in events]),
        "angular_error_deg": np.array([float(e.angular_error_deg) for e in events]),
    }


def _base_layout(title: str, xaxis_title: str = "", yaxis_title: str = "", height: int = 380) -> dict[str, Any]:
    return dict(
        title=dict(text=title, x=0.0, xanchor="left", y=0.97, yanchor="top", font=dict(size=14, color=PRIMARY_BLUE)),
        xaxis=dict(title=xaxis_title, automargin=True),
        yaxis=dict(title=yaxis_title, automargin=True),
        height=height,
        template="plotly_white",
        margin=dict(l=64, r=36, t=64, b=88),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )


def _empty_figure(title: str, message: str, height: int = 340) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False, font=dict(size=13, color="#64748B"))
    fig.update_layout(**_base_layout(title, height=height))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _cuboid_mesh(
    center: np.ndarray,
    size: np.ndarray,
    color: str,
    opacity: float,
    name: str,
    hovertext: str,
    showlegend: bool = False,
) -> go.Mesh3d:
    low = np.asarray(center, dtype=float) - np.asarray(size, dtype=float) / 2.0
    high = np.asarray(center, dtype=float) + np.asarray(size, dtype=float) / 2.0
    lx, ly, lz = low
    hx, hy, hz = high
    return go.Mesh3d(
        x=[lx, hx, hx, lx, lx, hx, hx, lx],
        y=[ly, ly, hy, hy, ly, ly, hy, hy],
        z=[lz, lz, lz, lz, hz, hz, hz, hz],
        i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
        j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
        k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
        color=color,
        opacity=opacity,
        flatshading=True,
        name=name,
        legendgroup=name,
        showlegend=showlegend,
        hoverinfo="text",
        text=hovertext,
    )


def _triangular_prism_mesh(box: Any, color: str, opacity: float, name: str, hovertext: str, showlegend: bool) -> go.Mesh3d:
    axis = str(box.params.get("axis", "x")).lower()
    w = float(box.params.get("width_cm", box.size[1]))
    h = float(box.params.get("thickness_cm", box.size[2]))
    l = float(box.params.get("length_cm", box.size[0]))
    ori = 1.0 if int(box.params.get("orientation", 1)) >= 0 else -1.0
    cx, cy, cz = (float(v) for v in box.center)

    # Sección transversal: (-w/2, -ori*h/2), (w/2, -ori*h/2), (0, ori*h/2)
    cross = [(-w / 2.0, -ori * h / 2.0), (w / 2.0, -ori * h / 2.0), (0.0, ori * h / 2.0)]
    xs, ys, zs = [], [], []
    for u in (-l / 2.0, l / 2.0):
        for v, z in cross:
            if axis == "x":
                xs.append(cx + u)
                ys.append(cy + v)
                zs.append(cz + z)
            else:
                xs.append(cx + v)
                ys.append(cy + u)
                zs.append(cz + z)

    return go.Mesh3d(
        x=xs,
        y=ys,
        z=zs,
        i=[0, 3, 0, 0, 1, 1, 2, 2],
        j=[1, 5, 1, 4, 2, 5, 0, 3],
        k=[2, 4, 4, 3, 5, 4, 3, 5],
        color=color,
        opacity=opacity,
        flatshading=True,
        name=name,
        legendgroup=name,
        showlegend=showlegend,
        hoverinfo="text",
        text=hovertext,
    )


def _cylinder_mesh(box: Any, color: str, opacity: float, name: str, hovertext: str, showlegend: bool, n_seg: int = 16) -> go.Mesh3d:
    axis = str(box.params.get("axis", "x")).lower()
    r = float(box.params.get("radius_cm", 1.5))
    l = float(box.params.get("length_cm", box.size[0]))
    cx, cy, cz = (float(v) for v in box.center)
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)

    xs, ys, zs = [], [], []
    for u in (-l / 2.0, l / 2.0):
        for a in angles:
            v = r * float(np.cos(a))
            w = r * float(np.sin(a))
            if axis == "x":
                xs.append(cx + u)
                ys.append(cy + v)
                zs.append(cz + w)
            elif axis == "y":
                xs.append(cx + v)
                ys.append(cy + u)
                zs.append(cz + w)
            else:
                xs.append(cx + v)
                ys.append(cy + w)
                zs.append(cz + u)
    # Centros de ambas tapas
    for u in (-l / 2.0, l / 2.0):
        if axis == "x":
            xs.append(cx + u); ys.append(cy); zs.append(cz)
        elif axis == "y":
            xs.append(cx); ys.append(cy + u); zs.append(cz)
        else:
            xs.append(cx); ys.append(cy); zs.append(cz + u)

    c0 = 2 * n_seg
    c1 = 2 * n_seg + 1
    ti, tj, tk = [], [], []
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        # Lateral
        ti.extend([s, sn])
        tj.extend([sn, n_seg + sn])
        tk.extend([n_seg + s, n_seg + s])
        # Tapa inferior y superior
        ti.append(c0); tj.append(sn); tk.append(s)
        ti.append(c1); tj.append(n_seg + s); tk.append(n_seg + sn)

    return go.Mesh3d(
        x=xs, y=ys, z=zs, i=ti, j=tj, k=tk,
        color=color, opacity=opacity, flatshading=True,
        name=name, legendgroup=name, showlegend=showlegend,
        hoverinfo="text", text=hovertext,
    )


def _pyramid_mesh(box: Any, color: str, opacity: float, name: str, hovertext: str, showlegend: bool) -> go.Mesh3d:
    wb = float(box.params.get("base_cm", box.size[0]))
    wt = float(box.params.get("top_cm", 0.0))
    h = float(box.params.get("height_cm", box.size[2]))
    ori = 1.0 if int(box.params.get("orientation", 1)) >= 0 else -1.0
    cx, cy, cz = (float(v) for v in box.center)

    hb = wb / 2.0
    ht = wt / 2.0
    zb = cz - ori * h / 2.0
    zt = cz + ori * h / 2.0
    verts = [
        (cx - hb, cy - hb, zb),
        (cx + hb, cy - hb, zb),
        (cx + hb, cy + hb, zb),
        (cx - hb, cy + hb, zb),
        (cx - ht, cy - ht, zt),
        (cx + ht, cy - ht, zt),
        (cx + ht, cy + ht, zt),
        (cx - ht, cy + ht, zt),
    ]
    return go.Mesh3d(
        x=[v[0] for v in verts],
        y=[v[1] for v in verts],
        z=[v[2] for v in verts],
        i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
        j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
        k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
        color=color, opacity=opacity, flatshading=True,
        name=name, legendgroup=name, showlegend=showlegend,
        hoverinfo="text", text=hovertext,
    )


def _hex_prism_mesh(box: Any, color: str, opacity: float, name: str, hovertext: str, showlegend: bool) -> go.Mesh3d:
    r = float(box.params.get("radius_cm", box.size[0] / 2.0))
    h = float(box.params.get("thickness_cm", box.size[2]))
    cx, cy, cz = (float(v) for v in box.center)
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    xs, ys, zs = [], [], []
    for dz in (-h / 2.0, h / 2.0):
        for a in angles:
            xs.append(cx + r * float(np.cos(a)))
            ys.append(cy + r * float(np.sin(a)))
            zs.append(cz + dz)
    # Centros de tapas
    xs.extend([cx, cx]); ys.extend([cy, cy]); zs.extend([cz - h / 2.0, cz + h / 2.0])
    ti, tj, tk = [], [], []
    for s in range(6):
        sn = (s + 1) % 6
        ti.extend([s, sn])
        tj.extend([sn, 6 + sn])
        tk.extend([6 + s, 6 + s])
        ti.append(12); tj.append(sn); tk.append(s)
        ti.append(13); tj.append(6 + s); tk.append(6 + sn)

    return go.Mesh3d(
        x=xs, y=ys, z=zs, i=ti, j=tj, k=tk,
        color=color, opacity=opacity, flatshading=True,
        name=name, legendgroup=name, showlegend=showlegend,
        hoverinfo="text", text=hovertext,
    )


def _element_mesh(box: Any, color: str, opacity: float, name: str, hovertext: str, showlegend: bool) -> go.Mesh3d:
    shape = str(getattr(box, "shape", "box")).lower()
    if shape == "triangular_bar":
        return _triangular_prism_mesh(box, color, opacity, name, hovertext, showlegend)
    if shape == "tube":
        return _cylinder_mesh(box, color, opacity, name, hovertext, showlegend)
    if shape == "pyramid":
        return _pyramid_mesh(box, color, opacity, name, hovertext, showlegend)
    if shape == "hexagon":
        return _hex_prism_mesh(box, color, opacity, name, hovertext, showlegend)
    return _cuboid_mesh(box.center, box.size, color, opacity, name, hovertext, showlegend=showlegend)


def _clip_ray_segment(
    origin: np.ndarray,
    direction: np.ndarray,
    z_min: float,
    z_max: float,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray] | None:
    o = np.asarray(origin, dtype=float)
    d = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(d))
    if norm <= 1e-12:
        return None
    d = d / norm

    low = np.array([x_bounds[0], y_bounds[0], z_min], dtype=float)
    high = np.array([x_bounds[1], y_bounds[1], z_max], dtype=float)
    t_low, t_high = -np.inf, np.inf
    for axis in range(3):
        if abs(d[axis]) < 1e-9:
            if o[axis] < low[axis] or o[axis] > high[axis]:
                return None
        else:
            t1 = (low[axis] - o[axis]) / d[axis]
            t2 = (high[axis] - o[axis]) / d[axis]
            if t1 > t2:
                t1, t2 = t2, t1
            t_low = max(t_low, t1)
            t_high = min(t_high, t2)
    if t_high < t_low:
        return None
    return o + d * t_low, o + d * t_high


def summarize_activated_scintillators(event_hits: list[Any]) -> list[dict[str, Any]]:
    """Agrupa hits con señal (`n_fired > 0`) por `box_id` para no duplicar barras con 2 SiPMs."""
    by_box: dict[int, dict[str, Any]] = {}
    for h in event_hits:
        nf = int(getattr(h, "n_fired", 0))
        if nf <= 0:
            continue
        bid = int(h.box_id)
        if bid not in by_box:
            by_box[bid] = {
                "box_id": bid,
                "layer": str(h.layer),
                "layer_index": int(h.layer_index),
                "bar_index": int(h.bar_index),
                "edep_mev": float(h.edep_mev),
                "total_n_fired": nf,
                "n_dark": int(getattr(h, "n_dark", 0)),
                "min_time_ns": float(h.time_ns),
                "n_channels": 1,
            }
        else:
            rec = by_box[bid]
            rec["edep_mev"] = max(rec["edep_mev"], float(h.edep_mev))
            rec["total_n_fired"] += nf
            rec["n_dark"] += int(getattr(h, "n_dark", 0))
            rec["min_time_ns"] = min(rec["min_time_ns"], float(h.time_ns))
            rec["n_channels"] += 1

    items = list(by_box.values())
    items.sort(key=lambda r: (r["layer_index"], r["bar_index"]))
    return items


def filter_events_by_category(events: list[Any], category: str) -> list[Any]:
    """Filtra una lista de `Event` por categoría geométrica / de trigger."""
    cat = category.lower().strip()
    if cat == "con_senal":
        return [e for e in events if int(e.n_hits) > 0 or int(e.total_n_fired) > 0]
    if cat == "con_trigger":
        return [e for e in events if bool(e.triggered)]
    if cat == "cruzan_todas":
        return [e for e in events if bool(e.crosses_all_layers)]
    if cat == "detenidos_plomo":
        return [e for e in events if bool(e.stopped_in_lead)]
    return list(events)


def event_category_counts(events: list[Any]) -> dict[str, int]:
    """Calcula conteos exactos por categoría para mostrar en los selectores de la UI."""
    cats = ["con_trigger", "con_senal", "cruzan_todas", "detenidos_plomo", "todos"]
    return {cat: len(filter_events_by_category(events, cat)) for cat in cats}


def _event_status_label(event: Any) -> str:
    if bool(event.stopped_in_lead):
        return "Detenido en plomo"
    if bool(event.crosses_all_layers) and bool(event.triggered):
        return "Cruza todas las capas (trigger)"
    if bool(event.triggered):
        return "Trigger activado"
    if int(event.n_hits) > 0:
        return "Señal parcial (sin trigger)"
    return "No tocó el detector"


def _add_detector_geometry_traces(
    fig: go.Figure,
    boxes: list[Any],
    config: dict[str, Any],
    hit_box_ids: set[int] | None = None,
    has_highlight: bool = False,
) -> tuple[float, float, float, float, float, float]:
    hit_ids = hit_box_ids or set()
    layer_order: list[str] = []
    for b in boxes:
        if b.layer not in layer_order:
            layer_order.append(b.layer)
    layer_color_map = {name: LAYER_COLORS[idx % len(LAYER_COLORS)] for idx, name in enumerate(layer_order)}
    shown_layers: set[str] = set()
    shown_hit_legend = False

    for box in boxes:
        is_hit = box.id in hit_ids
        if is_hit:
            color = "#EF4444"
            opacity = 0.90
            legend_name = "Centellador activado"
            show_leg = not shown_hit_legend
            shown_hit_legend = True
        else:
            color = layer_color_map[box.layer]
            opacity = 0.16 if has_highlight else 0.48
            legend_name = f"Capa {box.layer}"
            show_leg = box.layer not in shown_layers
            shown_layers.add(box.layer)

        shape_name = getattr(box, "shape", "box")
        extra = ""
        if shape_name == "tube" and float(box.params.get("inner_radius_cm", 0.0)) > 0:
            extra = f"<br>Radio ext/int: {box.params['radius_cm']:.2f} / {box.params['inner_radius_cm']:.2f} cm"
        elif shape_name == "pyramid":
            extra = f"<br>Base/tope: {box.params.get('base_cm', 0):.1f} / {box.params.get('top_cm', 0):.1f} cm"
        elif shape_name == "hexagon":
            extra = f"<br>Radio hex: {box.params.get('radius_cm', 0):.2f} cm"

        hover = (
            f"<b>Capa {box.layer}</b> · Elem #{box.bar_index} ({shape_name})<br>"
            f"Centro: ({box.center[0]:.1f}, {box.center[1]:.1f}, {box.center[2]:.1f}) cm{extra}"
        )
        if is_hit:
            hover += "<br><b>Activado por este evento</b>"

        fig.add_trace(_element_mesh(box, color, opacity, legend_name, hover, showlegend=show_leg))

    xs = [float(b.center[0] - b.size[0] / 2.0) for b in boxes] + [float(b.center[0] + b.size[0] / 2.0) for b in boxes]
    ys = [float(b.center[1] - b.size[1] / 2.0) for b in boxes] + [float(b.center[1] + b.size[1] / 2.0) for b in boxes]
    zs = [float(b.center[2] - b.size[2] / 2.0) for b in boxes] + [float(b.center[2] + b.size[2] / 2.0) for b in boxes]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    z_min, z_max = min(zs), max(zs)

    lead_cfg = config.get("lead_shield", {})
    if lead_cfg.get("enabled", False) and float(lead_cfg.get("thickness_cm", 0.0)) > 0:
        lead_t = float(lead_cfg.get("thickness_cm", 2.0))
        lead_z = float(lead_cfg.get("z_cm", 0.5 * (z_min + z_max)))
        lead_center = np.array([0.5 * (x_min + x_max), 0.5 * (y_min + y_max), lead_z])
        lead_size = np.array([max(x_max - x_min, 1.0), max(y_max - y_min, 1.0), lead_t])
        fig.add_trace(
            _cuboid_mesh(
                lead_center,
                lead_size,
                color="#475569",
                opacity=0.28,
                name=f"Placa de plomo ({lead_t:g} cm)",
                hovertext=f"<b>Blindaje de plomo (Pb)</b><br>Espesor: {lead_t:g} cm<br>Altura z: {lead_z:g} cm",
                showlegend=True,
            )
        )

    sipm_pts = [pos for b in boxes for pos in b.sipm_positions]
    if sipm_pts:
        arr = np.asarray(sipm_pts, dtype=float)
        fig.add_trace(
            go.Scatter3d(
                x=arr[:, 0], y=arr[:, 1], z=arr[:, 2],
                mode="markers",
                marker=dict(size=2.6, color="#111827"),
                name="Sensores SiPM",
                hoverinfo="text",
                text=[f"SiPM ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) cm" for p in arr],
            )
        )

    return x_min, x_max, y_min, y_max, z_min, z_max


def make_detector_3d_figure(
    boxes: list[Any],
    config: dict[str, Any],
    event: Any | None = None,
    event_hits: list[Any] | None = None,
) -> go.Figure:
    """Crea un visor 3D rotatorio del detector (cualquiera de las 6 formas) y evento opcional."""
    fig = go.Figure()
    if not boxes:
        return _empty_figure("Telescopio 3D", "No hay capas configuradas en el detector.", height=500)

    hit_box_ids = {int(h.box_id) for h in (event_hits or []) if int(h.n_fired) > 0}
    has_event = event is not None
    boxes_by_id = {b.id: b for b in boxes}

    x_min, x_max, y_min, y_max, z_min, z_max = _add_detector_geometry_traces(
        fig, boxes, config, hit_box_ids=hit_box_ids, has_highlight=has_event
    )

    if event is not None:
        z_top_plot = z_max + 10.0
        z_bot_plot = z_min - 10.0
        seg = _clip_ray_segment(
            np.array([event.x_cm, event.y_cm, event.z_cm]),
            np.array([event.dx, event.dy, event.dz]),
            z_bot_plot,
            z_top_plot,
            (x_min - 25.0, x_max + 25.0),
            (y_min - 25.0, y_max + 25.0),
        )
        if seg is not None:
            p_a, p_b = seg
            scints = summarize_activated_scintillators(event_hits or [])
            scint_lines = (
                "<br>".join(f"- {s['layer']} #{s['bar_index']}: {s['edep_mev']:.2f} MeV, {s['total_n_fired']} p.e." for s in scints)
                if scints
                else "- Ningún centellador activado"
            )
            fig.add_trace(
                go.Scatter3d(
                    x=[p_a[0], p_b[0]], y=[p_a[1], p_b[1]], z=[p_a[2], p_b[2]],
                    mode="lines",
                    line=dict(color=ACCENT_GREEN, width=5),
                    name="Trayectoria real del muón",
                    hoverinfo="text",
                    text=(
                        f"<b>Muón #{event.event_id}</b> ({_event_status_label(event)})<br>"
                        f"Energía: {event.energy_gev:.2f} GeV · θ real: {event.theta_deg:.2f}°<br>"
                        f"<b>Centelladores activados ({len(scints)}):</b><br>{scint_lines}"
                    ),
                )
            )

        active_hits = [h for h in (event_hits or []) if int(h.n_fired) > 0]
        if active_hits:
            fig.add_trace(
                go.Scatter3d(
                    x=[float(h.x_cm) for h in active_hits],
                    y=[float(h.y_cm) for h in active_hits],
                    z=[float(h.z_cm) for h in active_hits],
                    mode="markers",
                    marker=dict(size=6.5, color="#F59E0B", symbol="diamond", line=dict(color="#111827", width=1)),
                    name="Impactos registrados",
                    hoverinfo="text",
                    text=[
                        f"<b>Hit {h.layer} #{h.bar_index}</b><br>{h.edep_mev:.2f} MeV · {h.n_fired} p.e. · {h.time_ns:.2f} ns"
                        for h in active_hits
                    ],
                )
            )

        if event_hits:
            track = reconstruct_track(event_hits, boxes_by_id)
            if track is not None:
                fig.add_trace(
                    go.Scatter3d(
                        x=[track.x0_cm + track.mx * z_top_plot, track.x0_cm + track.mx * z_bot_plot],
                        y=[track.y0_cm + track.my * z_top_plot, track.y0_cm + track.my * z_bot_plot],
                        z=[z_top_plot, z_bot_plot],
                        mode="lines",
                        line=dict(color=ACCENT_RED, width=4, dash="dash"),
                        name="Traza reconstruida",
                        hoverinfo="text",
                        text=f"<b>Ajuste lineal</b><br>θ reco: {track.theta_deg:.2f}°<br>χ²: {track.chi2:.2f}",
                    )
                )

    title = (
        f"Telescopio 3D — Evento #{event.event_id}"
        if event is not None
        else "Geometría 3D del telescopio (arrastra para rotar)"
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=PRIMARY_BLUE)),
        height=520,
        template="plotly_white",
        margin=dict(l=0, r=0, t=44, b=0),
        legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5),
        scene=dict(
            xaxis_title="X [cm]",
            yaxis_title="Y [cm]",
            zaxis_title="Z [cm]",
            aspectmode="data",
            bgcolor="#F8FAFC",
            camera=dict(eye=dict(x=1.55, y=-1.55, z=0.85)),
        ),
    )
    return fig


def make_multi_track_3d_figure(
    boxes: list[Any],
    config: dict[str, Any],
    events: list[Any],
    hits: list[Any],
    max_tracks: int = 40,
    highlighted_event_id: int | None = None,
) -> go.Figure:
    """Visor 3D multi-traza: hover o clic en cualquier traza para resaltar sus centelladores."""
    fig = go.Figure()
    if not boxes:
        return _empty_figure("Telescopio 3D", "No hay capas configuradas en el detector.", height=500)

    boxes_by_id = {b.id: b for b in boxes}
    hits_by_event: dict[int, list[Any]] = {}
    for h in hits:
        hits_by_event.setdefault(int(h.event_id), []).append(h)

    highlighted_event = None
    highlighted_hits: list[Any] = []
    if highlighted_event_id is not None:
        for e in events:
            if int(e.event_id) == int(highlighted_event_id):
                highlighted_event = e
                highlighted_hits = hits_by_event.get(int(highlighted_event_id), [])
                break

    hit_box_ids = {int(h.box_id) for h in highlighted_hits if int(h.n_fired) > 0}
    x_min, x_max, y_min, y_max, z_min, z_max = _add_detector_geometry_traces(
        fig, boxes, config, hit_box_ids=hit_box_ids, has_highlight=(highlighted_event is not None)
    )

    ordered = sorted(
        events,
        key=lambda e: (
            0 if (highlighted_event_id is not None and int(e.event_id) == int(highlighted_event_id)) else 1,
            0 if bool(e.triggered) else 1,
            0 if int(e.n_hits) > 0 else 1,
            int(e.event_id),
        ),
    )
    selected = ordered[: max(1, int(max_tracks))]
    z_top_plot, z_bot_plot = z_max + 8.0, z_min - 8.0
    x_bounds, y_bounds = (x_min - 20.0, x_max + 20.0), (y_min - 20.0, y_max + 20.0)

    shown_status: set[str] = set()
    n_drawn = 0
    for ev in selected:
        eid = int(ev.event_id)
        is_hl = highlighted_event_id is not None and eid == int(highlighted_event_id)
        ev_hits = hits_by_event.get(eid, [])
        seg = _clip_ray_segment(
            np.array([ev.x_cm, ev.y_cm, ev.z_cm]),
            np.array([ev.dx, ev.dy, ev.dz]),
            z_bot_plot,
            z_top_plot,
            x_bounds,
            y_bounds,
        )
        if seg is None:
            continue
        p_a, p_b = seg
        ts = np.linspace(0.0, 1.0, 9)
        pts = p_a[None, :] + ts[:, None] * (p_b - p_a)[None, :]

        if is_hl:
            color, width, opacity, leg_group = "#F59E0B", 7, 1.0, "Traza seleccionada"
        elif bool(ev.stopped_in_lead):
            color, width, opacity, leg_group = "#7C3AED", 2.8, 0.78, "Detenida en plomo"
        elif bool(ev.triggered):
            color, width, opacity, leg_group = ACCENT_GREEN, 3.0, 0.78, "Trigger activado"
        elif int(ev.n_hits) > 0:
            color, width, opacity, leg_group = "#2563EB", 2.2, 0.58, "Señal parcial"
        else:
            color, width, opacity, leg_group = "#94A3B8", 1.8, 0.42, "Sin trigger"

        show_leg = leg_group not in shown_status
        shown_status.add(leg_group)

        scints = summarize_activated_scintillators(ev_hits)
        if scints:
            scint_txt = "<br>".join(f"- {s['layer']} #{s['bar_index']}: {s['edep_mev']:.2f} MeV, {s['total_n_fired']} p.e." for s in scints[:8])
            if len(scints) > 8:
                scint_txt += f"<br>... (+{len(scints) - 8} más)"
        else:
            scint_txt = "- Ningún centellador activado"

        hover_txt = (
            f"<b>Muón #{eid}</b> — {_event_status_label(ev)}<br>"
            f"Energía: {ev.energy_gev:.2f} GeV · θ real: {ev.theta_deg:.1f}°<br>"
            f"Total: {ev.total_n_fired:,} p.e.<br>"
            f"<b>Centelladores activados ({len(scints)}):</b><br>{scint_txt}<br>"
            f"<i>Haz clic para resaltar y fijar</i>"
        )
        fig.add_trace(
            go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="lines+markers",
                line=dict(color=color, width=width),
                marker=dict(size=2.0 if not is_hl else 3.2, color=color, opacity=0.05 if not is_hl else 0.85),
                opacity=opacity,
                name=leg_group,
                legendgroup=leg_group,
                showlegend=show_leg,
                customdata=[eid] * len(pts),
                hoverinfo="text",
                hovertext=[hover_txt] * len(pts),
            )
        )
        n_drawn += 1

    if highlighted_event is not None:
        active_hits = [h for h in highlighted_hits if int(h.n_fired) > 0]
        if active_hits:
            fig.add_trace(
                go.Scatter3d(
                    x=[float(h.x_cm) for h in active_hits],
                    y=[float(h.y_cm) for h in active_hits],
                    z=[float(h.z_cm) for h in active_hits],
                    mode="markers",
                    marker=dict(size=6.5, color="#F59E0B", symbol="diamond", line=dict(color="#111827", width=1)),
                    name="Impactos del evento resaltado",
                    hoverinfo="text",
                    text=[f"<b>Hit {h.layer} #{h.bar_index}</b><br>{h.edep_mev:.2f} MeV · {h.n_fired} p.e. · {h.time_ns:.2f} ns" for h in active_hits],
                )
            )
        track = reconstruct_track(highlighted_hits, boxes_by_id)
        if track is not None:
            fig.add_trace(
                go.Scatter3d(
                    x=[track.x0_cm + track.mx * z_top_plot, track.x0_cm + track.mx * z_bot_plot],
                    y=[track.y0_cm + track.my * z_top_plot, track.y0_cm + track.my * z_bot_plot],
                    z=[z_top_plot, z_bot_plot],
                    mode="lines",
                    line=dict(color=ACCENT_RED, width=4, dash="dash"),
                    name="Traza reconstruida",
                    hoverinfo="text",
                    text=f"<b>Ajuste lineal</b><br>θ reco: {track.theta_deg:.2f}°<br>χ²: {track.chi2:.2f}",
                )
            )

    title = f"Visor 3D — {n_drawn} traza(s) visibles"
    if highlighted_event is not None:
        title += f" · Resaltado: Muón #{highlighted_event.event_id}"

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=PRIMARY_BLUE)),
        height=520,
        template="plotly_white",
        margin=dict(l=0, r=0, t=44, b=0),
        legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5),
        scene=dict(
            xaxis_title="X [cm]",
            yaxis_title="Y [cm]",
            zaxis_title="Z [cm]",
            aspectmode="data",
            bgcolor="#F8FAFC",
            camera=dict(eye=dict(x=1.55, y=-1.55, z=0.85)),
        ),
    )
    return fig


def make_edep_figure(events: list[Any] | dict[str, np.ndarray]) -> go.Figure:
    cols = _events_to_columns(events)
    edep = cols["total_edep_mev"]
    valid = edep[np.isfinite(edep) & (edep > 0)]
    if valid.size == 0:
        return _empty_figure("Energía depositada en el plástico", "Ningún evento depositó energía en esta corrida.")
    mean_val, med_val = float(np.mean(valid)), float(np.median(valid))
    fig = go.Figure(go.Histogram(x=valid, nbinsx=35, marker_color=ACCENT_BLUE, opacity=0.85, name="Eventos"))
    fig.add_vline(x=mean_val, line_dash="solid", line_color=ACCENT_RED)
    fig.add_vline(x=med_val, line_dash="dash", line_color=ACCENT_AMBER)
    fig.add_annotation(x=mean_val, y=0.97, xref="x", yref="paper", text=f"Media: {mean_val:.2f} MeV", showarrow=False, xanchor="left", bgcolor="rgba(255,255,255,0.88)", bordercolor=ACCENT_RED, borderwidth=1, font=dict(size=11, color=ACCENT_RED))
    fig.add_annotation(x=med_val, y=0.84, xref="x", yref="paper", text=f"Mediana: {med_val:.2f} MeV", showarrow=False, xanchor="left", bgcolor="rgba(255,255,255,0.88)", bordercolor=ACCENT_AMBER, borderwidth=1, font=dict(size=11, color=ACCENT_AMBER))
    fig.update_layout(**_base_layout("Energía depositada por evento", "Energía total [MeV]", "Cantidad de eventos"))
    return fig


def make_pe_figure(events: list[Any] | dict[str, np.ndarray]) -> go.Figure:
    cols = _events_to_columns(events)
    pe = cols["total_n_fired"]
    if pe.size == 0:
        return _empty_figure("Señal luminosa del SiPM", "No hay eventos disponibles.")
    n_zero = int(np.sum(pe <= 0))
    pct_zero = 100.0 * n_zero / pe.size
    positive = pe[pe > 0]
    if positive.size == 0:
        return _empty_figure("Señal luminosa del SiPM", "Todos los eventos registraron 0 p.e.")
    fig = go.Figure(go.Histogram(x=positive, nbinsx=40, marker_color=ACCENT_TEAL, opacity=0.85, name="Eventos con señal (>0 p.e.)"))
    fig.add_annotation(text=f"{pct_zero:.1f}% de eventos ({n_zero}) sin señal", xref="paper", yref="paper", x=0.99, y=0.96, xanchor="right", yanchor="top", showarrow=False, bgcolor="#F1F5F9", bordercolor="#CBD5E1", borderwidth=1, font=dict(size=11, color=PRIMARY_BLUE))
    fig.update_layout(**_base_layout("Señal eléctrica en los SiPM", "Microceldas disparadas [p.e.]", "Cantidad de eventos"))
    return fig


def make_energy_vs_pe_figure(events: list[Any] | dict[str, np.ndarray]) -> go.Figure:
    cols = _events_to_columns(events)
    edep, pe, trig = cols["total_edep_mev"], cols["total_n_fired"], cols["triggered"]
    eid, en, th = cols["event_id"], cols["energy_gev"], cols["theta_deg"]
    mask = np.isfinite(edep) & np.isfinite(pe) & (edep > 0)
    if not np.any(mask):
        return _empty_figure("Energía depositada vs. señal SiPM", "No hay eventos con depósito de energía.")
    fig = go.Figure()
    for label, flag, color in [("Sin trigger", False, "#94A3B8"), ("Con trigger", True, ACCENT_BLUE)]:
        m = mask & (trig == flag)
        if np.any(m):
            hover = [f"Evento #{int(i)}<br>E muón: {e:.1f} GeV<br>θ: {t:.1f}°<br>Depósito: {d:.2f} MeV<br>Señal: {p:.0f} p.e." for i, e, t, d, p in zip(eid[m], en[m], th[m], edep[m], pe[m])]
            fig.add_trace(go.Scatter(x=edep[m], y=pe[m], mode="markers", marker=dict(size=6, color=color, opacity=0.72), name=label, hoverinfo="text", text=hover))
    fig.update_layout(**_base_layout("Energía depositada vs. señal SiPM", "Energía depositada [MeV]", "Microceldas disparadas [p.e.]"))
    return fig


def make_theta_figure(events: list[Any] | dict[str, np.ndarray], config: dict[str, Any] | None = None) -> go.Figure:
    cols = _events_to_columns(events)
    theta, trig = cols["theta_deg"], cols["triggered"]
    valid = np.isfinite(theta)
    if not np.any(valid):
        return _empty_figure("Distribución angular cenital (θ)", "No hay ángulos registrados.")
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=theta[valid], nbinsx=30, marker_color="#94A3B8", opacity=0.55, name="Todos los muones"))
    if np.any(valid & trig):
        fig.add_trace(go.Histogram(x=theta[valid & trig], nbinsx=30, marker_color=ACCENT_BLUE, opacity=0.80, name="Con trigger"))
    if config is not None and str(config.get("source", {}).get("kind", "cosmic")).lower() == "cosmic":
        n_pow = float(config["source"].get("cos_power", 2.0))
        th_vals = theta[valid]
        t_min, t_max = 0.0, max(float(np.max(th_vals)), 10.0)
        grid_deg = np.linspace(t_min, min(t_max, 89.9), 200)
        grid_rad = np.radians(grid_deg)
        pdf_deg = (n_pow + 1.0) * (np.cos(grid_rad) ** n_pow) * np.sin(grid_rad) * (np.pi / 180.0)
        bin_width = (t_max - t_min) / 30.0 if t_max > t_min else 1.0
        fig.add_trace(go.Scatter(x=grid_deg, y=pdf_deg * th_vals.size * bin_width, mode="lines", line=dict(color=ACCENT_RED, width=2.5), name=f"Teoría cos^{n_pow:g}(θ)·sin(θ)"))
    fig.update_layout(**_base_layout("Ángulo de llegada (θ = 0° es vertical)", "Ángulo cenital θ [°]", "Cantidad de eventos"), barmode="overlay")
    return fig


def make_hit_map_figure(hits: list[Any] | dict[str, np.ndarray], boxes: list[Any] | None = None) -> go.Figure:
    if isinstance(hits, dict):
        layer_idx = np.asarray(hits.get("hit_layer_index", hits.get("layer_index", [])), dtype=int)
        bar_idx = np.asarray(hits.get("hit_bar_index", hits.get("bar_index", [])), dtype=int)
        n_fired = np.asarray(hits.get("hit_n_fired", hits.get("n_fired", [])), dtype=float)
        layer_names_arr = hits.get("hit_layer", hits.get("layer", None))
    else:
        layer_idx = np.array([int(h.layer_index) for h in hits], dtype=int)
        bar_idx = np.array([int(h.bar_index) for h in hits], dtype=int)
        n_fired = np.array([float(h.n_fired) for h in hits], dtype=float)
        layer_names_arr = [str(h.layer) for h in hits]

    if boxes:
        layer_names: list[str] = []
        for b in boxes:
            if b.layer not in layer_names:
                layer_names.append(b.layer)
        n_layers = len(layer_names)
        n_bars = max((int(b.bar_index) for b in boxes), default=0) + 1
    elif layer_idx.size > 0:
        n_layers = int(np.max(layer_idx)) + 1
        n_bars = int(np.max(bar_idx)) + 1
        layer_names = [f"Capa {i}" for i in range(n_layers)]
        if layer_names_arr is not None:
            for li, ln in zip(layer_idx, layer_names_arr):
                if 0 <= int(li) < n_layers:
                    layer_names[int(li)] = str(ln)
    else:
        return _empty_figure("Mapa de impactos por capa", "Sin hits registrados en esta corrida.")

    matrix = np.zeros((n_layers, n_bars), dtype=int)
    for li, bi, nf in zip(layer_idx, bar_idx, n_fired):
        if nf > 0 and 0 <= int(li) < n_layers and 0 <= int(bi) < n_bars:
            matrix[int(li), int(bi)] += 1

    fig = go.Figure(data=go.Heatmap(z=matrix, x=[f"#{i}" for i in range(n_bars)], y=layer_names, colorscale="Blues", text=matrix, texttemplate="%{text}", hovertemplate="Capa %{y} · Elem %{x}<br>Hits: %{z}<extra></extra>"))
    fig.update_layout(**_base_layout("Mapa de calor de impactos", "Índice de elemento", "Capa del detector"))
    return fig


def make_angular_res_figure(events: list[Any] | dict[str, np.ndarray]) -> go.Figure:
    cols = _events_to_columns(events)
    err = cols["angular_error_deg"]
    valid = err[np.isfinite(err)]
    if valid.size == 0:
        return _empty_figure("Resolución angular (error 3D)", "No hubo suficientes eventos con al menos 2 puntos en X e Y.")
    mean_val, med_val = float(np.mean(valid)), float(np.median(valid))
    fig = go.Figure(go.Histogram(x=valid, nbinsx=30, marker_color=ACCENT_AMBER, opacity=0.85, name="Error Δψ"))
    fig.add_vline(x=mean_val, line_dash="solid", line_color=ACCENT_RED)
    fig.add_vline(x=med_val, line_dash="dash", line_color=PRIMARY_BLUE)
    fig.add_annotation(x=mean_val, y=0.97, xref="x", yref="paper", text=f"Media: {mean_val:.2f}°", showarrow=False, xanchor="left", bgcolor="rgba(255,255,255,0.88)", bordercolor=ACCENT_RED, borderwidth=1, font=dict(size=11, color=ACCENT_RED))
    fig.add_annotation(x=med_val, y=0.84, xref="x", yref="paper", text=f"Mediana: {med_val:.2f}°", showarrow=False, xanchor="left", bgcolor="rgba(255,255,255,0.88)", bordercolor=PRIMARY_BLUE, borderwidth=1, font=dict(size=11, color=PRIMARY_BLUE))
    fig.update_layout(**_base_layout("Precisión angular del telescopio", "Error angular 3D Δψ [°]", "Trazas reconstruidas"))
    return fig


def make_scan_figure(scan_data: dict[str, Any]) -> go.Figure:
    results = scan_data.get("results", [])
    param = scan_data.get("param_name", "parámetro")
    if not results:
        return _empty_figure(f"Barrido de {param}", "No hay puntos calculados.")
    vals = [r["param_value"] for r in results]
    rates = [r["weighted_rate_hz"] for r in results]
    rate_errs = [r.get("rate_uncertainty_hz") or 0.0 for r in results]
    res_deg = [r.get("mean_angular_resolution_deg") for r in results]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if any(r is not None for r in rates):
        fig.add_trace(go.Scatter(x=vals, y=[r if r is not None else np.nan for r in rates], error_y=dict(type="data", array=rate_errs, visible=True), mode="lines+markers", name="Tasa de detección [Hz]", line=dict(color=PRIMARY_BLUE, width=2.5), marker=dict(size=8)), secondary_y=False)
    if any(a is not None for a in res_deg):
        fig.add_trace(go.Scatter(x=vals, y=[a if a is not None else np.nan for a in res_deg], mode="lines+markers", name="Resolución angular [°]", line=dict(color=ACCENT_AMBER, width=2.5, dash="dash"), marker=dict(size=8, symbol="diamond")), secondary_y=True)
    fig.update_layout(**_base_layout(f"Compromiso diseño: Tasa vs. Nitidez al variar '{param}'", param, height=430))
    fig.update_layout(margin=dict(l=68, r=82, t=64, b=96))
    fig.update_yaxes(title_text="Tasa estimada [Hz]", automargin=True, secondary_y=False)
    fig.update_yaxes(title_text="Error angular medio [°] (menor = mejor)", automargin=True, secondary_y=True)
    return fig


def explain_summary_plain_language(summary: dict[str, Any], config: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    geom = SHAPE_LABELS.get(str(summary.get("geometry_kind", "bars")), str(summary.get("geometry_kind", "bars")))
    vol = float(summary.get("scintillator_volume_cm3", 0.0))
    notes.append(f"**Geometría evaluada:** {geom} con **{summary.get('n_boxes', 0)} elementos**, **{summary.get('n_sipm', 0)} SiPMs** y **{vol:,.0f} cm³** de plástico centellador.")

    rate = summary.get("weighted_rate_hz")
    if rate is not None:
        notes.append(f"**Ritmo de detección:** aproximadamente **{rate:.2f} muones/s** (~**{float(rate) * 60.0:.0f}/min**). De {summary['n_events']} muones simulados, {summary['n_cross_all_layers']} cruzaron todas las capas y **{summary['n_triggered']}** activaron el trigger.")
    else:
        notes.append(f"**Modo haz:** de {summary['n_events']} muones enviados hacia el centro, **{summary['n_triggered']}** activaron el trigger ({summary['n_cross_all_layers']} cruzaron todas las capas).")

    mean_pe = summary.get("mean_n_fired_per_channel")
    n_cells = int(config.get("sipm", {}).get("microcells", 18980))
    if mean_pe is not None and n_cells > 0:
        occ_pct = 100.0 * float(mean_pe) / n_cells
        estado = "en régimen **lineal**" if occ_pct < 15.0 else ("con **buen margen dinámico**" if occ_pct < 40.0 else "cerca de la **saturación**")
        notes.append(f"**Sensor SiPM:** promedio de **{mean_pe:.0f} de {n_cells:,} microceldas** disparadas por canal ({occ_pct:.1f}%), {estado}.")

    ang = summary.get("mean_angular_resolution_deg")
    if ang is not None:
        calidad = "muy buena nitidez" if ang < 5.0 else ("nitidez intermedia" if ang < 10.0 else "resolución gruesa; prueba separar más las capas")
        notes.append(f"**Resolución angular:** error medio 3D de **{ang:.2f}°** ({calidad}).")
    if int(summary.get("n_stopped_in_lead", 0)) > 0:
        notes.append(f"**Blindaje de plomo:** detuvo **{int(summary['n_stopped_in_lead'])}** muones de baja energía.")
    return notes


def list_saved_runs(results_dir: str | Path = "results") -> list[dict[str, Any]]:
    base = Path(results_dir)
    if not base.exists():
        return []
    runs: list[dict[str, Any]] = []
    for summary_path in base.glob("*/summary.json"):
        try:
            with summary_path.open("r", encoding="utf-8") as fh:
                summary = json.load(fh)
        except Exception:
            continue
        run_dir = summary_path.parent
        npz_path = run_dir / "events.npz"
        runs.append(
            {
                "name": run_dir.name,
                "path": str(run_dir),
                "summary_path": str(summary_path),
                "npz_path": str(npz_path) if npz_path.exists() else None,
                "mtime": summary_path.stat().st_mtime,
                "summary": summary,
            }
        )
    runs.sort(key=lambda item: item["mtime"], reverse=True)
    return runs


def build_history_row(entry: dict[str, Any]) -> dict[str, Any]:
    """Convierte una corrida del historial en una fila comparativa de geometrías."""
    cfg = entry["config"]
    s = entry["summary"]
    layers = cfg.get("detector", {}).get("layers", [])
    gap = abs(float(layers[1]["z_cm"]) - float(layers[0]["z_cm"])) if len(layers) >= 2 else 0.0
    rate = s.get("weighted_rate_hz")
    ang = s.get("mean_angular_resolution_deg")
    vol = s.get("scintillator_volume_cm3")
    geom_kind = str(s.get("geometry_kind", layers[0].get("kind", "bars") if layers else "bars"))
    return {
        "Ref": "Ref" if entry.get("is_reference") else "",
        "ID": f"#{entry['run_id']}",
        "Hora": entry["timestamp"],
        "Forma": geom_kind,
        "Vol. [cm³]": round(float(vol), 0) if vol is not None else None,
        "Elem": s.get("n_boxes"),
        "SiPM": s.get("n_sipm"),
        "Gap [cm]": round(gap, 1),
        "Muones": s.get("n_events"),
        "Triggers": s.get("n_triggered"),
        "Tasa [Hz]": round(float(rate), 3) if rate is not None else None,
        "Res. [°]": round(float(ang), 2) if ang is not None else None,
    }
