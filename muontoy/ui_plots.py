"""Presets, utilidades de análisis y gráficas interactivas Plotly para la app Streamlit."""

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
from .volcano import (
    GravimetryCoupling,
    ModularExposureEstimator,
    TimeOfFlightFilter,
    TopographicSurvey,
    calculate_rock_opacity,
)

# Paleta sobria y legible (alto contraste sobre fondo claro)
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
    """Devuelve 5 escenarios preconfigurados listos para simular en memoria."""

    base_default = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    base_beam = load_config(PROJECT_ROOT / "configs" / "beam.yaml")
    base_tiles = load_config(PROJECT_ROOT / "configs" / "tiles.yaml")

    # 1. Laboratorio estándar (cos²θ realista)
    lab_cfg = copy.deepcopy(base_default)
    lab_cfg["run"]["n_events"] = 400
    lab_cfg["source"]["cos_power"] = 2.0
    lab_cfg["energy_loss"]["model"] = "landau"
    lab_cfg["sipm"]["noise_enabled"] = True
    lab_cfg["sipm"]["temperature_c"] = 21.0
    lab_cfg["environmental_background"]["enabled"] = True
    lab_cfg["environmental_background"]["environment"] = "laboratory"
    lab_cfg["lead_shield"]["enabled"] = True
    lab_cfg["lead_shield"]["thickness_cm"] = 2.0
    lab_cfg["ml_filter"]["enabled"] = True
    lab_cfg["volcano_mode"]["enabled"] = False

    # 2. Volcán Cotopaxi con inclinación (+10°)
    # Nota: para ~800 m de roca E_min ≈ 450 GeV, por eso subimos el espectro del generador.
    coto_tilt_cfg = copy.deepcopy(lab_cfg)
    coto_tilt_cfg["run"]["n_events"] = 400
    coto_tilt_cfg["source"]["altitude_m"] = 4500.0
    coto_tilt_cfg["source"]["e_min_gev"] = 150.0
    coto_tilt_cfg["source"]["e_max_gev"] = 6000.0
    coto_tilt_cfg["sipm"]["temperature_c"] = -5.0
    coto_tilt_cfg["environmental_background"]["environment"] = "cotopaxi"
    coto_tilt_cfg["volcano_mode"]["enabled"] = True
    coto_tilt_cfg["volcano_mode"]["target"] = "cotopaxi"
    coto_tilt_cfg["volcano_mode"]["tilt_deg"] = 10.0
    coto_tilt_cfg["volcano_mode"]["rock_path_m"] = 800.0
    coto_tilt_cfg["volcano_mode"]["tof_filter"] = True
    coto_tilt_cfg["volcano_mode"]["fast_output_ps"] = 300.0

    # 3. Volcán Cotopaxi base plana profunda (2.5 km de roca)
    # E_min ≈ 6.5 TeV: la mayoría se absorbe, solo sobreviven muones ultraenergéticos.
    coto_base_cfg = copy.deepcopy(coto_tilt_cfg)
    coto_base_cfg["source"]["e_min_gev"] = 1000.0
    coto_base_cfg["source"]["e_max_gev"] = 15000.0
    coto_base_cfg["volcano_mode"]["tilt_deg"] = 0.0
    coto_base_cfg["volcano_mode"]["rock_path_m"] = 2500.0

    # 4. Haz vertical de calibración (4 GeV)
    beam_cfg = copy.deepcopy(base_beam)
    beam_cfg["run"]["n_events"] = 300
    beam_cfg["energy_loss"]["model"] = "landau"
    beam_cfg.setdefault("environmental_background", {"enabled": False, "environment": "laboratory"})
    beam_cfg["environmental_background"]["enabled"] = False
    beam_cfg.setdefault("lead_shield", {"enabled": False, "thickness_cm": 2.0, "z_cm": 15.0})
    beam_cfg["lead_shield"]["enabled"] = False
    beam_cfg.setdefault("ml_filter", {"enabled": False, "threshold": 0.5, "model_type": "deep_learning"})
    beam_cfg["ml_filter"]["enabled"] = False
    beam_cfg.setdefault("volcano_mode", {"enabled": False})
    beam_cfg["volcano_mode"]["enabled"] = False

    # 5. Detector de tiles (baldosas 3×3)
    tiles_cfg = copy.deepcopy(base_tiles)
    tiles_cfg["run"]["n_events"] = 500
    tiles_cfg["energy_loss"]["model"] = "landau"
    tiles_cfg.setdefault("environmental_background", {"enabled": False, "environment": "laboratory"})
    tiles_cfg["environmental_background"]["enabled"] = False
    tiles_cfg.setdefault("lead_shield", {"enabled": False, "thickness_cm": 2.0, "z_cm": 15.0})
    tiles_cfg["lead_shield"]["enabled"] = False
    tiles_cfg.setdefault("ml_filter", {"enabled": False, "threshold": 0.5, "model_type": "deep_learning"})
    tiles_cfg["ml_filter"]["enabled"] = False
    tiles_cfg.setdefault("volcano_mode", {"enabled": False})
    tiles_cfg["volcano_mode"]["enabled"] = False

    # 6. Volcán Cotopaxi 3D heterogéneo + barras triangulares + 3 placas Pb + Guan-2015
    coto_ml_cfg = load_config(PROJECT_ROOT / "configs" / "volcano_cotopaxi_ml.yaml")
    coto_ml_cfg["run"]["n_events"] = 300

    return {
        "laboratorio": {
            "label": "Laboratorio estándar (cos²θ)",
            "description": (
                "Telescopio de 4 capas de barras X–Y–X–Y en laboratorio (21 °C), "
                "flujo cósmico realista cos²θ, ruido SiPM MicroFC-60035, placa de plomo "
                "de 2 cm y filtro de Deep Learning."
            ),
            "config": lab_cfg,
        },
        "cotopaxi_ml_3d": {
            "label": "Cotopaxi 3D + Plomo ×3 + Guan-2015 (ML)",
            "description": (
                "Configuración completa para entrenar y evaluar el clasificador PyTorch: "
                "4 capas de barras triangulares intercaladas, 3 placas de plomo de 2 cm, "
                "flujo continuo Guan-2015 y volcán 3D heterogéneo."
            ),
            "config": coto_ml_cfg,
        },
        "cotopaxi_tilt": {
            "label": "Cotopaxi inclinado (+10°, 800 m roca)",
            "description": (
                "Telescopio ubicado en ladera a -5 °C apuntando hacia arriba (+10°) "
                "para cruzar ~800 m de andesita, con filtro ToF (Fast Output 300 ps) "
                "y fondo gamma volcánico del Cotopaxi."
            ),
            "config": coto_tilt_cfg,
        },
        "cotopaxi_base": {
            "label": "Cotopaxi base profunda (0°, 2.5 km roca)",
            "description": (
                "Caso extremo mirando casi horizontal a través de 2.5 km de roca densa "
                "(>6.5 TeV necesarios). Muestra por qué casi ningún muón logra atravesar "
                "la base plana sin inclinación."
            ),
            "config": coto_base_cfg,
        },
        "haz_calibracion": {
            "label": "Haz de calibración (4 GeV vertical)",
            "description": (
                "Todos los muones entran derechos por el centro a 4 GeV. Ideal para "
                "entender la respuesta del plástico centellador y la señal del SiPM "
                "sin dispersión angular."
            ),
            "config": beam_cfg,
        },
        "tiles": {
            "label": "Detector de baldosas (tiles 3×3)",
            "description": (
                "En lugar de barras cruzadas, cada capa usa una cuadrícula 3×3 de "
                "baldosas cuadradas de 10×10 cm² con un SiPM en la cara superior."
            ),
            "config": tiles_cfg,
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
        title=dict(
            text=title,
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
            font=dict(size=14, color=PRIMARY_BLUE),
        ),
        xaxis=dict(title=xaxis_title, automargin=True),
        yaxis=dict(title=yaxis_title, automargin=True),
        height=height,
        template="plotly_white",
        margin=dict(l=64, r=36, t=64, b=88),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )


def _empty_figure(title: str, message: str, height: int = 340) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color="#64748B"),
    )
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
    """Construye una caja 3D sólida mediante 12 triángulos explícitos."""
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


def _clip_ray_segment(
    origin: np.ndarray,
    direction: np.ndarray,
    z_min: float,
    z_max: float,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Calcula un segmento visible del rayo recortado a la caja ampliada del detector."""
    o = np.asarray(origin, dtype=float)
    d = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(d))
    if norm <= 1e-12:
        return None
    d = d / norm

    low = np.array([x_bounds[0], y_bounds[0], z_min], dtype=float)
    high = np.array([x_bounds[1], y_bounds[1], z_max], dtype=float)

    t_low = -np.inf
    t_high = np.inf
    for axis in range(3):
        if abs(d[axis]) < 1e-9:
            if o[axis] < low[axis] or o[axis] > high[axis]:
                # Fallback vertical si el rayo es horizontal fuera de la caja
                return None
        else:
            t1 = (low[axis] - o[axis]) / d[axis]
            t2 = (high[axis] - o[axis]) / d[axis]
            t_min_a, t_max_a = (t1, t2) if t1 <= t2 else (t2, t1)
            t_low = max(t_low, t_min_a)
            t_high = min(t_high, t_max_a)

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
            # edep_mev en Hit se guarda por barra para cada SiPM; tomar el máximo evita doble conteo
            rec["edep_mev"] = max(rec["edep_mev"], float(h.edep_mev))
            rec["total_n_fired"] += nf
            rec["n_dark"] += int(getattr(h, "n_dark", 0))
            rec["min_time_ns"] = min(rec["min_time_ns"], float(h.time_ns))
            rec["n_channels"] += 1

    items = list(by_box.values())
    items.sort(key=lambda r: (r["layer_index"], r["bar_index"]))
    return items


def filter_events_by_category(events: list[Any], category: str) -> list[Any]:
    """Filtra una lista de `Event` por una categoría semántica consistente."""
    cat = category.lower().strip()
    if cat == "con_senal":
        return [e for e in events if int(e.n_hits) > 0 or int(e.total_n_fired) > 0]
    if cat == "aceptados_ml":
        return [e for e in events if bool(e.triggered) and bool(e.ml_passed)]
    if cat == "rechazados_ml":
        return [
            e for e in events
            if (bool(e.triggered) or int(e.n_hits) > 0) and (not bool(e.ml_passed))
        ]
    if cat == "cruzan_todas":
        return [e for e in events if bool(e.crosses_all_layers)]
    if cat == "absorbidos":
        return [e for e in events if bool(e.stopped_in_lead) or bool(e.absorbed_in_volcano)]
    return list(events)


def event_category_counts(events: list[Any]) -> dict[str, int]:
    """Calcula los conteos exactos de cada categoría de eventos para mostrar en la UI."""
    cats = ["con_senal", "aceptados_ml", "rechazados_ml", "cruzan_todas", "absorbidos", "todos"]
    return {cat: len(filter_events_by_category(events, cat)) for cat in cats}


def _event_status_label(event: Any) -> str:
    if bool(event.stopped_in_lead):
        return "Detenido en plomo"
    if bool(event.absorbed_in_volcano):
        return "Absorbido en volcán"
    if bool(event.triggered) and bool(event.ml_passed):
        return "Aceptado (trigger + ML)"
    if bool(event.triggered) and not bool(event.ml_passed):
        return "Rechazado por ML (activó trigger)"
    if int(event.n_hits) > 0 and not bool(event.ml_passed):
        return "Rechazado por ML (señal parcial)"
    if int(event.n_hits) > 0:
        return "Señal parcial (sin trigger)"
    return "No tocó el detector"


def _triangular_prism_mesh(box: Any, color: str, opacity: float, name: str, hovertext: str, showlegend: bool) -> go.Mesh3d:
    axis = str(getattr(box, "params", {}).get("axis", "x")).lower()
    w = float(box.params.get("width_cm", box.size[1]))
    h = float(box.params.get("thickness_cm", box.size[2]))
    length = float(box.params.get("length_cm", box.size[0]))
    ori = 1.0 if int(box.params.get("orientation", 1)) >= 0 else -1.0
    cx, cy, cz = (float(v) for v in box.center)

    cross = [(-w / 2.0, -ori * h / 2.0), (w / 2.0, -ori * h / 2.0), (0.0, ori * h / 2.0)]
    xs, ys, zs = [], [], []
    for u in (-length / 2.0, length / 2.0):
        for v, z in cross:
            if axis == "x":
                xs.append(cx + u); ys.append(cy + v); zs.append(cz + z)
            else:
                xs.append(cx + v); ys.append(cy + u); zs.append(cz + z)

    return go.Mesh3d(
        x=xs, y=ys, z=zs,
        i=[0, 3, 0, 0, 1, 1, 2, 2],
        j=[1, 5, 1, 4, 2, 5, 0, 3],
        k=[2, 4, 4, 3, 5, 4, 3, 5],
        color=color, opacity=opacity, flatshading=True,
        name=name, legendgroup=name, showlegend=showlegend,
        hoverinfo="text", text=hovertext,
    )


def _cylinder_mesh(box: Any, color: str, opacity: float, name: str, hovertext: str, showlegend: bool, n_seg: int = 16) -> go.Mesh3d:
    axis = str(getattr(box, "params", {}).get("axis", "x")).lower()
    r = float(box.params.get("radius_cm", 1.5))
    length = float(box.params.get("length_cm", box.size[0]))
    cx, cy, cz = (float(v) for v in box.center)
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)

    xs, ys, zs = [], [], []
    for u in (-length / 2.0, length / 2.0):
        for a in angles:
            v = r * float(np.cos(a))
            w = r * float(np.sin(a))
            if axis == "x":
                xs.append(cx + u); ys.append(cy + v); zs.append(cz + w)
            elif axis == "y":
                xs.append(cx + v); ys.append(cy + u); zs.append(cz + w)
            else:
                xs.append(cx + v); ys.append(cy + w); zs.append(cz + u)
    for u in (-length / 2.0, length / 2.0):
        if axis == "x":
            xs.append(cx + u); ys.append(cy); zs.append(cz)
        elif axis == "y":
            xs.append(cx); ys.append(cy + u); zs.append(cz)
        else:
            xs.append(cx); ys.append(cy); zs.append(cz + u)

    c0, c1 = 2 * n_seg, 2 * n_seg + 1
    ti, tj, tk = [], [], []
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        ti.extend([s, sn]); tj.extend([sn, n_seg + sn]); tk.extend([n_seg + s, n_seg + s])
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

    hb, ht = wb / 2.0, wt / 2.0
    zb, zt = cz - ori * h / 2.0, cz + ori * h / 2.0
    verts = [
        (cx - hb, cy - hb, zb), (cx + hb, cy - hb, zb), (cx + hb, cy + hb, zb), (cx - hb, cy + hb, zb),
        (cx - ht, cy - ht, zt), (cx + ht, cy - ht, zt), (cx + ht, cy + ht, zt), (cx - ht, cy + ht, zt),
    ]
    return go.Mesh3d(
        x=[v[0] for v in verts], y=[v[1] for v in verts], z=[v[2] for v in verts],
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
            xs.append(cx + r * float(np.cos(a))); ys.append(cy + r * float(np.sin(a))); zs.append(cz + dz)
    xs.extend([cx, cx]); ys.extend([cy, cy]); zs.extend([cz - h / 2.0, cz + h / 2.0])
    ti, tj, tk = [], [], []
    for s in range(6):
        sn = (s + 1) % 6
        ti.extend([s, sn]); tj.extend([sn, 6 + sn]); tk.extend([6 + s, 6 + s])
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


def _add_detector_geometry_traces(
    fig: go.Figure,
    boxes: list[Any],
    config: dict[str, Any],
    hit_box_ids: set[int] | None = None,
    has_highlight: bool = False,
) -> tuple[float, float, float, float, float, float]:
    """Agrega cajas del detector, placa de plomo y SiPMs a una figura Plotly 3D."""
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
            opacity = 0.16 if has_highlight else 0.36
            legend_name = f"Capa {box.layer}"
            show_leg = box.layer not in shown_layers
            shown_layers.add(box.layer)

        hover = (
            f"<b>Capa {box.layer}</b> · Elemento #{box.bar_index}<br>"
            f"Centro: ({box.center[0]:.1f}, {box.center[1]:.1f}, {box.center[2]:.1f}) cm<br>"
            f"Tamaño: {box.size[0]:.1f}×{box.size[1]:.1f}×{box.size[2]:.1f} cm"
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
    if lead_cfg.get("enabled", False):
        plates = lead_cfg.get("plates") or []
        if not plates and float(lead_cfg.get("thickness_cm", 0.0)) > 0:
            plates = [{"z_cm": float(lead_cfg.get("z_cm", 0.5 * (z_min + z_max))), "thickness_cm": float(lead_cfg.get("thickness_cm", 2.0))}]
        for idx_p, plate in enumerate(plates):
            lead_t = float(plate.get("thickness_cm", 2.0))
            if lead_t <= 0:
                continue
            lead_z = float(plate["z_cm"])
            lead_center = np.array([0.5 * (x_min + x_max), 0.5 * (y_min + y_max), lead_z])
            lead_size = np.array([max(x_max - x_min, 1.0), max(y_max - y_min, 1.0), lead_t])
            fig.add_trace(
                _cuboid_mesh(
                    lead_center,
                    lead_size,
                    color="#475569",
                    opacity=0.26,
                    name=f"Placas de plomo ({lead_t:g} cm)" if len(plates) > 1 else f"Placa de plomo ({lead_t:g} cm)",
                    hovertext=f"<b>Blindaje de plomo (Pb #{idx_p + 1})</b><br>Espesor: {lead_t:g} cm<br>Altura z: {lead_z:g} cm",
                    showlegend=(idx_p == 0),
                )
            )

    sipm_pts = [pos for b in boxes for pos in b.sipm_positions]
    if sipm_pts:
        arr = np.asarray(sipm_pts, dtype=float)
        fig.add_trace(
            go.Scatter3d(
                x=arr[:, 0],
                y=arr[:, 1],
                z=arr[:, 2],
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
    """Crea un visor 3D rotatorio del detector, placa de plomo, SiPMs y evento opcional."""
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
        if seg is None and abs(float(event.dz)) > 1e-6:
            t_top = (z_top_plot - float(event.z_cm)) / float(event.dz)
            t_bot = (z_bot_plot - float(event.z_cm)) / float(event.dz)
            p_top = np.array([event.x_cm, event.y_cm, event.z_cm]) + t_top * np.array([event.dx, event.dy, event.dz])
            p_bot = np.array([event.x_cm, event.y_cm, event.z_cm]) + t_bot * np.array([event.dx, event.dy, event.dz])
            seg = (p_top, p_bot)

        if seg is not None:
            p_a, p_b = seg
            scints = summarize_activated_scintillators(event_hits or [])
            scint_lines = (
                "<br>".join(f"• {s['layer']} #{s['bar_index']}: {s['edep_mev']:.2f} MeV, {s['total_n_fired']} p.e." for s in scints)
                if scints
                else "• Ningún centellador activado"
            )
            fig.add_trace(
                go.Scatter3d(
                    x=[p_a[0], p_b[0]],
                    y=[p_a[1], p_b[1]],
                    z=[p_a[2], p_b[2]],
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
            hx = [float(h.x_cm) for h in active_hits]
            hy = [float(h.y_cm) for h in active_hits]
            hz = [float(h.z_cm) for h in active_hits]
            htext = [
                (
                    f"<b>Hit en {h.layer} · Elem #{h.bar_index}</b><br>"
                    f"Energía dep.: {h.edep_mev:.2f} MeV<br>"
                    f"Señal: {h.n_fired} p.e. (fotoe.: {h.n_pe}, oscuro: {h.n_dark})<br>"
                    f"Tiempo: {h.time_ns:.2f} ns"
                )
                for h in active_hits
            ]
            fig.add_trace(
                go.Scatter3d(
                    x=hx,
                    y=hy,
                    z=hz,
                    mode="markers",
                    marker=dict(size=6.5, color="#F59E0B", symbol="diamond", line=dict(color="#111827", width=1)),
                    name="Impactos registrados",
                    hoverinfo="text",
                    text=htext,
                )
            )

        if event_hits:
            track = reconstruct_track(event_hits, boxes_by_id)
            if track is not None:
                rx_top = track.x0_cm + track.mx * z_top_plot
                ry_top = track.y0_cm + track.my * z_top_plot
                rx_bot = track.x0_cm + track.mx * z_bot_plot
                ry_bot = track.y0_cm + track.my * z_bot_plot
                fig.add_trace(
                    go.Scatter3d(
                        x=[rx_top, rx_bot],
                        y=[ry_top, ry_bot],
                        z=[z_top_plot, z_bot_plot],
                        mode="lines",
                        line=dict(color=ACCENT_RED, width=4, dash="dash"),
                        name="Traza reconstruida",
                        hoverinfo="text",
                        text=(
                            f"<b>Ajuste lineal</b><br>"
                            f"θ reco: {track.theta_deg:.2f}°<br>"
                            f"χ²: {track.chi2:.2f}"
                        ),
                    )
                )

    title = (
        f"Telescopio 3D — Evento #{event.event_id}"
        if event is not None
        else "Geometría 3D del telescopio (arrastra para rotar)"
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=PRIMARY_BLUE)),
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
    """Histograma de energía depositada total (MeV) por evento."""
    cols = _events_to_columns(events)
    edep = cols["total_edep_mev"]
    valid = edep[np.isfinite(edep) & (edep > 0)]
    if valid.size == 0:
        return _empty_figure("Energía depositada en el plástico", "Ningún evento depositó energía en esta corrida.")

    mean_val = float(np.mean(valid))
    med_val = float(np.median(valid))

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=valid,
            nbinsx=35,
            marker_color=ACCENT_BLUE,
            opacity=0.85,
            name="Eventos",
        )
    )
    fig.add_vline(x=mean_val, line_dash="solid", line_color=ACCENT_RED)
    fig.add_vline(x=med_val, line_dash="dash", line_color=ACCENT_AMBER)
    fig.add_annotation(
        x=mean_val,
        y=0.97,
        xref="x",
        yref="paper",
        text=f"Media: {mean_val:.2f} MeV",
        showarrow=False,
        xanchor="left",
        bgcolor="rgba(255,255,255,0.88)",
        bordercolor=ACCENT_RED,
        borderwidth=1,
        font=dict(size=11, color=ACCENT_RED),
    )
    fig.add_annotation(
        x=med_val,
        y=0.84,
        xref="x",
        yref="paper",
        text=f"Mediana: {med_val:.2f} MeV",
        showarrow=False,
        xanchor="left",
        bgcolor="rgba(255,255,255,0.88)",
        bordercolor=ACCENT_AMBER,
        borderwidth=1,
        font=dict(size=11, color=ACCENT_AMBER),
    )
    fig.update_layout(**_base_layout("Energía depositada por evento", "Energía total [MeV]", "Cantidad de eventos"))
    return fig


def make_pe_figure(events: list[Any] | dict[str, np.ndarray]) -> go.Figure:
    """Histograma de fotoelectrones / microceldas disparadas por evento."""
    cols = _events_to_columns(events)
    pe = cols["total_n_fired"]
    if pe.size == 0:
        return _empty_figure("Señal luminosa del SiPM", "No hay eventos disponibles.")

    n_zero = int(np.sum(pe <= 0))
    pct_zero = 100.0 * n_zero / pe.size
    positive = pe[pe > 0]
    if positive.size == 0:
        return _empty_figure("Señal luminosa del SiPM", "Todos los eventos registraron 0 p.e.")

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=positive,
            nbinsx=40,
            marker_color=ACCENT_TEAL,
            opacity=0.85,
            name="Eventos con señal (>0 p.e.)",
        )
    )
    fig.add_annotation(
        text=f"{pct_zero:.1f}% de eventos ({n_zero}) sin señal (no tocaron el detector)",
        xref="paper",
        yref="paper",
        x=0.99,
        y=0.96,
        xanchor="right",
        yanchor="top",
        showarrow=False,
        bgcolor="#F1F5F9",
        bordercolor="#CBD5E1",
        borderwidth=1,
        font=dict(size=11, color=PRIMARY_BLUE),
    )
    fig.update_layout(**_base_layout("Señal eléctrica en los SiPM", "Microceldas disparadas [p.e.]", "Cantidad de eventos"))
    return fig


def make_energy_vs_pe_figure(events: list[Any] | dict[str, np.ndarray]) -> go.Figure:
    """Relación energía depositada vs. microceldas disparadas (verificación de linealidad)."""
    cols = _events_to_columns(events)
    edep = cols["total_edep_mev"]
    pe = cols["total_n_fired"]
    trig = cols["triggered"]
    eid = cols["event_id"]
    en = cols["energy_gev"]
    th = cols["theta_deg"]

    mask = np.isfinite(edep) & np.isfinite(pe) & (edep > 0)
    if not np.any(mask):
        return _empty_figure("Energía depositada vs. señal SiPM", "No hay eventos con depósito de energía.")

    fig = go.Figure()
    for label, flag, color in [("Sin trigger", False, "#94A3B8"), ("Con trigger", True, ACCENT_BLUE)]:
        m = mask & (trig == flag)
        if np.any(m):
            hover = [
                f"Evento #{int(i)}<br>E muón: {e:.1f} GeV<br>θ: {t:.1f}°<br>Depósito: {d:.2f} MeV<br>Señal: {p:.0f} p.e."
                for i, e, t, d, p in zip(eid[m], en[m], th[m], edep[m], pe[m])
            ]
            fig.add_trace(
                go.Scatter(
                    x=edep[m],
                    y=pe[m],
                    mode="markers",
                    marker=dict(size=6, color=color, opacity=0.72),
                    name=label,
                    hoverinfo="text",
                    text=hover,
                )
            )
    fig.update_layout(**_base_layout("Energía depositada vs. señal SiPM", "Energía depositada [MeV]", "Microceldas disparadas [p.e.]"))
    return fig


def make_theta_figure(events: list[Any] | dict[str, np.ndarray], config: dict[str, Any] | None = None) -> go.Figure:
    """Distribución angular cenital θ de todos los eventos vs. disparados + curva teórica."""
    cols = _events_to_columns(events)
    theta = cols["theta_deg"]
    trig = cols["triggered"]
    valid = np.isfinite(theta)
    if not np.any(valid):
        return _empty_figure("Distribución angular cenital (θ)", "No hay ángulos registrados.")

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=theta[valid],
            nbinsx=30,
            marker_color="#94A3B8",
            opacity=0.55,
            name="Todos los muones",
        )
    )
    if np.any(valid & trig):
        fig.add_trace(
            go.Histogram(
                x=theta[valid & trig],
                nbinsx=30,
                marker_color=ACCENT_BLUE,
                opacity=0.80,
                name="Con trigger",
            )
        )

    # Curva teórica para flujo cósmico cos^n(θ) sin(θ)
    if config is not None and str(config.get("source", {}).get("kind", "cosmic")).lower() == "cosmic":
        n_pow = float(config["source"].get("cos_power", 2.0))
        th_vals = theta[valid]
        t_min, t_max = 0.0, max(float(np.max(th_vals)), 10.0)
        grid_deg = np.linspace(t_min, min(t_max, 89.9), 200)
        grid_rad = np.radians(grid_deg)
        pdf_rad = (n_pow + 1.0) * (np.cos(grid_rad) ** n_pow) * np.sin(grid_rad)
        pdf_deg = pdf_rad * (np.pi / 180.0)
        bin_width = (t_max - t_min) / 30.0 if t_max > t_min else 1.0
        scaled = pdf_deg * th_vals.size * bin_width
        fig.add_trace(
            go.Scatter(
                x=grid_deg,
                y=scaled,
                mode="lines",
                line=dict(color=ACCENT_RED, width=2.5),
                name=f"Teoría cos^{n_pow:g}(θ)·sin(θ)",
            )
        )

    fig.update_layout(
        **_base_layout("Ángulo de llegada (θ = 0° es vertical)", "Ángulo cenital θ [°]", "Cantidad de eventos"),
        barmode="overlay",
    )
    return fig


def make_hit_map_figure(hits: list[Any] | dict[str, np.ndarray], boxes: list[Any] | None = None) -> go.Figure:
    """Mapa de calor 2D con el número de impactos con señal por capa y elemento."""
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

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=[f"#{i}" for i in range(n_bars)],
            y=layer_names,
            colorscale="Blues",
            text=matrix,
            texttemplate="%{text}",
            hovertemplate="Capa %{y} · Elem %{x}<br>Hits: %{z}<extra></extra>",
        )
    )
    fig.update_layout(**_base_layout("Mapa de calor de impactos", "Índice de barra / tile", "Capa del detector"))
    return fig


def make_angular_res_figure(events: list[Any] | dict[str, np.ndarray]) -> go.Figure:
    """Histograma del error angular 3D entre la traza reconstruida y la real."""
    cols = _events_to_columns(events)
    err = cols["angular_error_deg"]
    valid = err[np.isfinite(err)]
    if valid.size == 0:
        return _empty_figure(
            "Resolución angular (error 3D)",
            "No hubo suficientes eventos con ≥2 puntos en X e Y para reconstruir trazas.",
        )

    mean_val = float(np.mean(valid))
    med_val = float(np.median(valid))

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=valid,
            nbinsx=30,
            marker_color=ACCENT_AMBER,
            opacity=0.85,
            name="Error Δψ",
        )
    )
    fig.add_vline(x=mean_val, line_dash="solid", line_color=ACCENT_RED)
    fig.add_vline(x=med_val, line_dash="dash", line_color=PRIMARY_BLUE)
    fig.add_annotation(
        x=mean_val,
        y=0.97,
        xref="x",
        yref="paper",
        text=f"Media: {mean_val:.2f}°",
        showarrow=False,
        xanchor="left",
        bgcolor="rgba(255,255,255,0.88)",
        bordercolor=ACCENT_RED,
        borderwidth=1,
        font=dict(size=11, color=ACCENT_RED),
    )
    fig.add_annotation(
        x=med_val,
        y=0.84,
        xref="x",
        yref="paper",
        text=f"Mediana: {med_val:.2f}°",
        showarrow=False,
        xanchor="left",
        bgcolor="rgba(255,255,255,0.88)",
        bordercolor=PRIMARY_BLUE,
        borderwidth=1,
        font=dict(size=11, color=PRIMARY_BLUE),
    )
    fig.update_layout(**_base_layout("Precisión angular del telescopio", "Error angular 3D Δψ [°]", "Trazas reconstruidas"))
    return fig


def make_tilt_opacity_figure(
    volcano_name: str,
    density_g_cm3: float,
    selected_tilt_deg: float,
) -> go.Figure:
    """Curva de espesor de roca atravesado y energía mínima vs. inclinación topográfica."""
    survey = TopographicSurvey(volcano_name=volcano_name)
    tilts = np.linspace(0.0, 25.0, 51)
    paths = [survey.rock_path_m(float(t)) for t in tilts]
    e_mins = [calculate_rock_opacity(p, density_g_cm3=density_g_cm3).min_energy_gev for p in paths]

    sel_path = survey.rock_path_m(float(selected_tilt_deg))
    sel_emin = calculate_rock_opacity(sel_path, density_g_cm3=density_g_cm3).min_energy_gev

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=tilts, y=paths, mode="lines", name="Espesor de roca [m]", line=dict(color=PRIMARY_BLUE, width=2.5)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=tilts,
            y=np.maximum(e_mins, 1.0),
            mode="lines",
            name="Energía mínima E_min [GeV]",
            line=dict(color=ACCENT_RED, width=2.5, dash="dash"),
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=[selected_tilt_deg],
            y=[sel_path],
            mode="markers",
            marker=dict(size=10, color=ACCENT_AMBER, line=dict(color=PRIMARY_BLUE, width=1.5)),
            name="Tu ángulo elegido",
        ),
        secondary_y=False,
    )
    if np.isfinite(sel_emin):
        fig.add_trace(
            go.Scatter(
                x=[selected_tilt_deg],
                y=[max(sel_emin, 1.0)],
                mode="markers",
                marker=dict(size=9, color=ACCENT_RED, symbol="diamond"),
                showlegend=False,
            ),
            secondary_y=True,
        )

    fig.update_layout(
        **_base_layout(
            f"Efecto de inclinar el telescopio ({volcano_name.title()})",
            "Inclinación sobre el horizonte [°]",
            height=430,
        )
    )
    fig.update_layout(margin=dict(l=68, r=82, t=64, b=96), legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5))
    fig.update_yaxes(title_text="Espesor de roca [m]", automargin=True, secondary_y=False)
    fig.update_yaxes(title_text="Energía mínima E_min [GeV]", type="log", automargin=True, secondary_y=True)
    return fig


def make_tof_figure(distance_cm: float, fast_output_ps: float) -> go.Figure:
    """Visualización de las dos campanas gaussianas de Tiempo de Vuelo (volcán vs. espalda)."""
    tof = TimeOfFlightFilter(distance_layers_cm=max(distance_cm, 5.0), sigma_timing_ps=max(fast_output_ps, 20.0))
    mu = tof.expected_tof_ns
    sigma = max(tof.sigma_tof_ns, 0.01)
    n_sigmas = (2.0 * mu) / sigma

    span = max(mu + 4.5 * sigma, 2.5)
    dt = np.linspace(-span, span, 400)
    gauss_fwd = np.exp(-0.5 * ((dt - mu) / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))
    gauss_bwd = np.exp(-0.5 * ((dt + mu) / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dt,
            y=gauss_fwd,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(21,128,61,0.22)",
            line=dict(color=ACCENT_GREEN, width=2.5),
            name=f"Desde el volcán (+{mu:.2f} ns)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dt,
            y=gauss_bwd,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(197,48,48,0.20)",
            line=dict(color=ACCENT_RED, width=2.5),
            name=f"Por la espalda (-{mu:.2f} ns)",
        )
    )
    fig.add_vline(x=0.0, line_dash="dot", line_color="#475569")
    fig.add_annotation(
        xref="x",
        yref="paper",
        x=0.0,
        y=0.95,
        text="Corte Δt = 0 ns",
        showarrow=False,
        bgcolor="rgba(255,255,255,0.90)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        font=dict(size=11, color="#334155"),
    )
    fig.update_layout(
        **_base_layout(
            f"Separación Tiempo de Vuelo (ToF): {n_sigmas:.1f}σ",
            "Δt = t_trasera − t_frontal [ns]",
            "Densidad de probabilidad",
            height=430,
        )
    )
    fig.update_layout(margin=dict(l=68, r=36, t=64, b=96))
    return fig


def make_exposure_figure(
    rock_path_m: float,
    density_g_cm3: float,
    solid_angle_sr: float,
    selected_panels: int,
    selected_months: float,
    altitude_m: float = 0.0,
) -> go.Figure:
    """Precisión relativa en densidad δρ/ρ [%] frente a meses de campaña."""
    months_grid = np.linspace(1.0, 24.0, 47)
    fig = go.Figure()

    panel_options = sorted({1, 2, 4, int(selected_panels)})
    colors = {1: "#64748B", 2: ACCENT_BLUE, 4: ACCENT_TEAL}

    for n_pan in panel_options:
        est = ModularExposureEstimator(panel_area_m2=1.0, n_panels=n_pan)
        precs = [
            est.estimate_counts(
                rock_path_m,
                float(m) * 30.4375,
                solid_angle_sr=solid_angle_sr,
                density_g_cm3=density_g_cm3,
                altitude_m=altitude_m,
            )["density_precision_pct"]
            for m in months_grid
        ]
        fig.add_trace(
            go.Scatter(
                x=months_grid,
                y=precs,
                mode="lines",
                name=f"{n_pan} panel{'es' if n_pan > 1 else ''} ({n_pan} m²)",
                line=dict(color=colors.get(n_pan, ACCENT_AMBER), width=2.5),
            )
        )

    sel_est = ModularExposureEstimator(panel_area_m2=1.0, n_panels=int(selected_panels))
    sel_res = sel_est.estimate_counts(
        rock_path_m,
        float(selected_months) * 30.4375,
        solid_angle_sr=solid_angle_sr,
        density_g_cm3=density_g_cm3,
        altitude_m=altitude_m,
    )
    fig.add_trace(
        go.Scatter(
            x=[selected_months],
            y=[sel_res["density_precision_pct"]],
            mode="markers",
            marker=dict(size=11, color=ACCENT_AMBER, line=dict(color=PRIMARY_BLUE, width=1.5)),
            name="Tu campaña elegida",
        )
    )
    fig.update_layout(
        **_base_layout(
            "Precisión estadística en densidad vs. tiempo",
            "Meses de toma de datos",
            "Incertidumbre relativa δρ/ρ [%]",
            height=430,
        )
    )
    fig.update_layout(margin=dict(l=68, r=36, t=64, b=96))
    fig.update_yaxes(rangemode="tozero")
    return fig


def make_gravimetry_figure(density_contrast: float, radius_m: float, depth_m: float) -> go.Figure:
    """Perfil de anomalía gravimétrica sobre una cámara magmática esférica."""
    offsets = np.linspace(-3000.0, 3000.0, 121)
    anomalies = [
        GravimetryCoupling.sphere_anomaly_mgal(density_contrast, radius_m, depth_m, offset_m=float(x))
        for x in offsets
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=offsets / 1000.0,
            y=anomalies,
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(43,108,176,0.16)",
            line=dict(color=PRIMARY_BLUE, width=2.5),
            name="Δg esférica",
        )
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#64748B")
    fig.update_layout(
        **_base_layout(
            "Perfil gravimétrico de cámara magmática profunda",
            "Distancia horizontal al eje del volcán [km]",
            "Anomalía gravimétrica Δg [mGal]",
            height=430,
        )
    )
    fig.update_layout(margin=dict(l=68, r=36, t=64, b=96))
    return fig


def make_scan_figure(scan_data: dict[str, Any]) -> go.Figure:
    """Gráfica de doble eje para barridos de diseño: tasa [Hz] vs. resolución angular [°]."""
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
        fig.add_trace(
            go.Scatter(
                x=vals,
                y=[r if r is not None else np.nan for r in rates],
                error_y=dict(type="data", array=rate_errs, visible=True),
                mode="lines+markers",
                name="Tasa de detección [Hz]",
                line=dict(color=PRIMARY_BLUE, width=2.5),
                marker=dict(size=8),
            ),
            secondary_y=False,
        )
    if any(a is not None for a in res_deg):
        fig.add_trace(
            go.Scatter(
                x=vals,
                y=[a if a is not None else np.nan for a in res_deg],
                mode="lines+markers",
                name="Resolución angular [°]",
                line=dict(color=ACCENT_AMBER, width=2.5, dash="dash"),
                marker=dict(size=8, symbol="diamond"),
            ),
            secondary_y=True,
        )

    fig.update_layout(
        **_base_layout(
            f"Compromiso diseño: Tasa vs. Nitidez al variar '{param}'",
            param,
            height=430,
        )
    )
    fig.update_layout(margin=dict(l=68, r=82, t=64, b=96))
    fig.update_yaxes(title_text="Tasa estimada [Hz]", automargin=True, secondary_y=False)
    fig.update_yaxes(title_text="Error angular medio [°] (menor = más nítido)", automargin=True, secondary_y=True)
    return fig


def explain_summary_plain_language(summary: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """Genera 3–5 frases claras en español llano interpretando el resultado de la simulación."""
    notes: list[str] = []

    n_ev = int(summary.get("n_events", 0))
    n_trig = int(summary.get("n_triggered", 0))
    n_cross = int(summary.get("n_cross_all_layers", 0))
    rate = summary.get("weighted_rate_hz")
    if rate is not None:
        per_min = float(rate) * 60.0
        alt_m = float(summary.get("altitude_m", config.get("source", {}).get("altitude_m", 0.0)))
        alt_note = ""
        if alt_m > 0.0:
            alt_mu = float(summary.get("altitude_muon_factor", 1.0))
            alt_note = f" (a {alt_m:,.0f} m s.n.m., factor flujo μ ×{alt_mu:.2f})"
        notes.append(
            f"**Ritmo de detección:** en la vida real, este telescopio captaría aproximadamente "
            f"**{rate:.2f} muones por segundo** (~**{per_min:.0f} por minuto**){alt_note}. De {n_ev} muones simulados, "
            f"{n_cross} atravesaron todas las capas y **{n_trig}** activaron el trigger."
        )
    else:
        notes.append(
            f"**Modo haz de laboratorio:** de {n_ev} muones disparados hacia el detector, "
            f"**{n_trig}** activaron el trigger ({n_cross} cruzaron todas las capas)."
        )

    # Linealidad / saturación SiPM
    mean_pe = summary.get("mean_n_fired_per_channel")
    n_cells = int(config.get("sipm", {}).get("microcells", 18980))
    if mean_pe is not None and n_cells > 0:
        occ_pct = 100.0 * float(mean_pe) / n_cells
        if occ_pct < 15.0:
            estado = "en régimen **totalmente lineal** (sin saturación)"
        elif occ_pct < 40.0:
            estado = "con **buen margen dinámico**"
        else:
            estado = "cerca de la **saturación**; conviene revisar la ganancia o el acoplamiento"
        notes.append(
            f"**Salud del sensor SiPM:** cada canal disparó en promedio **{mean_pe:.0f} de {n_cells:,} microceldas** "
            f"({occ_pct:.1f}% de ocupación), operando {estado}."
        )

    # Resolución angular
    ang = summary.get("mean_angular_resolution_deg")
    if ang is not None:
        if ang < 5.0:
            calidad = "muy buena nitidez para distinguir detalles finos del volcán"
        elif ang < 10.0:
            calidad = "nitidez intermedia (subir la separación entre capas la mejora)"
        else:
            calidad = "imagen algo borrosa; prueba aumentar la separación entre capas (`layer_gap`)"
        notes.append(
            f"**Nitidez angular:** el error medio al reconstruir de dónde vino cada muón fue de "
            f"**{ang:.2f}°**, lo que da {calidad}."
        )

    # Filtros avanzados
    n_lead = int(summary.get("n_stopped_in_lead", 0))
    n_ml = int(summary.get("n_rejected_by_ml", 0))
    n_volc = int(summary.get("n_absorbed_in_volcano", 0))
    n_tof = int(summary.get("n_rejected_by_tof", 0))
    partes = []
    if n_lead > 0:
        partes.append(f"{n_lead} frenados por el plomo")
    if n_ml > 0:
        partes.append(f"{n_ml} descartados por la red neuronal (ML)")
    if n_volc > 0:
        partes.append(f"{n_volc} absorbidos por la roca del volcán")
    if n_tof > 0:
        partes.append(f"{n_tof} rechazados por entrar de espalda (ToF)")
    if partes:
        notes.append("**Filtros de limpieza activos:** " + ", ".join(partes) + ".")
    else:
        notes.append(
            "**Filtros de limpieza:** ningún evento requirió rechazo por plomo/ML/ToF en esta muestra "
            "(activa el modo volcán o la radiación ambiental para ver su efecto)."
        )

    return notes


def list_saved_runs(results_dir: str | Path = "results") -> list[dict[str, Any]]:
    """Lista las corridas guardadas que contengan `summary.json`, ordenadas por fecha reciente."""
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


def make_multi_track_3d_figure(
    boxes: list[Any],
    config: dict[str, Any],
    events: list[Any],
    hits: list[Any],
    max_tracks: int = 40,
    highlighted_event_id: int | None = None,
) -> go.Figure:
    """Visor 3D multi-traza: permite hover/clic en cada traza para ver los centelladores activados."""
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
        fig,
        boxes,
        config,
        hit_box_ids=hit_box_ids,
        has_highlight=(highlighted_event is not None),
    )

    # Priorizar eventos con señal y asegurar que el resaltado siempre aparezca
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

    z_top_plot = z_max + 8.0
    z_bot_plot = z_min - 8.0
    x_bounds = (x_min - 20.0, x_max + 20.0)
    y_bounds = (y_min - 20.0, y_max + 20.0)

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
        elif bool(ev.stopped_in_lead) or bool(ev.absorbed_in_volcano):
            color, width, opacity, leg_group = "#7C3AED", 2.5, 0.72, "Absorbida (Pb/Volcán)"
        elif bool(ev.triggered) and bool(ev.ml_passed):
            color, width, opacity, leg_group = ACCENT_GREEN, 3.0, 0.78, "Aceptada (Trigger + ML)"
        elif not bool(ev.ml_passed) and (bool(ev.triggered) or int(ev.n_hits) > 0):
            color, width, opacity, leg_group = "#DC2626", 3.5, 0.85, "Rechazada por ML"
        else:
            color, width, opacity, leg_group = "#94A3B8", 1.8, 0.45, "Sin trigger"

        show_leg = leg_group not in shown_status
        shown_status.add(leg_group)

        scints = summarize_activated_scintillators(ev_hits)
        if scints:
            scint_txt = "<br>".join(
                f"• {s['layer']} #{s['bar_index']}: {s['edep_mev']:.2f} MeV, {s['total_n_fired']} p.e."
                for s in scints[:8]
            )
            if len(scints) > 8:
                scint_txt += f"<br>… (+{len(scints) - 8} más)"
        else:
            scint_txt = "• Ningún centellador activado"

        hover_txt = (
            f"<b>Muón #{eid}</b> — {_event_status_label(ev)}<br>"
            f"Energía: {ev.energy_gev:.2f} GeV · θ real: {ev.theta_deg:.1f}°<br>"
            f"P(muón ML): {ev.ml_muon_prob:.2f} · Total: {ev.total_n_fired:,} p.e.<br>"
            f"<b>Centelladores activados ({len(scints)}):</b><br>{scint_txt}<br>"
            f"<i>Haz clic para resaltar y fijar</i>"
        )

        fig.add_trace(
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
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

    # Puntos de impacto y traza reconstruida del evento resaltado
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
                    text=[
                        f"<b>Hit {h.layer} #{h.bar_index}</b><br>{h.edep_mev:.2f} MeV · {h.n_fired} p.e. · {h.time_ns:.2f} ns"
                        for h in active_hits
                    ],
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
        title=dict(text=title, font=dict(size=15, color=PRIMARY_BLUE)),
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


def build_history_row(entry: dict[str, Any]) -> dict[str, Any]:
    """Convierte una corrida del historial de sesión en una fila legible para tabla comparativa."""
    cfg = entry["config"]
    s = entry["summary"]
    layers = cfg.get("detector", {}).get("layers", [])
    gap = abs(float(layers[1]["z_cm"]) - float(layers[0]["z_cm"])) if len(layers) >= 2 else 0.0
    flags = []
    if cfg.get("sipm", {}).get("noise_enabled", True):
        flags.append("SiPM")
    if cfg.get("environmental_background", {}).get("enabled", False):
        flags.append("Env")
    if cfg.get("lead_shield", {}).get("enabled", False):
        flags.append("Pb")
    if cfg.get("ml_filter", {}).get("enabled", False):
        flags.append("ML")
    if cfg.get("volcano_mode", {}).get("enabled", False):
        flags.append("Volcán")

    rate = s.get("weighted_rate_hz")
    ang = s.get("mean_angular_resolution_deg")
    return {
        "Ref": "Ref" if entry.get("is_reference") else "",
        "ID": f"#{entry['run_id']}",
        "Hora": entry["timestamp"],
        "Escenario": entry["label"],
        "Muones": s.get("n_events"),
        "Altitud [m]": int(round(float(cfg.get("source", {}).get("altitude_m", 0.0)))),
        "Gap [cm]": round(gap, 1),
        "Modelo": str(cfg.get("energy_loss", {}).get("model", "n/a")),
        "Activos": ", ".join(flags) if flags else "Ideal",
        "Triggers": s.get("n_triggered"),
        "Rech. ML": s.get("n_rejected_by_ml", 0),
        "Tasa [Hz]": round(float(rate), 3) if rate is not None else None,
        "Res. [°]": round(float(ang), 2) if ang is not None else None,
    }


# ---------------------------------------------------------------------------
# Nuevas figuras para volcán 3D heterogéneo y evaluación PyTorch ML
# ---------------------------------------------------------------------------

def make_volcano_opacity_map_figure(
    model: Any,
    origin_m: list[float] | np.ndarray = (-4200.0, 0.0, 0.0),
    elev_range: tuple[float, float] = (0.0, 35.0),
    azim_range: tuple[float, float] = (-35.0, 35.0),
    metric: str = "opacity_mwe",
    n_elev: int = 24,
    n_azim: int = 32,
) -> go.Figure:
    """Mapa 2D de opacidad [m.w.e.], espesor [m], densidad media o E_min [GeV]."""
    elev_deg = np.linspace(elev_range[0], elev_range[1], n_elev)
    azim_deg = np.linspace(azim_range[0], azim_range[1], n_azim)
    grid = model.opacity_map(origin_m, elev_deg, azim_deg)

    meta = {
        "opacity_mwe": ("Opacidad [m.w.e.]", "Opacidad integrada en roca", "Viridis"),
        "mean_density_g_cm3": ("Densidad media [g/cm³]", "Densidad media proyectada", "Cividis"),
        "path_length_m": ("Espesor [m]", "Espesor de roca atravesado", "Plasma"),
        "e_min_gev": ("E_min [GeV]", "Energía mínima para atravesar", "Turbo"),
    }
    cb_title, label, cscale = meta.get(metric, meta["opacity_mwe"])
    z_data = np.asarray(grid[metric], dtype=float)
    z_plot = np.where(np.isfinite(z_data), z_data, np.nan)

    fig = go.Figure(
        data=go.Heatmap(
            x=azim_deg,
            y=elev_deg,
            z=z_plot,
            colorscale=cscale,
            colorbar=dict(title=cb_title),
            hovertemplate="Acimut: %{x:.1f}°<br>Elevación: %{y:.1f}°<br>" + cb_title + ": %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(
            f"{label} — modelo {getattr(model, 'name', '3D')}",
            xaxis_title="Acimut [°] (0° = eje central / conducto)",
            yaxis_title="Elevación sobre horizontal [°]",
            height=430,
        )
    )
    return fig


def make_ml_roc_figure(report: dict[str, Any]) -> go.Figure:
    """Curvas ROC comparando PyTorch Residual DNN, GBDT y cortes clásicos."""
    fig = go.Figure()
    styles = [
        ("residual_dnn", "PyTorch Residual DNN", ACCENT_BLUE, "solid", 3.0),
        ("gbdt", "GBDT (HistGradientBoosting)", ACCENT_TEAL, "dash", 2.4),
        ("classical_cuts", "Cortes clásicos (χ²+ToF+kink)", ACCENT_AMBER, "dot", 2.4),
    ]
    for key, label, color, dash, width in styles:
        m = report.get("models", {}).get(key)
        if not m:
            continue
        roc = m.get("roc_curve", {})
        fig.add_trace(
            go.Scatter(
                x=roc.get("fpr", []),
                y=roc.get("tpr", []),
                mode="lines",
                name=f"{label} (AUC = {m.get('roc_auc', 0.0):.4f})",
                line=dict(color=color, width=width, dash=dash),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Azar (AUC = 0.50)",
            line=dict(color="#94A3B8", width=1.2, dash="dashdot"),
        )
    )
    fig.update_layout(
        **_base_layout(
            "Curvas ROC — Supresión de fondo volcánico",
            xaxis_title="Tasa de falsos positivos (fondo aceptado)",
            yaxis_title="Tasa de verdaderos positivos (eficiencia señal)",
            height=430,
        )
    )
    return fig


def make_ml_subtype_rejection_figure(report: dict[str, Any]) -> go.Figure:
    """Barras horizontales de rechazo por subtipo de fondo para los 3 modelos."""
    labels_es = {
        "soft_scattered_muon": "Muón blando / dispersado",
        "backward_sky_muon": "Muón cielo / espalda",
        "gamma_compton_em": "Gamma Compton / EM",
        "accidental_sipm_noise": "Accidental SiPM",
    }
    subtypes = list(labels_es.keys())
    fig = go.Figure()
    for key, name, color in [
        ("residual_dnn", "PyTorch Residual DNN", ACCENT_BLUE),
        ("gbdt", "GBDT", ACCENT_TEAL),
        ("classical_cuts", "Cortes clásicos", ACCENT_AMBER),
    ]:
        sr = report.get("models", {}).get(key, {}).get("subtype_rejection", {})
        vals = [100.0 * float(sr.get(st, 0.0)) for st in subtypes]
        fig.add_trace(
            go.Bar(
                y=[labels_es[st] for st in subtypes],
                x=vals,
                orientation="h",
                name=name,
                marker_color=color,
                hovertemplate="%{y}: %{x:.1f}%<extra>" + name + "</extra>",
            )
        )
    layout = _base_layout(
        "Rechazo por subtipo de fondo en test [%]",
        xaxis_title="Fracción de fondo rechazado [%]",
        yaxis_title="",
        height=430,
    )
    layout["barmode"] = "group"
    layout["xaxis"]["range"] = [0, 105]
    fig.update_layout(**layout)
    return fig


def make_ml_feature_importance_figure(report: dict[str, Any]) -> go.Figure:
    """Importancia de las 16 variables: Integrated Gradients y caída de AUC por permutación."""
    fi = report.get("feature_importance", {})
    ig = fi.get("integrated_gradients_norm", {})
    perm = fi.get("permutation_auc_drop", {})
    names = sorted(ig.keys(), key=lambda k: float(ig.get(k, 0.0)))

    ig_vals = [100.0 * float(ig.get(n, 0.0)) for n in names]
    perm_sum = sum(float(perm.get(n, 0.0)) for n in names) or 1.0
    perm_vals = [100.0 * float(perm.get(n, 0.0)) / perm_sum for n in names]

    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=ig_vals, orientation="h", name="Integrated Gradients [%]", marker_color=ACCENT_BLUE))
    fig.add_trace(go.Bar(y=names, x=perm_vals, orientation="h", name="Permutación ΔAUC rel. [%]", marker_color=ACCENT_TEAL))
    layout = _base_layout(
        "Importancia de observables físicos (PyTorch Residual DNN)",
        xaxis_title="Contribución relativa [%]",
        yaxis_title="",
        height=480,
    )
    layout["barmode"] = "group"
    fig.update_layout(**layout)
    return fig


def make_ml_score_distribution_figure(report: dict[str, Any]) -> go.Figure:
    """Histograma de probabilidad calibrada P(muón) para señal vs. fondo."""
    m = report.get("models", {}).get("residual_dnn", {})
    hist = m.get("score_hist", {})
    edges = np.asarray(hist.get("bin_edges", []), dtype=float)
    sig = np.asarray(hist.get("signal_counts", []), dtype=float)
    bkg = np.asarray(hist.get("background_counts", []), dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:]) if len(edges) >= 2 else np.array([])
    thr = float(m.get("threshold", 0.5))

    fig = go.Figure()
    if len(centers):
        fig.add_trace(go.Bar(x=centers, y=sig, name="Señal (muón volcánico)", marker_color=ACCENT_GREEN, opacity=0.72))
        fig.add_trace(go.Bar(x=centers, y=bkg, name="Fondo (4 subtipos)", marker_color=ACCENT_RED, opacity=0.68))
        fig.add_vline(
            x=thr,
            line_dash="dash",
            line_color=PRIMARY_BLUE,
            annotation_text=f"Umbral = {thr:.2f}",
            annotation_position="top right",
        )
    layout = _base_layout(
        "Distribución de probabilidad calibrada P(muón) en test",
        xaxis_title="Probabilidad calibrada P(muón)",
        yaxis_title="Eventos en test",
        height=420,
    )
    layout["barmode"] = "overlay"
    fig.update_layout(**layout)
    return fig


def make_ml_architecture_animation_figure(
    report: dict[str, Any],
    sample_kind: str = "signal",
) -> go.Figure:
    """Animación interactiva (6 pasos) de un evento real propagándose por MuonResidualDNN."""
    feat_names = list(report.get("feature_names", []))
    if len(feat_names) < 16:
        feat_names = [f"f{i}" for i in range(16)]
    spec = report.get("architecture_spec", {})
    thr = float(spec.get("threshold", report.get("models", {}).get("residual_dnn", {}).get("threshold", 0.5)))
    trace_data = report.get("sample_traces", {}).get(sample_kind, {})

    raw = [float(v) for v in trace_data.get("raw_features", [0.0] * 16)][:16]
    zsc = [float(v) for v in trace_data.get("zscore_features", [0.0] * 16)][:16]
    proj = [float(v) for v in trace_data.get("proj_activations", [0.0] * 12)][:12]
    res1 = [float(v) for v in trace_data.get("res1_activations", [0.0] * 12)][:12]
    res2 = [float(v) for v in trace_data.get("res2_activations", [0.0] * 12)][:12]
    logit = float(trace_data.get("logit", 0.0))
    temp = float(trace_data.get("temperature", spec.get("temperature", 1.0)))
    prob = float(trace_data.get("prob", 0.5))
    sub_name = str(trace_data.get("subtype_name", sample_kind))
    geo_name = str(trace_data.get("geometry_name", ""))
    d1_norm = float(trace_data.get("res1_delta_norm", 0.0))
    d2_norm = float(trace_data.get("res2_delta_norm", 0.0))

    # Posiciones de los 6 grupos de nodos
    xs_cols = [0.0, 1.5, 3.1, 4.7, 6.3, 7.8]
    y_in = np.linspace(1.0, 0.0, 16)
    y_z = np.linspace(1.0, 0.0, 16)
    y_h = np.linspace(0.95, 0.05, 12)
    y_out = np.array([0.5])

    cols_y = [y_in, y_z, y_h, y_h, y_h, y_out]
    cols_vals = [raw, zsc, proj, res1, res2, [prob]]

    def _norm_vals(vals: list[float], is_prob: bool = False) -> list[float]:
        arr = np.asarray(vals, dtype=float)
        if is_prob:
            return [float(np.clip(v, 0.0, 1.0)) for v in arr]
        m = float(np.max(np.abs(arr))) if len(arr) else 1.0
        if m < 1e-6:
            return [0.0 for _ in arr]
        return [float(np.clip(0.5 + 0.5 * (v / m), 0.0, 1.0)) for v in arr]

    def _node_colors(norm_v: list[float], active: bool, is_output: bool = False) -> list[str]:
        if not active:
            return ["#CBD5E1" for _ in norm_v]
        if is_output:
            return [ACCENT_GREEN if prob >= thr else ACCENT_RED]
        colors = []
        for u in norm_v:
            # Interpolación suave gris azulado -> azul oscuro / morado
            r = int(219 + (29 - 219) * u)
            g = int(234 + (78 - 234) * u)
            b = int(254 + (216 - 254) * u)
            colors.append(f"rgb({r},{g},{b})")
        return colors

    # Aristas base entre columnas (subconjunto claro para rendimiento y legibilidad)
    edge_segments: list[tuple[list[float], list[float]]] = []
    for c_idx in range(5):
        ya = cols_y[c_idx]
        yb = cols_y[c_idx + 1]
        ex: list[float] = []
        ey: list[float] = []
        stride_a = 1 if len(ya) <= 12 else 2
        stride_b = 1 if len(yb) <= 12 else 2
        for ia in range(0, len(ya), stride_a):
            for ib in range(0, len(yb), stride_b):
                ex.extend([xs_cols[c_idx], xs_cols[c_idx + 1], None])
                ey.extend([float(ya[ia]), float(yb[ib]), None])
        edge_segments.append((ex, ey))

    # Conexiones residuales skip (curvas por arriba)
    t_arc = np.linspace(0.0, 1.0, 24)
    skip1_x = (xs_cols[2] + (xs_cols[3] - xs_cols[2]) * t_arc).tolist()
    skip1_y = (0.97 + 0.16 * np.sin(np.pi * t_arc)).tolist()
    skip2_x = (xs_cols[3] + (xs_cols[4] - xs_cols[3]) * t_arc).tolist()
    skip2_y = (0.97 + 0.16 * np.sin(np.pi * t_arc)).tolist()

    stage_titles = [
        f"Paso 1/6 — 16 observables físicos ({sub_name})",
        "Paso 2/6 — Normalización Z-score: (x − μ) / σ (fit solo en train)",
        "Paso 3/6 — Proyección Linear(16→64) + BatchNorm + SiLU (12/64 neuronas)",
        f"Paso 4/6 — Bloque Residual 1 (+ conexión skip, ||Δh1|| = {d1_norm:.2f})",
        f"Paso 5/6 — Bloque Residual 2 (+ conexión skip, ||Δh2|| = {d2_norm:.2f})",
        f"Paso 6/6 — Logit z={logit:.2f} → P(μ)=σ(z/{temp:.2f})={prob:.3f} → {'SEÑAL' if prob >= thr else 'FONDO'}",
    ]

    # Hovertexts por columna
    col_hovers: list[list[str]] = [
        [f"<b>{feat_names[i]}</b><br>Valor crudo: {raw[i]:.3f}" for i in range(16)],
        [f"<b>Z({feat_names[i]})</b><br>(x − μ)/σ = {zsc[i]:+.3f}" for i in range(16)],
        [f"<b>Proyección h₀[{i}]</b><br>Activación SiLU: {proj[i]:+.3f}" for i in range(len(proj))],
        [f"<b>Bloque Res. 1 h₁[{i}]</b><br>SiLU(h₀ + F₁(h₀)): {res1[i]:+.3f}" for i in range(len(res1))],
        [f"<b>Bloque Res. 2 h₂[{i}]</b><br>SiLU(h₁ + F₂(h₁)): {res2[i]:+.3f}" for i in range(len(res2))],
        [f"<b>Salida calibrada</b><br>Logit z: {logit:+.3f}<br>T_cal: {temp:.3f}<br>P(muón): {prob:.4f}<br>Umbral: {thr:.2f}"],
    ]

    def _build_traces_for_step(step: int) -> list[Any]:
        traces: list[Any] = []
        # Aristas entre columnas
        for c_idx, (ex, ey) in enumerate(edge_segments):
            edge_active = c_idx < step
            traces.append(
                go.Scatter(
                    x=ex,
                    y=ey,
                    mode="lines",
                    line=dict(color="#60A5FA" if edge_active else "#E2E8F0", width=1.2 if edge_active else 0.7),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        # Skip connections
        traces.append(
            go.Scatter(
                x=skip1_x, y=skip1_y, mode="lines",
                line=dict(color="#9333EA" if step >= 3 else "#E2E8F0", width=2.4, dash="dash"),
                hoverinfo="text", text="Conexión Skip (+h₀) → evita desvanecimiento de gradiente",
                showlegend=(step == 5), name="Conexión residual (skip)",
            )
        )
        traces.append(
            go.Scatter(
                x=skip2_x, y=skip2_y, mode="lines",
                line=dict(color="#9333EA" if step >= 4 else "#E2E8F0", width=2.4, dash="dash"),
                hoverinfo="text", text="Conexión Skip (+h₁)",
                showlegend=False,
            )
        )
        # Nodos de cada columna
        for c_idx in range(6):
            active = c_idx <= step
            is_out = c_idx == 5
            nv = _norm_vals(cols_vals[c_idx], is_prob=is_out)
            size_val = 34 if is_out else (15 if c_idx >= 2 else 12)
            traces.append(
                go.Scatter(
                    x=[xs_cols[c_idx]] * len(cols_y[c_idx]),
                    y=cols_y[c_idx].tolist(),
                    mode="markers+text" if is_out else "markers",
                    marker=dict(
                        size=size_val,
                        color=_node_colors(nv, active, is_output=is_out),
                        line=dict(color="#1E293B" if active else "#94A3B8", width=1.6 if is_out else 1.0),
                    ),
                    text=[f"P={prob:.2f}"] if is_out else None,
                    textposition="bottom center" if is_out else None,
                    hoverinfo="text",
                    hovertext=col_hovers[c_idx],
                    showlegend=False,
                )
            )
        return traces

    initial_traces = _build_traces_for_step(5)
    frames = [
        go.Frame(
            name=f"step{s}",
            data=_build_traces_for_step(s),
            layout=go.Layout(title=dict(text=stage_titles[s])),
        )
        for s in range(6)
    ]

    fig = go.Figure(data=initial_traces, frames=frames)
    col_labels = ["16 Entradas", "Z-score", "Linear 16→64", "Bloque Res. 1", "Bloque Res. 2", "Logit → P(μ)"]
    annotations = [
        dict(x=xs_cols[i], y=-0.10, text=f"<b>{lbl}</b>", showarrow=False, font=dict(size=10.5, color=PRIMARY_BLUE))
        for i, lbl in enumerate(col_labels)
    ]
    if geo_name:
        annotations.append(
            dict(x=0.0, y=1.18, text=f"Evento de test · Geometría: {geo_name} · Tipo: {sub_name}", showarrow=False, xanchor="left", font=dict(size=10, color="#475569"))
        )

    fig.update_layout(
        title=dict(text=stage_titles[5], x=0.0, xanchor="left", y=0.97, font=dict(size=13.5, color=PRIMARY_BLUE)),
        xaxis=dict(visible=False, range=[-0.55, 8.45]),
        yaxis=dict(visible=False, range=[-0.22, 1.24]),
        height=490,
        template="plotly_white",
        margin=dict(l=20, r=20, t=72, b=76),
        annotations=annotations,
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.0,
                y=-0.16,
                showactive=False,
                buttons=[
                    dict(
                        label="Reproducir",
                        method="animate",
                        args=[None, dict(frame=dict(duration=950, redraw=True), fromcurrent=True, transition=dict(duration=250))],
                    ),
                    dict(
                        label="Pausa",
                        method="animate",
                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=5,
                x=0.22,
                len=0.76,
                y=-0.13,
                steps=[
                    dict(
                        method="animate",
                        label=f"P{s + 1}",
                        args=[[f"step{s}"], dict(frame=dict(duration=400, redraw=True), mode="immediate")],
                    )
                    for s in range(6)
                ],
            )
        ],
    )
    return fig


def make_ml_per_geometry_figure(report: dict[str, Any]) -> go.Figure:
    """Compara ROC-AUC por geometría entre Residual DNN, GBDT, cortes clásicos y LOGO."""
    per_g = report.get("per_geometry_metrics", {})
    logo = report.get("logo_generalization", {})
    geoms = list(per_g.keys())
    labels = [SHAPE_LABELS.get(g, g) for g in geoms]

    fig = go.Figure()
    for key, name, color in [
        ("residual_dnn", "PyTorch Residual DNN", ACCENT_BLUE),
        ("gbdt", "GBDT", ACCENT_TEAL),
        ("classical_cuts", "Cortes clásicos", ACCENT_AMBER),
    ]:
        vals = [float(per_g[g].get(key, {}).get("roc_auc", 0.0)) for g in geoms]
        fig.add_trace(go.Bar(x=labels, y=vals, name=name, marker_color=color))

    if logo:
        logo_vals = [float(logo.get(g, {}).get("roc_auc", 0.0)) for g in geoms]
        fig.add_trace(go.Bar(x=labels, y=logo_vals, name="LOGO (forma nunca vista)", marker_color="#7C3AED"))

    layout = _base_layout(
        "Desempeño por geometría de centellador (ROC-AUC en test)",
        xaxis_title="",
        yaxis_title="ROC-AUC",
        height=440,
    )
    layout["barmode"] = "group"
    layout["yaxis"]["range"] = [0.5, 1.02]
    fig.update_layout(**layout)
    return fig


def make_tomography_inversion_figure(inv_res: dict[str, Any]) -> go.Figure:
    """Cuadrícula 2x2 de inversión tomográfica 2D: verdadera, invertida, anomalía y sigma."""
    az = np.asarray(inv_res["azim_deg"], dtype=float)
    el = np.asarray(inv_res["elev_deg"], dtype=float)
    m = inv_res.get("metrics", {})

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Densidad verdadera [g/cm³]",
            f"Densidad invertida 2D [g/cm³] (r = {m.get('pearson_r', 0.0):.2f})",
            "Anomalía recuperada Δρ [g/cm³]",
            "Incertidumbre posterior σ [g/cm³]",
        ),
        horizontal_spacing=0.14,
        vertical_spacing=0.16,
    )

    specs = [
        (1, 1, inv_res["true_density_g_cm3"], "Viridis", 1.3, 3.0, "ρ", 0.445, 0.79),
        (1, 2, inv_res["inverted_density_g_cm3"], "Viridis", 1.3, 3.0, "ρ̂", 1.01, 0.79),
        (2, 1, inv_res["anomaly_g_cm3"], "RdBu", -0.9, 0.9, "Δρ", 0.445, 0.21),
        (2, 2, inv_res["posterior_sigma_g_cm3"], "Plasma", 0.0, 0.6, "σ", 1.01, 0.21),
    ]
    for r, c, z_mat, cscale, zmin, zmax, cb_title, cbx, cby in specs:
        fig.add_trace(
            go.Heatmap(
                x=az,
                y=el,
                z=z_mat,
                colorscale=cscale,
                zmin=zmin,
                zmax=zmax,
                colorbar=dict(title=cb_title, x=cbx, y=cby, len=0.38, thickness=14),
                hovertemplate="Acimut: %{x:.1f}°<br>Elevación: %{y:.1f}°<br>" + cb_title + ": %{z:.2f} g/cm³<extra></extra>",
            ),
            row=r,
            col=c,
        )

    fig.update_xaxes(title_text="Acimut [°]", row=2, col=1)
    fig.update_xaxes(title_text="Acimut [°]", row=2, col=2)
    fig.update_yaxes(title_text="Elevación [°]", row=1, col=1)
    fig.update_yaxes(title_text="Elevación [°]", row=2, col=1)
    fig.update_layout(
        title=dict(
            text="Inversión tomográfica 2D de densidad (Tikhonov / MAP)",
            x=0.02,
            font=dict(size=16, color=PRIMARY_BLUE),
        ),
        template="plotly_white",
        height=720,
        margin=dict(l=68, r=70, t=72, b=58),
    )
    return fig


def make_ml_robustness_figure(rob_report: dict[str, Any]) -> go.Figure:
    """Gráfica comparativa de 2 filas (ROC-AUC y Rechazo @95%) bajo estrés en campo."""
    scenarios = rob_report.get("scenarios", [])
    labels = [str(s.get("label", s.get("key", ""))) for s in scenarios]
    dnn_auc = [float(s["residual_dnn"]["roc_auc"]) for s in scenarios]
    cls_auc = [float(s["classical_cuts"]["roc_auc"]) for s in scenarios]
    dnn_rej = [100.0 * float(s["residual_dnn"]["bkg_rej_at_95_eff"]) for s in scenarios]
    cls_rej = [100.0 * float(s["classical_cuts"]["bkg_rej_at_95_eff"]) for s in scenarios]
    nom_auc = float(rob_report.get("robustness_summary", {}).get("nominal_auc", 0.0))

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=("ROC-AUC bajo perturbaciones de campo", "Rechazo de fondo @95% eficiencia [%]"),
    )
    fig.add_trace(
        go.Scatter(x=labels, y=dnn_auc, name="PyTorch Residual DNN (congelado)", mode="lines+markers", line=dict(color=ACCENT_BLUE, width=2.5), marker=dict(size=8)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=labels, y=cls_auc, name="Cortes clásicos", mode="lines+markers", line=dict(color=ACCENT_AMBER, width=2.0, dash="dash"), marker=dict(size=7)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=labels, y=dnn_rej, name="DNN Rechazo @95%", marker_color=ACCENT_BLUE, showlegend=False),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=labels, y=cls_rej, name="Cortes Rechazo @95%", marker_color=ACCENT_AMBER, showlegend=False),
        row=2,
        col=1,
    )
    if nom_auc > 0.0:
        fig.add_hline(y=nom_auc, line_dash="dot", line_color=ACCENT_GREEN, row=1, col=1)

    fig.update_yaxes(range=[0.45, 1.02], title_text="ROC-AUC", row=1, col=1)
    fig.update_yaxes(range=[0.0, 100.0], title_text="Rechazo [%]", row=2, col=1)
    fig.update_xaxes(tickangle=-25, row=2, col=1)
    fig.update_layout(
        title=dict(
            text="Robustez en campo (domain shift) del modelo congelado",
            x=0.02,
            font=dict(size=16, color=PRIMARY_BLUE),
        ),
        template="plotly_white",
        barmode="group",
        height=600,
        margin=dict(l=64, r=32, t=72, b=135),
        legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="center", x=0.5),
    )
    return fig


def make_cost_pareto_figure(
    comparison: dict[str, Any],
    y_metric: str = "dnn_roc_auc",
) -> go.Figure:
    """Frontera de Pareto (costo vs. rendimiento) y desglose BOM de las 6 geometrias."""
    rows = comparison.get("rows", [])
    metric_meta = {
        "dnn_roc_auc": ("DNN ROC-AUC (60k)", "ROC-AUC", True, "pareto_ml"),
        "logo_dnn_auc": ("LOGO DNN ROC-AUC", "LOGO AUC", True, "pareto_ml"),
        "overall_efficiency": ("Eficiencia global", "Eficiencia", True, "pareto_efficiency"),
        "mean_angular_resolution_deg": ("Resolucion angular [deg] (menor es mejor)", "Res. angular [deg]", False, "pareto_angular"),
    }
    y_label, short_lbl, maximize, pareto_key = metric_meta.get(y_metric, metric_meta["dnn_roc_auc"])

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.54, 0.46],
        horizontal_spacing=0.12,
        subplot_titles=(f"Costo BOM vs. {short_lbl}", "Desglose verificable vs. RFQ [USD]"),
    )

    valid_pts = [r for r in rows if r.get(y_metric) is not None]
    if valid_pts:
        # Calcular frontera especifica para la metrica seleccionada
        from .economics import compute_pareto_frontier

        p_flags = compute_pareto_frontier(
            valid_pts,
            cost_key="total_cost_usd",
            perf_key=y_metric,
            maximize_perf=maximize,
        )
        x_all = [float(r["total_cost_usd"]) for r in valid_pts]
        y_all = [float(r[y_metric]) for r in valid_pts]
        labels = [SHAPE_LABELS.get(str(r["geometry"]), str(r["geometry"])) for r in valid_pts]
        sizes = [max(14, min(32, int(0.32 * float(r["n_sipm"]) + 10))) for r in valid_pts]
        colors = [ACCENT_TEAL if pf else ACCENT_BLUE for pf in p_flags]
        hover = [
            f"<b>{SHAPE_LABELS.get(str(r['geometry']), str(r['geometry']))}</b><br>"
            f"Costo total: ${r['total_cost_usd']:,.2f} USD<br>"
            f"Verificable: ${r['verifiable_cost_usd']:,.2f} | RFQ: ${r['configurable_rfq_cost_usd']:,.2f}<br>"
            f"SiPMs: {r['n_sipm']} | Masa: {r['scint_mass_kg']:.2f} kg<br>"
            f"{short_lbl}: {float(r[y_metric]):.4f}<br>"
            f"Pareto: {'Si' if pf else 'No'}<extra></extra>"
            for r, pf in zip(valid_pts, p_flags)
        ]

        frontier_pts = sorted(
            [(float(r["total_cost_usd"]), float(r[y_metric])) for r, pf in zip(valid_pts, p_flags) if pf],
            key=lambda p: p[0],
        )
        if len(frontier_pts) >= 2:
            fig.add_trace(
                go.Scatter(
                    x=[p[0] for p in frontier_pts],
                    y=[p[1] for p in frontier_pts],
                    mode="lines",
                    name="Frontera de Pareto",
                    line=dict(color=ACCENT_TEAL, width=2.2, dash="dash"),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )

        fig.add_trace(
            go.Scatter(
                x=x_all,
                y=y_all,
                mode="markers+text",
                text=labels,
                textposition="top center",
                textfont=dict(size=10, color=PRIMARY_BLUE),
                marker=dict(size=sizes, color=colors, line=dict(color="#FFFFFF", width=1.4), opacity=0.92),
                name=f"Geometrias ({pareto_key})",
                hovertemplate=hover,
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    # Panel derecho: barras apiladas verificables vs RFQ
    geom_labels = [SHAPE_LABELS.get(str(r["geometry"]), str(r["geometry"])) for r in rows]
    stack_specs = [
        ("sipm_usd", "SiPM [Catalogo]", ACCENT_BLUE),
        ("scintillator_usd", "Centellador [Lit.]", ACCENT_TEAL),
        ("wls_fiber_usd", "Fibra WLS [Lit.]", ACCENT_GREEN),
        ("lead_usd", "Plomo [Catalogo]", "#475569"),
        ("daq_usd", "DAQ / AFE [RFQ]", ACCENT_AMBER),
        ("custom_machining_usd", "Mecanizado [RFQ]", "#D97706"),
        ("fixed_field_usd", "Campo [RFQ]", "#94A3B8"),
    ]
    for bkey, label, color in stack_specs:
        vals = [float(r.get("breakdown", {}).get(bkey, 0.0)) for r in rows]
        if any(v > 0.0 for v in vals):
            fig.add_trace(
                go.Bar(
                    x=geom_labels,
                    y=vals,
                    name=label,
                    marker_color=color,
                ),
                row=1,
                col=2,
            )

    fig.update_xaxes(title_text="Costo BOM total [USD]", row=1, col=1)
    fig.update_yaxes(title_text=y_label, row=1, col=1)
    fig.update_xaxes(tickangle=-25, row=1, col=2)
    fig.update_yaxes(title_text="USD", row=1, col=2)
    fig.update_layout(
        title=dict(
            text="Comparador Costo vs. Rendimiento — 6 geometrias de centelladores",
            x=0.02,
            font=dict(size=16, color=PRIMARY_BLUE),
        ),
        template="plotly_white",
        barmode="stack",
        height=520,
        margin=dict(l=64, r=32, t=76, b=115),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    return fig
