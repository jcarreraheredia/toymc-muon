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


def get_presets() -> dict[str, dict[str, Any]]:
    """Devuelve 5 escenarios preconfigurados listos para simular en memoria."""

    base_default = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    base_beam = load_config(PROJECT_ROOT / "configs" / "beam.yaml")
    base_tiles = load_config(PROJECT_ROOT / "configs" / "tiles.yaml")

    # 1. Laboratorio estándar (cos²θ realista)
    lab_cfg = copy.deepcopy(base_default)
    lab_cfg["run"]["n_events"] = 500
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
    coto_tilt_cfg = copy.deepcopy(lab_cfg)
    coto_tilt_cfg["sipm"]["temperature_c"] = -5.0
    coto_tilt_cfg["environmental_background"]["environment"] = "cotopaxi"
    coto_tilt_cfg["volcano_mode"]["enabled"] = True
    coto_tilt_cfg["volcano_mode"]["target"] = "cotopaxi"
    coto_tilt_cfg["volcano_mode"]["tilt_deg"] = 10.0
    coto_tilt_cfg["volcano_mode"]["rock_path_m"] = 800.0
    coto_tilt_cfg["volcano_mode"]["tof_filter"] = True
    coto_tilt_cfg["volcano_mode"]["fast_output_ps"] = 300.0

    # 3. Volcán Cotopaxi base plana profunda (2.5 km de roca)
    coto_base_cfg = copy.deepcopy(coto_tilt_cfg)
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


def _base_layout(title: str, xaxis_title: str = "", yaxis_title: str = "", height: int = 360) -> dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(size=15, color=PRIMARY_BLUE)),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        template="plotly_white",
        margin=dict(l=48, r=24, t=52, b=46),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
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

    layer_order: list[str] = []
    for b in boxes:
        if b.layer not in layer_order:
            layer_order.append(b.layer)
    layer_color_map = {name: LAYER_COLORS[idx % len(LAYER_COLORS)] for idx, name in enumerate(layer_order)}
    shown_layers: set[str] = set()
    shown_hit_legend = False

    # Centelladores
    for box in boxes:
        is_hit = box.id in hit_box_ids
        if is_hit:
            color = "#EF4444"
            opacity = 0.88
            legend_name = "Barra/tile impactada"
            show_leg = not shown_hit_legend
            shown_hit_legend = True
        else:
            color = layer_color_map[box.layer]
            opacity = 0.18 if has_event else 0.55
            legend_name = f"Capa {box.layer}"
            show_leg = box.layer not in shown_layers
            shown_layers.add(box.layer)

        hover = (
            f"<b>Capa {box.layer}</b> · Elemento #{box.bar_index}<br>"
            f"Centro: ({box.center[0]:.1f}, {box.center[1]:.1f}, {box.center[2]:.1f}) cm<br>"
            f"Tamaño: {box.size[0]:.1f}×{box.size[1]:.1f}×{box.size[2]:.1f} cm"
        )
        if is_hit:
            hover += "<br><b>★ Impactada por este evento</b>"

        fig.add_trace(_cuboid_mesh(box.center, box.size, color, opacity, legend_name, hover, showlegend=show_leg))

    xs = [float(b.center[0] - b.size[0] / 2.0) for b in boxes] + [float(b.center[0] + b.size[0] / 2.0) for b in boxes]
    ys = [float(b.center[1] - b.size[1] / 2.0) for b in boxes] + [float(b.center[1] + b.size[1] / 2.0) for b in boxes]
    zs = [float(b.center[2] - b.size[2] / 2.0) for b in boxes] + [float(b.center[2] + b.size[2] / 2.0) for b in boxes]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    z_min, z_max = min(zs), max(zs)

    # Placa de plomo si está activa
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
                opacity=0.30,
                name=f"Placa de plomo ({lead_t:g} cm)",
                hovertext=f"<b>Blindaje de plomo (Pb)</b><br>Espesor: {lead_t:g} cm<br>Altura z: {lead_z:g} cm",
                showlegend=True,
            )
        )

    # SiPMs
    sipm_pts = [pos for b in boxes for pos in b.sipm_positions]
    if sipm_pts:
        arr = np.asarray(sipm_pts, dtype=float)
        fig.add_trace(
            go.Scatter3d(
                x=arr[:, 0],
                y=arr[:, 1],
                z=arr[:, 2],
                mode="markers",
                marker=dict(size=2.8, color="#111827"),
                name="Sensores SiPM",
                hoverinfo="text",
                text=[f"SiPM ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) cm" for p in arr],
            )
        )

    if event is not None:
        z_top_plot = z_max + 10.0
        z_bot_plot = z_min - 10.0

        if abs(float(event.dz)) > 1e-6:
            t_top = (z_top_plot - float(event.z_cm)) / float(event.dz)
            t_bot = (z_bot_plot - float(event.z_cm)) / float(event.dz)
            p_top = np.array([event.x_cm, event.y_cm, event.z_cm]) + t_top * np.array([event.dx, event.dy, event.dz])
            p_bot = np.array([event.x_cm, event.y_cm, event.z_cm]) + t_bot * np.array([event.dx, event.dy, event.dz])
            fig.add_trace(
                go.Scatter3d(
                    x=[p_top[0], p_bot[0]],
                    y=[p_top[1], p_bot[1]],
                    z=[p_top[2], p_bot[2]],
                    mode="lines",
                    line=dict(color=ACCENT_GREEN, width=5),
                    name="Trayectoria real del muón",
                    hoverinfo="text",
                    text=(
                        f"<b>Muón #{event.event_id}</b><br>"
                        f"Energía: {event.energy_gev:.2f} GeV<br>"
                        f"θ real: {event.theta_deg:.2f}°"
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
        go.Histogram(x=valid, nbinsx=35, marker_color=ACCENT_BLUE, opacity=0.85, name="Eventos")
    )
    fig.add_vline(x=mean_val, line_dash="solid", line_color=ACCENT_RED, annotation_text=f"Media: {mean_val:.2f} MeV", annotation_position="top right")
    fig.add_vline(x=med_val, line_dash="dash", line_color=ACCENT_AMBER, annotation_text=f"Mediana: {med_val:.2f} MeV", annotation_position="top left")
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
        go.Histogram(x=positive, nbinsx=40, marker_color=ACCENT_TEAL, opacity=0.85, name="Eventos con señal (>0 p.e.)")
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
    edep, pe, trig = cols["total_edep_mev"], cols["total_n_fired"], cols["triggered"]
    eid, en, th = cols["event_id"], cols["energy_gev"], cols["theta_deg"]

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
                go.Scatter(x=edep[m], y=pe[m], mode="markers", marker=dict(size=6, color=color, opacity=0.72), name=label, hoverinfo="text", text=hover)
            )
    fig.update_layout(**_base_layout("Energía depositada vs. señal SiPM", "Energía depositada [MeV]", "Microceldas disparadas [p.e.]"))
    return fig


def make_theta_figure(events: list[Any] | dict[str, np.ndarray], config: dict[str, Any] | None = None) -> go.Figure:
    """Distribución angular cenital θ de todos los eventos vs. disparados + curva teórica."""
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
        pdf_rad = (n_pow + 1.0) * (np.cos(grid_rad) ** n_pow) * np.sin(grid_rad)
        pdf_deg = pdf_rad * (np.pi / 180.0)
        bin_width = (t_max - t_min) / 30.0 if t_max > t_min else 1.0
        scaled = pdf_deg * th_vals.size * bin_width
        fig.add_trace(go.Scatter(x=grid_deg, y=scaled, mode="lines", line=dict(color=ACCENT_RED, width=2.5), name=f"Teoría cos^{n_pow:g}(θ)·sin(θ)"))

    fig.update_layout(**_base_layout("Ángulo de llegada (θ = 0° es vertical)", "Ángulo cenital θ [°]", "Cantidad de eventos"), barmode="overlay")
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
        return _empty_figure("Resolución angular (error 3D)", "No hubo suficientes eventos con ≥2 puntos en X e Y para reconstruir trazas.")

    mean_val = float(np.mean(valid))
    med_val = float(np.median(valid))

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=valid, nbinsx=30, marker_color=ACCENT_AMBER, opacity=0.85, name="Error Δψ"))
    fig.add_vline(x=mean_val, line_dash="solid", line_color=ACCENT_RED, annotation_text=f"Media: {mean_val:.2f}°", annotation_position="top right")
    fig.add_vline(x=med_val, line_dash="dash", line_color=PRIMARY_BLUE, annotation_text=f"Mediana: {med_val:.2f}°", annotation_position="top left")
    fig.update_layout(**_base_layout("Precisión angular del telescopio", "Error angular 3D Δψ [°]", "Trazas reconstruidas"))
    return fig


def make_tilt_opacity_figure(volcano_name: str, density_g_cm3: float, selected_tilt_deg: float) -> go.Figure:
    """Curva de espesor de roca atravesado y energía mínima vs. inclinación topográfica."""
    survey = TopographicSurvey(volcano_name=volcano_name)
    tilts = np.linspace(0.0, 25.0, 51)
    paths = [survey.rock_path_m(float(t)) for t in tilts]
    e_mins = [calculate_rock_opacity(p, density_g_cm3=density_g_cm3).min_energy_gev for p in paths]

    sel_path = survey.rock_path_m(float(selected_tilt_deg))
    sel_emin = calculate_rock_opacity(sel_path, density_g_cm3=density_g_cm3).min_energy_gev

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=tilts, y=paths, mode="lines", name="Espesor de roca [m]", line=dict(color=PRIMARY_BLUE, width=2.5)), secondary_y=False)
    fig.add_trace(go.Scatter(x=tilts, y=np.maximum(e_mins, 1.0), mode="lines", name="Energía mínima E_min [GeV]", line=dict(color=ACCENT_RED, width=2.5, dash="dash")), secondary_y=True)
    fig.add_trace(go.Scatter(x=[selected_tilt_deg], y=[sel_path], mode="markers", marker=dict(size=10, color=ACCENT_AMBER, line=dict(color=PRIMARY_BLUE, width=1.5)), name="Tu ángulo elegido"), secondary_y=False)
    if np.isfinite(sel_emin):
        fig.add_trace(go.Scatter(x=[selected_tilt_deg], y=[max(sel_emin, 1.0)], mode="markers", marker=dict(size=9, color=ACCENT_RED, symbol="diamond"), showlegend=False), secondary_y=True)

    fig.update_layout(**_base_layout(f"Efecto de inclinar el telescopio ({volcano_name.title()})", "Inclinación sobre el horizonte [°]", height=370))
    fig.update_yaxes(title_text="Espesor de roca [m]", secondary_y=False)
    fig.update_yaxes(title_text="Energía mínima E_min [GeV]", type="log", secondary_y=True)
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
    fig.add_trace(go.Scatter(x=dt, y=gauss_fwd, mode="lines", fill="tozeroy", fillcolor="rgba(21,128,61,0.22)", line=dict(color=ACCENT_GREEN, width=2.5), name=f"Desde el volcán (+{mu:.2f} ns)"))
    fig.add_trace(go.Scatter(x=dt, y=gauss_bwd, mode="lines", fill="tozeroy", fillcolor="rgba(197,48,48,0.20)", line=dict(color=ACCENT_RED, width=2.5), name=f"Por la espalda (-{mu:.2f} ns)"))
    fig.add_vline(x=0.0, line_dash="dot", line_color="#475569", annotation_text="Corte Δt = 0", annotation_position="top")
    fig.update_layout(**_base_layout(f"Separación Tiempo de Vuelo (ToF): {n_sigmas:.1f}σ", "Δt = t_trasera − t_frontal [ns]", "Densidad de probabilidad", height=370))
    return fig


def make_exposure_figure(
    rock_path_m: float,
    density_g_cm3: float,
    solid_angle_sr: float,
    selected_panels: int,
    selected_months: float,
) -> go.Figure:
    """Precisión relativa en densidad δρ/ρ [%] frente a meses de campaña."""
    months_grid = np.linspace(1.0, 24.0, 47)
    fig = go.Figure()
    panel_options = sorted({1, 2, 4, int(selected_panels)})
    colors = {1: "#64748B", 2: ACCENT_BLUE, 4: ACCENT_TEAL}

    for n_pan in panel_options:
        est = ModularExposureEstimator(panel_area_m2=1.0, n_panels=n_pan)
        precs = [
            est.estimate_counts(rock_path_m, float(m) * 30.4375, solid_angle_sr=solid_angle_sr, density_g_cm3=density_g_cm3)["density_precision_pct"]
            for m in months_grid
        ]
        fig.add_trace(go.Scatter(x=months_grid, y=precs, mode="lines", name=f"{n_pan} panel{'es' if n_pan > 1 else ''} ({n_pan} m²)", line=dict(color=colors.get(n_pan, ACCENT_AMBER), width=2.5)))

    sel_res = ModularExposureEstimator(panel_area_m2=1.0, n_panels=int(selected_panels)).estimate_counts(
        rock_path_m, float(selected_months) * 30.4375, solid_angle_sr=solid_angle_sr, density_g_cm3=density_g_cm3
    )
    fig.add_trace(go.Scatter(x=[selected_months], y=[sel_res["density_precision_pct"]], mode="markers", marker=dict(size=11, color=ACCENT_AMBER, line=dict(color=PRIMARY_BLUE, width=1.5)), name="Tu campaña elegida"))
    fig.update_layout(**_base_layout("Precisión estadística en densidad vs. tiempo", "Meses de toma de datos", "Incertidumbre relativa δρ/ρ [%]", height=370))
    fig.update_yaxes(rangemode="tozero")
    return fig


def make_gravimetry_figure(density_contrast: float, radius_m: float, depth_m: float) -> go.Figure:
    """Perfil de anomalía gravimétrica sobre una cámara magmática esférica."""
    offsets = np.linspace(-3000.0, 3000.0, 121)
    anomalies = [GravimetryCoupling.sphere_anomaly_mgal(density_contrast, radius_m, depth_m, offset_m=float(x)) for x in offsets]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=offsets / 1000.0, y=anomalies, mode="lines", fill="tozeroy", fillcolor="rgba(43,108,176,0.16)", line=dict(color=PRIMARY_BLUE, width=2.5), name="Δg esférica"))
    fig.add_hline(y=0.0, line_dash="dot", line_color="#64748B")
    fig.update_layout(**_base_layout("Perfil gravimétrico de cámara magmática profunda", "Distancia horizontal al eje del volcán [km]", "Anomalía gravimétrica Δg [mGal]", height=370))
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
        fig.add_trace(go.Scatter(x=vals, y=[r if r is not None else np.nan for r in rates], error_y=dict(type="data", array=rate_errs, visible=True), mode="lines+markers", name="Tasa de detección [Hz]", line=dict(color=PRIMARY_BLUE, width=2.5), marker=dict(size=8)), secondary_y=False)
    if any(a is not None for a in res_deg):
        fig.add_trace(go.Scatter(x=vals, y=[a if a is not None else np.nan for a in res_deg], mode="lines+markers", name="Resolución angular [°]", line=dict(color=ACCENT_AMBER, width=2.5, dash="dash"), marker=dict(size=8, symbol="diamond")), secondary_y=True)

    fig.update_layout(**_base_layout(f"Compromiso diseño: Tasa vs. Nitidez al variar '{param}'", param, height=410))
    fig.update_yaxes(title_text="Tasa estimada [Hz]", secondary_y=False)
    fig.update_yaxes(title_text="Error angular medio [°] (menor = más nítido)", secondary_y=True)
    return fig


def explain_summary_plain_language(summary: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """Genera 3–5 frases claras en español llano interpretando el resultado de la simulación."""
    notes: list[str] = []
    n_ev = int(summary.get("n_events", 0))
    n_trig = int(summary.get("n_triggered", 0))
    n_cross = int(summary.get("n_cross_all_layers", 0))
    rate = summary.get("weighted_rate_hz")
    if rate is not None:
        notes.append(
            f"**Ritmo de detección:** en la vida real, este telescopio captaría aproximadamente "
            f"**{rate:.2f} muones por segundo** (~**{float(rate) * 60.0:.0f} por minuto**). De {n_ev} muones simulados, "
            f"{n_cross} atravesaron todas las capas y **{n_trig}** activaron el trigger."
        )
    else:
        notes.append(
            f"**Modo haz de laboratorio:** de {n_ev} muones disparados hacia el detector, "
            f"**{n_trig}** activaron el trigger ({n_cross} cruzaron todas las capas)."
        )

    mean_pe = summary.get("mean_n_fired_per_channel")
    n_cells = int(config.get("sipm", {}).get("microcells", 18980))
    if mean_pe is not None and n_cells > 0:
        occ_pct = 100.0 * float(mean_pe) / n_cells
        estado = "en régimen **totalmente lineal** (sin saturación)" if occ_pct < 15.0 else ("con **buen margen dinámico**" if occ_pct < 40.0 else "cerca de la **saturación**; conviene revisar la ganancia o el acoplamiento")
        notes.append(f"**Salud del sensor SiPM:** cada canal disparó en promedio **{mean_pe:.0f} de {n_cells:,} microceldas** ({occ_pct:.1f}% de ocupación), operando {estado}.")

    ang = summary.get("mean_angular_resolution_deg")
    if ang is not None:
        calidad = "muy buena nitidez para distinguir detalles finos del volcán" if ang < 5.0 else ("nitidez intermedia (subir la separación entre capas la mejora)" if ang < 10.0 else "imagen algo borrosa; prueba aumentar la separación entre capas (`layer_gap`)")
        notes.append(f"**Nitidez angular:** el error medio al reconstruir de dónde vino cada muón fue de **{ang:.2f}°**, lo que da {calidad}.")

    partes = []
    if int(summary.get("n_stopped_in_lead", 0)) > 0:
        partes.append(f"{int(summary['n_stopped_in_lead'])} frenados por el plomo")
    if int(summary.get("n_rejected_by_ml", 0)) > 0:
        partes.append(f"{int(summary['n_rejected_by_ml'])} descartados por la red neuronal (ML)")
    if int(summary.get("n_absorbed_in_volcano", 0)) > 0:
        partes.append(f"{int(summary['n_absorbed_in_volcano'])} absorbidos por la roca del volcán")
    if int(summary.get("n_rejected_by_tof", 0)) > 0:
        partes.append(f"{int(summary['n_rejected_by_tof'])} rechazados por entrar de espalda (ToF)")
    if partes:
        notes.append("**Filtros de limpieza activos:** " + ", ".join(partes) + ".")
    else:
        notes.append("**Filtros de limpieza:** ningún evento requirió rechazo por plomo/ML/ToF en esta muestra (activa el modo volcán o la radiación ambiental para ver su efecto).")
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
