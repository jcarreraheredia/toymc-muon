"""Aplicación web interactiva de MuonToy v1 (Streamlit + Plotly)."""

from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from muontoy.background import ENVIRONMENTS
from muontoy.output import save_run
from muontoy.scan import run_scan
from muontoy.simulate import simulate
from muontoy.sipm import effective_dcr_hz
from muontoy.ui_plots import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    explain_summary_plain_language,
    get_presets,
    list_saved_runs,
    make_angular_res_figure,
    make_detector_3d_figure,
    make_edep_figure,
    make_energy_vs_pe_figure,
    make_exposure_figure,
    make_gravimetry_figure,
    make_hit_map_figure,
    make_pe_figure,
    make_scan_figure,
    make_theta_figure,
    make_tilt_opacity_figure,
    make_tof_figure,
)
from muontoy.volcano import (
    GravimetryCoupling,
    ModularExposureEstimator,
    TimeOfFlightFilter,
    TopographicSurvey,
    calculate_rock_opacity,
)

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="MuonToy — Muografía Volcánica Interactiva",
    page_icon="🌋",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .plain-box {
        background-color: #EBF4FF;
        border-left: 5px solid #1A365D;
        padding: 0.9rem 1.15rem;
        border-radius: 6px;
        margin: 0.5rem 0 1.0rem 0;
        color: #1A202C;
      }
      .step-card {
        background-color: #F4F7FB;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 0.85rem 1.0rem;
        height: 100%;
      }
      .event-badge-ok {
        display: inline-block; background: #DCFCE7; color: #166534;
        padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.85rem;
      }
      .event-badge-no {
        display: inline-block; background: #FEE2E2; color: #991B1B;
        padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.85rem;
      }
      .small-caption {
        color: #475569; font-size: 0.88rem; margin-top: -0.5rem; margin-bottom: 0.8rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

GLOSSARY_ITEMS: list[tuple[str, str, str]] = [
    ("Muón", "Partícula cósmica", "Partícula parecida al electrón pero ~200 veces más pesada. Llega desde la atmósfera y puede atravesar cientos de metros o kilómetros de roca."),
    ("Muografía", "Técnica", "Como una radiografía gigante hecha con muones naturales: las zonas más densas (roca sólida) absorben más muones que las menos densas (huecos o magma caliente)."),
    ("Centellador (EJ-200 / BC-408)", "Detector", "Plástico especial que emite destellos microscópicos de luz azul cuando un muón lo cruza."),
    ("SiPM (MicroFC-60035)", "Sensor de luz", "Fotomultiplicador de silicio de 6×6 mm con 18,980 microceldas que convierte cada destello de luz en un pulso eléctrico medible."),
    ("Fotoelectrón (p.e.)", "Unidad de señal", "Cantidad de avalanchas eléctricas generadas en el SiPM. Un muón produce cientos o miles de p.e., mientras el ruido térmico suele ser de 1 a 3 p.e."),
    ("DCR (Dark Count Rate)", "Ruido térmico", "Falsos pulsos que produce el SiPM incluso en oscuridad total debido al calor. Baja mucho en la montaña fría (-5 °C) respecto al laboratorio (21 °C)."),
    ("Crosstalk óptico (OCT)", "Ruido del SiPM", "Cuando una microcelda se dispara y su luz enciende accidentalmente a una vecina (~12% de probabilidad)."),
    ("Afterpulsing (AP)", "Ruido del SiPM", "Portadores atrapados en impurezas del silicio que se liberan un instante después y generan un pulso retardado (~2%)."),
    ("Distribución de Landau", "Física de energía", "Forma asimétrica de la energía que deja un muón en plástico delgado: tiene un pico principal y una cola larga hacia valores altos (electrones delta)."),
    ("Trigger (coincidencia)", "Electrónica", "Regla de decisión para guardar un evento: exigir que al menos 3 capas se enciendan casi al mismo tiempo (ventana de 20 ns)."),
    ("Placa de plomo (Pb)", "Blindaje físico", "Lámina densa colocada entre capas para frenar rayos gamma naturales de la roca volcánica sin detener los muones rápidos."),
    ("Tiempo de Vuelo (ToF)", "Filtro direccional", "Diferencia de tiempo Δt entre la capa frontal y trasera (~2 ns). Su signo distingue si el muón vino del volcán o por la espalda desde el cielo abierto."),
    ("Resolución angular (Δψ)", "Calidad de imagen", "Error en grados al reconstruir la dirección del muón. Separar más las capas actúa como el zoom de una cámara y reduce este error."),
    ("Opacidad (m.w.e.)", "Volcanología", "Espesor efectivo de roca expresado en metros de agua equivalente (1 m.w.e. = 100 g/cm²)."),
    ("Gravimetría (Bouguer)", "Geofísica", "Medición de pequeñísimas variaciones de la gravedad en mGal. Complementa a la muografía revelando la masa profunda donde ya no llegan muones."),
    ("Monte Carlo", "Simulación", "Método que lanza miles de 'muones virtuales' siguiendo probabilidades físicas reales para predecir cómo se comportará el telescopio antes de construirlo."),
    ("Deep Learning (ML)", "Filtro inteligente", "Red neuronal en PyTorch que analiza 7 pistas físicas del evento (alineación χ², capas, energía, tiempo) para descartar ruido accidental."),
]


def _default_layer_gap(cfg: dict[str, Any]) -> float:
    layers = cfg["detector"]["layers"]
    if len(layers) >= 2:
        return float(abs(layers[1]["z_cm"] - layers[0]["z_cm"]))
    return 10.0


def _apply_geometry_to_config(
    cfg: dict[str, Any],
    kind: str,
    layer_gap: float,
    count_or_grid: int,
    width_cm: float,
    pitch_cm: float,
    material: str,
) -> None:
    cfg["detector"]["material"] = material
    new_layers: list[dict[str, Any]] = []
    if kind == "bars":
        for i, (name, axis) in enumerate(zip(["X1", "Y1", "X2", "Y2"], ["x", "y", "x", "y"])):
            new_layers.append(
                {
                    "name": name,
                    "z_cm": float(i * layer_gap),
                    "kind": "bars",
                    "axis": axis,
                    "count": int(count_or_grid),
                    "thickness_cm": 1.0,
                    "width_cm": float(width_cm),
                    "length_cm": float(max(count_or_grid * pitch_cm, width_cm)),
                    "pitch_cm": float(pitch_cm),
                    "sipm_ends": "both",
                }
            )
    else:
        grid_n = int(np.clip(count_or_grid, 2, 6))
        for i in range(4):
            new_layers.append(
                {
                    "name": f"T{i + 1}",
                    "z_cm": float(i * layer_gap),
                    "kind": "tiles",
                    "grid": [grid_n, grid_n],
                    "tile_size_cm": [float(width_cm), float(width_cm)],
                    "thickness_cm": 1.0,
                    "pitch_cm": [float(pitch_cm), float(pitch_cm)],
                    "sipm": "face",
                }
            )
    cfg["detector"]["layers"] = new_layers
    if len(new_layers) >= 3:
        cfg.setdefault("lead_shield", {})["z_cm"] = float(0.5 * (new_layers[1]["z_cm"] + new_layers[2]["z_cm"]))


def _run_simulation_safe(cfg: dict[str, Any], n_events: int, seed: int) -> dict[str, Any]:
    run_cfg = copy.deepcopy(cfg)
    run_cfg["run"]["n_events"] = int(n_events)
    run_cfg["run"]["seed"] = int(seed)
    return simulate(run_cfg, n_events=int(n_events), seed=int(seed), show_progress=False)


def _format_rate(summary: dict[str, Any]) -> tuple[str, str]:
    rate = summary.get("weighted_rate_hz")
    err = summary.get("rate_uncertainty_hz")
    if rate is None:
        return "Modo haz", "Sin tasa cósmica"
    if err is not None:
        return f"{rate:.3f} Hz", f"± {err:.3f} Hz (~{rate * 60:.0f}/min)"
    return f"{rate:.3f} Hz", f"~{rate * 60:.0f} muones/min"


def _resolve_doc_path(primary: str, fallback: str) -> Path | None:
    p1 = PROJECT_ROOT / primary
    if p1.exists():
        return p1
    p2 = PROJECT_ROOT / fallback
    if p2.exists():
        return p2
    return None


def _render_onboarding() -> None:
    st.title("🌋 MuonToy — Simulador Interactivo de Muografía Volcánica")
    st.caption(
        "Explora cómo un telescopio de centelladores y sensores SiPM detecta muones cósmicos, "
        "filtra la radiación volcánica y permite hacer radiografías del interior de volcanes como el Cotopaxi o el Antisana."
    )
    with st.expander("👋 ¿Nuevo aquí? Cómo funciona la muografía en 30 segundos", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown("<div class='step-card'><b>1. Rayos cósmicos</b><br>Constantemente caen muones del cielo. Son inofensivos y pueden atravesar rocas enormes.</div>", unsafe_allow_html=True)
        c2.markdown("<div class='step-card'><b>2. Destellos y SiPM</b><br>Al cruzar 4 capas de plástico especial (EJ-200), producen luz azul que miden los sensores de silicio (SiPM).</div>", unsafe_allow_html=True)
        c3.markdown("<div class='step-card'><b>3. Filtros de ruido</b><br>Separamos muones reales del ruido usando una placa de plomo, tiempo de vuelo (ToF) y una red neuronal.</div>", unsafe_allow_html=True)
        c4.markdown("<div class='step-card'><b>4. Mapa del volcán</b><br>Contar cuántos muones atraviesan cada ángulo revela zonas densas (roca) y zonas livianas (magma o cavidades).</div>", unsafe_allow_html=True)


def _build_sidebar_config(presets: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], int, int, bool]:
    st.sidebar.header("🎛️ Controles de Simulación")
    selected_preset_key = st.sidebar.selectbox(
        "Escenario rápido",
        options=list(presets.keys()),
        format_func=lambda k: presets[k]["label"],
        help="Elige un experimento preconfigurado para empezar al instante.",
    )
    preset = presets[selected_preset_key]
    st.sidebar.info(preset["description"])

    cfg = copy.deepcopy(preset["config"])
    default_n = int(cfg["run"].get("n_events", 500))
    default_seed = int(cfg["run"].get("seed", 12345))
    default_gap = _default_layer_gap(cfg)
    first_layer = cfg["detector"]["layers"][0]
    default_kind = str(first_layer.get("kind", "bars")).lower()
    default_count = int(first_layer.get("count", 5)) if default_kind == "bars" else int(first_layer.get("grid", [3, 3])[0])
    default_width = float(first_layer.get("width_cm", 5.0)) if default_kind == "bars" else float(first_layer.get("tile_size_cm", [10.0, 10.0])[0])
    default_pitch = float(first_layer.get("pitch_cm", 5.2)) if default_kind == "bars" else float(first_layer.get("pitch_cm", [10.2, 10.2])[0])

    run_clicked = st.sidebar.button("▶ Ejecutar simulación", type="primary", width="stretch")

    st.sidebar.subheader("Ajustes rápidos")
    n_events = st.sidebar.slider("Muones a simular", 100, 10000, min(max(default_n, 100), 10000), 100)
    layer_gap = st.sidebar.slider("Separación entre capas [cm]", 5.0, 40.0, float(np.clip(default_gap, 5.0, 40.0)), 1.0)
    loss_options = ["landau", "gaussian", "constant"]
    cur_loss = str(cfg.get("energy_loss", {}).get("model", "landau")).lower()
    cfg.setdefault("energy_loss", {})["model"] = st.sidebar.selectbox(
        "Modelo de pérdida de energía",
        options=loss_options,
        index=loss_options.index(cur_loss) if cur_loss in loss_options else 0,
        format_func=lambda m: {"landau": "Landau (realista, asimétrico)", "gaussian": "Gaussiano (simétrico)", "constant": "Constante + fluctuación"}[m],
    )

    st.sidebar.markdown("**Módulos físicos activos**")
    cfg.setdefault("sipm", {})["noise_enabled"] = st.sidebar.toggle("Ruido SiPM real (DCR / OCT / AP)", value=bool(cfg.get("sipm", {}).get("noise_enabled", True)))
    cfg.setdefault("environmental_background", {})["enabled"] = st.sidebar.toggle("Radiación ambiental volcánica", value=bool(cfg.get("environmental_background", {}).get("enabled", False)))
    cfg.setdefault("lead_shield", {})["enabled"] = st.sidebar.toggle("Placa de plomo protectora", value=bool(cfg.get("lead_shield", {}).get("enabled", False)))
    cfg.setdefault("ml_filter", {})["enabled"] = st.sidebar.toggle("Filtro Deep Learning (ML)", value=bool(cfg.get("ml_filter", {}).get("enabled", False)))
    volcano_on = st.sidebar.toggle("Modo Volcán (roca + ToF)", value=bool(cfg.get("volcano_mode", {}).get("enabled", False)))
    cfg.setdefault("volcano_mode", {})["enabled"] = volcano_on

    with st.sidebar.expander("⚙️ Ajustes avanzados (geometría, SiPM y trigger)", expanded=False):
        geom_kind = st.selectbox("Tipo de capas", ["bars", "tiles"], index=0 if default_kind == "bars" else 1, format_func=lambda k: "Barras cruzadas (X–Y)" if k == "bars" else "Baldosas cuadradas (tiles)")
        material = st.selectbox("Material centellador", ["EJ200", "BC408"], index=0 if str(cfg["detector"]["material"]).upper() == "EJ200" else 1)
        count_or_grid = st.slider("Barras por capa" if geom_kind == "bars" else "Lado de cuadrícula (N×N)", 2 if geom_kind == "tiles" else 3, 6 if geom_kind == "tiles" else 12, int(np.clip(default_count, 2 if geom_kind == "tiles" else 3, 6 if geom_kind == "tiles" else 12)))
        width_cm = st.number_input("Ancho de barra [cm]" if geom_kind == "bars" else "Lado de baldosa [cm]", 1.0, 25.0, float(default_width), 0.5)
        pitch_cm = st.number_input("Separación centro-centro (pitch) [cm]", 1.0, 30.0, float(max(default_pitch, width_cm)), 0.2)
        _apply_geometry_to_config(cfg, geom_kind, layer_gap, count_or_grid, width_cm, pitch_cm, material)

        if str(cfg["source"]["kind"]).lower() == "cosmic":
            cfg["source"]["cos_power"] = float(st.slider("Exponente angular (cosⁿθ)", 0.0, 12.0, float(cfg["source"].get("cos_power", 2.0)), 0.5))
        seed = int(st.number_input("Semilla aleatoria (reproducibilidad)", value=default_seed, step=1))

        temp_c = st.slider("Temperatura ambiente [°C]", -20.0, 45.0, float(cfg["sipm"].get("temperature_c", 21.0)), 1.0)
        cfg["sipm"]["temperature_c"] = float(temp_c)
        st.caption(f"DCR efectivo a {temp_c:+.0f} °C: **{effective_dcr_hz(cfg['sipm']) / 1000:.0f} kHz**")
        cfg["trigger"]["threshold_pe"] = float(st.slider("Umbral de trigger [p.e.]", 1.0, 100.0, float(cfg["trigger"].get("threshold_pe", 10.0)), 1.0))
        cfg["trigger"]["min_layers"] = int(st.slider("Capas mínimas en coincidencia", 2, len(cfg["detector"]["layers"]), int(cfg["trigger"].get("min_layers", 3))))
        cfg["trigger"]["window_ns"] = float(st.slider("Ventana de coincidencia [ns]", 2.0, 100.0, float(cfg["trigger"].get("window_ns", 20.0)), 1.0))

        env_names = list(ENVIRONMENTS.keys())
        cur_env = str(cfg.get("environmental_background", {}).get("environment", "cotopaxi")).lower()
        cfg["environmental_background"]["environment"] = st.selectbox("Tipo de roca / entorno", env_names, index=env_names.index(cur_env) if cur_env in env_names else 0, format_func=lambda k: ENVIRONMENTS[k].name)
        cfg["lead_shield"]["thickness_cm"] = float(st.slider("Grosor placa de plomo [cm]", 0.5, 10.0, float(cfg["lead_shield"].get("thickness_cm", 2.0)), 0.5))
        cfg["ml_filter"]["threshold"] = float(st.slider("Umbral de probabilidad ML", 0.1, 0.95, float(cfg["ml_filter"].get("threshold", 0.5)), 0.05))
        if volcano_on:
            cfg["volcano_mode"]["target"] = st.selectbox("Volcán objetivo", ["cotopaxi", "antisana"], index=0 if str(cfg["volcano_mode"].get("target", "cotopaxi")).lower() == "cotopaxi" else 1, format_func=str.title)
            cfg["volcano_mode"]["tilt_deg"] = float(st.slider("Inclinación topográfica [°]", 0.0, 25.0, float(cfg["volcano_mode"].get("tilt_deg", 10.0)), 1.0))
            cfg["volcano_mode"]["rock_path_m"] = float(st.slider("Espesor de roca atravesado [m]", 100.0, 4000.0, float(cfg["volcano_mode"].get("rock_path_m", 800.0)), 50.0))
            cfg["volcano_mode"]["tof_filter"] = st.toggle("Filtro Tiempo de Vuelo (ToF)", value=bool(cfg["volcano_mode"].get("tof_filter", True)))
            cfg["volcano_mode"]["fast_output_ps"] = float(st.slider("Resolución Fast Output [ps]", 100.0, 1000.0, float(cfg["volcano_mode"].get("fast_output_ps", 300.0)), 50.0))

    return cfg, n_events, seed, run_clicked


def _render_simulator_tab(result: dict[str, Any]) -> None:
    summary, cfg, events, hits, boxes = result["summary"], result["config"], result["events"], result["hits"], result["boxes"]
    rate_val, rate_delta = _format_rate(summary)
    trig_eff = summary.get("trigger_efficiency")
    ang_res = summary.get("mean_angular_resolution_deg")
    n_filtered = int(summary.get("n_stopped_in_lead", 0)) + int(summary.get("n_rejected_by_ml", 0)) + int(summary.get("n_absorbed_in_volcano", 0)) + int(summary.get("n_rejected_by_tof", 0))

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Eventos con trigger", f"{summary['n_triggered']} / {summary['n_events']}", f"{(summary.get('overall_efficiency') or 0.0):.1%} del total")
    k2.metric("Eficiencia de trigger", f"{trig_eff:.1%}" if trig_eff is not None else "n/a", f"{summary['n_cross_all_layers']} cruzaron las 4 capas")
    k3.metric("Tasa estimada", rate_val, rate_delta)
    k4.metric("Resolución angular", f"{ang_res:.2f}°" if ang_res is not None else "n/a", f"{summary.get('n_tracks_reconstructed', 0)} trazas")
    k5.metric("Eventos filtrados", str(n_filtered), "Pb / ML / Volcán / ToF")

    lines_html = []
    for line in explain_summary_plain_language(summary, cfg):
        formatted = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
        formatted = re.sub(r"`(.+?)`", r"<code>\1</code>", formatted)
        lines_html.append(f"<li>{formatted}</li>")
    st.markdown(f"<div class='plain-box'><b>💡 Interpretación rápida</b><ul style='margin:0.35rem 0 0 1.2rem;'>{''.join(lines_html)}</ul></div>", unsafe_allow_html=True)

    st.subheader("🧭 Visor 3D del telescopio e inspector de eventos")
    filter_choice = st.radio("Filtrar eventos para inspeccionar:", ["Con trigger", "Cruzan las 4 capas", "Rechazados por ML", "Absorbidos en plomo/volcán", "Todos"], horizontal=True)
    if filter_choice == "Con trigger":
        filtered_events = [e for e in events if e.triggered]
    elif filter_choice == "Cruzan las 4 capas":
        filtered_events = [e for e in events if e.crosses_all_layers]
    elif filter_choice == "Rechazados por ML":
        filtered_events = [e for e in events if e.triggered and not e.ml_passed]
    elif filter_choice == "Absorbidos en plomo/volcán":
        filtered_events = [e for e in events if e.stopped_in_lead or e.absorbed_in_volcano]
    else:
        filtered_events = list(events)

    col_3d, col_info = st.columns([2.2, 1.0])
    if not filtered_events:
        with col_3d:
            st.warning(f"No hay eventos en la categoría «{filter_choice}». Mostrando solo la geometría.")
            st.plotly_chart(make_detector_3d_figure(boxes, cfg), width="stretch")
    else:
        with col_info:
            ids = [int(e.event_id) for e in filtered_events]
            if "inspected_event_id" not in st.session_state or st.session_state["inspected_event_id"] not in ids:
                st.session_state["inspected_event_id"] = ids[0]
            bcol1, bcol2 = st.columns([1, 1])
            if bcol1.button("🎲 Evento aleatorio", width="stretch"):
                st.session_state["inspected_event_id"] = random.choice(ids)
            chosen_id = bcol2.selectbox("ID de evento", ids, index=ids.index(st.session_state["inspected_event_id"]), label_visibility="collapsed")
            st.session_state["inspected_event_id"] = int(chosen_id)
            selected_event = next(e for e in filtered_events if int(e.event_id) == int(chosen_id))
            selected_hits = [h for h in hits if int(h.event_id) == int(chosen_id)]

            badge = "<span class='event-badge-ok'>✓ Trigger activado</span>" if selected_event.triggered else "<span class='event-badge-no'>✗ Sin trigger</span>"
            st.markdown(f"### Evento #{selected_event.event_id}  {badge}", unsafe_allow_html=True)
            st.markdown(
                f"""
                - **Energía del muón:** `{selected_event.energy_gev:.2f} GeV`
                - **Ángulo real (θ, φ):** `{selected_event.theta_deg:.2f}°`, `{selected_event.phi_deg:.1f}°`
                - **Ángulo reconstruido:** `{f"{selected_event.theta_reco_deg:.2f}°" if np.isfinite(selected_event.theta_reco_deg) else "n/a"}`
                - **Error angular 3D (Δψ):** `{f"{selected_event.angular_error_deg:.2f}°" if np.isfinite(selected_event.angular_error_deg) else "n/a"}`
                - **Energía depositada:** `{selected_event.total_edep_mev:.2f} MeV`
                - **Señal SiPM total:** `{selected_event.total_n_fired:,} p.e.`
                - **Probabilidad ML (es muón):** `{selected_event.ml_muon_prob:.2f}` (`{"Aceptado" if selected_event.ml_passed else "Rechazado"}`)
                - **Dirección ToF:** `{selected_event.tof_direction}`
                - **Detenido en plomo / volcán:** `{"Sí" if selected_event.stopped_in_lead else "No"}` / `{"Sí" if selected_event.absorbed_in_volcano else "No"}`
                """
            )
            active_hits = [h for h in selected_hits if h.n_fired > 0]
            if active_hits:
                with st.expander(f"Ver tabla de {len(active_hits)} señales en SiPM", expanded=False):
                    df_h = pd.DataFrame([{"Capa": h.layer, "Elem": h.bar_index, "MeV": round(h.edep_mev, 2), "p.e.": h.n_fired, "DCR": h.n_dark, "ns": round(h.time_ns, 2)} for h in active_hits])
                    st.dataframe(df_h, hide_index=True, width="stretch")

        with col_3d:
            st.plotly_chart(make_detector_3d_figure(boxes, cfg, event=selected_event, event_hits=selected_hits), width="stretch")

    st.divider()
    st.subheader("📊 Diagnóstico estadístico de la corrida")
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(make_edep_figure(events), width="stretch")
        st.markdown("<p class='small-caption'>Un muón pierde ~2 MeV por cm de plástico. Con 4 capas verás un pico cerca de 8 MeV.</p>", unsafe_allow_html=True)
    with g2:
        st.plotly_chart(make_pe_figure(events), width="stretch")
        st.markdown("<p class='small-caption'>Muestra cuántos fotoelectrones (celdas disparadas) sumó cada evento.</p>", unsafe_allow_html=True)

    g3, g4 = st.columns(2)
    with g3:
        st.plotly_chart(make_energy_vs_pe_figure(events), width="stretch")
        st.markdown("<p class='small-caption'>Una línea recta confirma que el SiPM mide sin saturarse.</p>", unsafe_allow_html=True)
    with g4:
        st.plotly_chart(make_theta_figure(events, cfg), width="stretch")
        st.markdown("<p class='small-caption'>Compara el ángulo real simulado contra la ley teórica cósmica.</p>", unsafe_allow_html=True)

    g5, g6 = st.columns(2)
    with g5:
        st.plotly_chart(make_hit_map_figure(hits, boxes), width="stretch")
        st.markdown("<p class='small-caption'>Las barras centrales suelen registrar más impactos por geometría.</p>", unsafe_allow_html=True)
    with g6:
        st.plotly_chart(make_angular_res_figure(events), width="stretch")
        st.markdown("<p class='small-caption'>Cuanto más cerca de 0°, más nítida será la imagen del volcán.</p>", unsafe_allow_html=True)

    st.divider()
    st.subheader("💾 Guardar y exportar resultados")
    ex1, ex2, ex3, ex4 = st.columns([2, 1, 1, 1])
    save_name = ex1.text_input("Nombre de carpeta en results/", value="streamlit_run", label_visibility="collapsed")
    if ex2.button("Guardar en results/", width="stretch"):
        safe_name = "".join(c for c in save_name if c.isalnum() or c in ("_", "-")) or "streamlit_run"
        out_dir = save_run(result, PROJECT_ROOT / "results" / safe_name, make_plots=False)
        st.success(f"Guardado en `{out_dir.relative_to(PROJECT_ROOT)}`.")
    ex3.download_button("⬇ Descargar summary.json", json.dumps(summary, indent=2, ensure_ascii=False), "summary.json", "application/json", width="stretch")
    ex4.download_button("⬇ Descargar config.yaml", yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), "config.yaml", "application/x-yaml", width="stretch")


def _render_volcano_planner_tab() -> None:
    st.subheader("🌋 Planificador instantáneo de muografía volcánica")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        volcano = st.selectbox("Volcán", ["cotopaxi", "antisana"], format_func=str.title)
        tilt_deg = st.slider("Inclinación topográfica [°]", 0.0, 25.0, 10.0, 0.5)
    with c2:
        use_topo = st.checkbox("Usar espesor topográfico automático", value=True)
        topo_path = TopographicSurvey(volcano_name=volcano).rock_path_m(tilt_deg)
        rock_path_m = topo_path if use_topo else st.slider("Espesor manual de roca [m]", 100.0, 4000.0, float(max(100.0, min(4000.0, topo_path))), 50.0)
        density = st.slider("Densidad media de la roca [g/cm³]", 1.8, 3.2, 2.65, 0.05)
    with c3:
        tof_dist_cm = st.slider("Separación frontal-trasera [cm]", 20.0, 150.0, 60.0, 5.0)
        fast_ps = st.slider("Jitter Fast Output SiPM [ps]", 100.0, 1000.0, 300.0, 25.0)
    with c4:
        n_panels = st.selectbox("Paneles de 1×1 m²", [1, 2, 4], index=0)
        months = st.slider("Duración de campaña [meses]", 1.0, 24.0, 6.0, 1.0)
        temp_mountain = st.slider("Temperatura en montaña [°C]", -15.0, 25.0, -5.0, 1.0)

    opacity = calculate_rock_opacity(rock_path_m, density_g_cm3=density)
    tof = TimeOfFlightFilter(distance_layers_cm=tof_dist_cm, sigma_timing_ps=fast_ps)
    n_sigmas = (2.0 * tof.expected_tof_ns) / tof.sigma_tof_ns
    exp_res = ModularExposureEstimator(panel_area_m2=1.0, n_panels=n_panels).estimate_counts(rock_path_m, months * 30.4375, solid_angle_sr=0.15, density_g_cm3=density)
    dcr_lab = effective_dcr_hz({"dcr_hz": 1_200_000.0, "temperature_c": 21.0}) / 1000.0
    dcr_mtn = effective_dcr_hz({"dcr_hz": 1_200_000.0, "temperature_c": temp_mountain}) / 1000.0

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Espesor de roca", f"{rock_path_m:.0f} m", f"{opacity.opacity_mwe:.0f} m.w.e.")
    m2.metric("E_min requerida", f"{opacity.min_energy_gev:.0f} GeV" if np.isfinite(opacity.min_energy_gev) else "∞")
    m3.metric("Separación ToF", f"{n_sigmas:.1f} σ", f"Δt = ±{tof.expected_tof_ns:.2f} ns")
    m4.metric("Muones esperados", f"{exp_res['expected_muon_counts']:,.0f}", f"{n_panels} m² · {months:g} meses")
    m5.metric("Precisión δρ/ρ", f"±{exp_res['density_precision_pct']:.2f}%")
    m6.metric("DCR en montaña", f"{dcr_mtn:.0f} kHz", f"{100 * (dcr_mtn - dcr_lab) / dcr_lab:+.0f}% vs 21 °C")

    p1, p2 = st.columns(2)
    p1.plotly_chart(make_tilt_opacity_figure(volcano, density, tilt_deg), width="stretch")
    p2.plotly_chart(make_tof_figure(tof_dist_cm, fast_ps), width="stretch")
    p3, p4 = st.columns(2)
    p3.plotly_chart(make_exposure_figure(rock_path_m, density, 0.15, n_panels, months), width="stretch")
    with p4:
        gc1, gc2, gc3 = st.columns(3)
        d_rho = gc1.slider("Δρ magma [g/cm³]", -1.0, 0.8, -0.4, 0.05)
        rad_m = gc2.slider("Radio cámara [m]", 100.0, 1200.0, 500.0, 50.0)
        depth_m = gc3.slider("Profundidad [m]", 300.0, 3000.0, 1200.0, 100.0)
        bouguer = GravimetryCoupling.bouguer_slab_mgal(d_rho, 2.0 * rad_m)
        st.plotly_chart(make_gravimetry_figure(d_rho, rad_m, depth_m), width="stretch")
        st.caption(f"Referencia rápida (placa de Bouguer equivalente de {2 * rad_m:.0f} m): **Δg ≈ {bouguer:+.2f} mGal**.")


def _render_scan_tab(active_cfg: dict[str, Any]) -> None:
    st.subheader("🔬 Barridos de diseño: el efecto «zoom» del telescopio")
    param_labels = {"layer_gap": "Separación entre capas [cm]", "pitch_cm": "Separación entre centros [cm]", "width_cm": "Ancho de barras [cm]", "count": "Número de barras por capa", "threshold_pe": "Umbral de trigger [p.e.]", "cos_power": "Exponente angular (cos_power)"}
    defaults_by_param = {"layer_gap": "5, 10, 15, 20, 25", "pitch_cm": "5.0, 5.2, 5.6, 6.2, 7.0", "width_cm": "3.0, 4.0, 5.0, 6.0", "count": "3, 4, 5, 6, 8", "threshold_pe": "5, 10, 25, 50, 100", "cos_power": "0, 2, 4, 6, 10"}
    s1, s2, s3, s4 = st.columns([2, 2, 1, 1])
    param = s1.selectbox("Parámetro a variar", list(param_labels.keys()), format_func=lambda k: param_labels[k])
    raw_values = s2.text_input("Valores (separados por coma)", value=defaults_by_param[param])
    scan_events = s3.number_input("Eventos / punto", 100, 5000, 500, 100)
    if s4.button("▶ Correr barrido", type="primary", width="stretch"):
        values = [float(v.strip()) for v in raw_values.split(",") if v.strip()]
        if len(values) < 2:
            st.warning("Ingresa al menos 2 valores separados por coma.")
        else:
            with st.spinner(f"Ejecutando barrido de '{param}'..."):
                st.session_state["last_scan"] = run_scan(copy.deepcopy(active_cfg), param_name=param, values=values, n_events=int(scan_events), seed=int(active_cfg["run"].get("seed", 12345)), output_dir=None)
    scan_data = st.session_state.get("last_scan")
    if scan_data is None:
        st.info("Elige un parámetro y pulsa **▶ Correr barrido**.")
        return
    st.plotly_chart(make_scan_figure(scan_data), width="stretch")
    df = pd.DataFrame(scan_data["results"])
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("⬇ Descargar tabla CSV", df.to_csv(index=False), f"scan_{scan_data['param_name']}.csv", "text/csv")


def _render_saved_runs_tab() -> None:
    st.subheader("📂 Comparador de corridas guardadas (`results/`)")
    runs = list_saved_runs(PROJECT_ROOT / "results")
    if not runs:
        st.info("Aún no hay corridas guardadas en `results/`.")
        return
    names = [r["name"] for r in runs]
    selected_names = st.multiselect("Selecciona corridas para comparar", names, default=names[: min(4, len(names))])
    chosen = [r for r in runs if r["name"] in selected_names]
    if chosen:
        comp_df = pd.DataFrame(
            [
                {
                    "Corrida": r["name"],
                    "Eventos": r["summary"].get("n_events"),
                    "Triggers": r["summary"].get("n_triggered"),
                    "Efic. global [%]": round(100.0 * r["summary"]["overall_efficiency"], 2) if r["summary"].get("overall_efficiency") is not None else None,
                    "Tasa [Hz]": round(r["summary"]["weighted_rate_hz"], 3) if r["summary"].get("weighted_rate_hz") is not None else None,
                    "Res. angular [°]": round(r["summary"]["mean_angular_resolution_deg"], 2) if r["summary"].get("mean_angular_resolution_deg") is not None else None,
                    "dE/dx": r["summary"].get("energy_loss", {}).get("model", "n/a"),
                }
                for r in chosen
            ]
        )
        st.dataframe(comp_df, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        fig_r = go.Figure(go.Bar(x=comp_df["Corrida"], y=comp_df["Tasa [Hz]"], marker_color=ACCENT_BLUE))
        fig_r.update_layout(title="Tasa estimada [Hz] por corrida", template="plotly_white", height=320)
        c1.plotly_chart(fig_r, width="stretch")
        fig_a = go.Figure(go.Bar(x=comp_df["Corrida"], y=comp_df["Res. angular [°]"], marker_color=ACCENT_AMBER))
        fig_a.update_layout(title="Resolución angular media [°]", template="plotly_white", height=320)
        c2.plotly_chart(fig_a, width="stretch")

    inspect_name = st.selectbox("Corrida", names)
    inspect_run = next(r for r in runs if r["name"] == inspect_name)
    with st.expander("Ver summary.json completo", expanded=False):
        st.json(inspect_run["summary"])
    if inspect_run["npz_path"]:
        with np.load(inspect_run["npz_path"]) as data:
            npz_dict = {k: data[k] for k in data.files}
        k1, k2 = st.columns(2)
        k1.plotly_chart(make_edep_figure(npz_dict), width="stretch")
        k2.plotly_chart(make_pe_figure(npz_dict), width="stretch")
        k3, k4 = st.columns(2)
        k3.plotly_chart(make_hit_map_figure(npz_dict), width="stretch")
        k4.plotly_chart(make_angular_res_figure(npz_dict), width="stretch")


def _render_docs_tab() -> None:
    st.subheader("📚 Glosario sencillo y bibliografía")
    q = st.text_input("🔍 Buscar término en el glosario", placeholder="Ej: muón, SiPM, Landau, ToF...").strip().lower()
    matches = [i for i in GLOSSARY_ITEMS if not q or q in i[0].lower() or q in i[1].lower() or q in i[2].lower()]
    if matches:
        st.dataframe(pd.DataFrame(matches, columns=["Término", "Categoría", "Explicación sencilla"]), hide_index=True, width="stretch")
    st.divider()
    bib_md_path = _resolve_doc_path("BIBLIOGRAFIA.md", "docs/BIBLIOGRAFIA_ES.md")
    bib_tex_path = _resolve_doc_path("referencias.bib", "docs/referencias.bib")
    d1, d2 = st.columns(2)
    if bib_md_path is not None:
        bib_md_text = bib_md_path.read_text(encoding="utf-8")
        d1.download_button("⬇ Descargar BIBLIOGRAFIA.md", bib_md_text, bib_md_path.name, "text/markdown", width="stretch")
        with st.expander("Ver bibliografía completa verificada (34 referencias)", expanded=False):
            st.markdown(bib_md_text)
    if bib_tex_path is not None:
        d2.download_button("⬇ Descargar referencias.bib (LaTeX / Zotero)", bib_tex_path.read_text(encoding="utf-8"), bib_tex_path.name, "application/x-bibtex", width="stretch")


def main() -> None:
    _render_onboarding()
    presets = get_presets()
    active_cfg, n_events, seed, run_clicked = _build_sidebar_config(presets)

    if "last_result" not in st.session_state:
        with st.spinner("Preparando simulación inicial de demostración..."):
            st.session_state["last_result"] = _run_simulation_safe(presets["laboratorio"]["config"], n_events=300, seed=12345)

    if run_clicked:
        with st.spinner(f"Simulando {n_events:,} muones cósmicos..."):
            st.session_state["last_result"] = _run_simulation_safe(active_cfg, n_events=n_events, seed=seed)
            st.session_state.pop("inspected_event_id", None)

    tab_sim, tab_volc, tab_scan, tab_cmp, tab_docs = st.tabs(
        ["🚀 Simulador y Visor 3D", "🌋 Planificador Volcánico", "🔬 Barridos de Diseño (Zoom)", "📂 Comparador de Corridas", "📚 Guía, Glosario y Bibliografía"]
    )
    with tab_sim:
        _render_simulator_tab(st.session_state["last_result"])
    with tab_volc:
        _render_volcano_planner_tab()
    with tab_scan:
        _render_scan_tab(active_cfg)
    with tab_cmp:
        _render_saved_runs_tab()
    with tab_docs:
        _render_docs_tab()


if __name__ == "__main__":
    main()
