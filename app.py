"""Aplicación web interactiva de MuonToy (Streamlit + Plotly).

Modos disponibles:
- Modo Libro (Guiado): recorrido paso a paso en 5 capítulos amigables.
- Modo Laboratorio (Libre): vista inicial limpia (3 KPIs + Visor 3D multi-traza
  e individual) con paneles desplegables e historial completo por sesión.
"""

from __future__ import annotations

import copy
import datetime as dt
import html
import json
import os
import random
import re
import tempfile
from pathlib import Path
from typing import Any

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_SCAN_POINTS = 15
MAX_RUN_HISTORY = 10
PUBLIC_MODE = (
    os.environ.get("MUONTOY_PUBLIC_MODE", "").strip().lower() in {"1", "true", "yes"}
    or Path("/mount/src").exists()
)
MAX_SIM_EVENTS = 3000 if PUBLIC_MODE else 10000
MAX_COST_CMP_EVENTS = 600 if PUBLIC_MODE else 1500
ROB_CUSTOM_EVENTS = 150 if PUBLIC_MODE else 300

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from muontoy.background import ENVIRONMENTS
from muontoy.economics import (
    COST_PROFILES,
    COST_SOURCES_METADATA,
    CostAssumptions,
    compare_geometries_cost_performance,
    estimate_detector_bom,
    get_profile_assumptions,
)
from muontoy.geometry import build_detector
from muontoy.output import save_run
from muontoy.robustness import evaluate_model_under_domain_shift
from muontoy.scan import run_scan
from muontoy.simulate import simulate
from muontoy.sipm import effective_dcr_hz
from muontoy.source import (
    altitude_em_background_factor,
    altitude_muon_flux_factor,
    altitude_overburden_g_cm2,
)
from muontoy.tomography import (
    ML_FILTER_PRESETS,
    invert_density_2d,
    simulate_muography_campaign,
)
from muontoy.ui_plots import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    PRIMARY_BLUE,
    SHAPE_LABELS,
    build_history_row,
    event_category_counts,
    explain_summary_plain_language,
    filter_events_by_category,
    get_presets,
    list_saved_runs,
    make_angular_res_figure,
    make_cost_pareto_figure,
    make_detector_3d_figure,
    make_edep_figure,
    make_energy_vs_pe_figure,
    make_exposure_figure,
    make_gravimetry_figure,
    make_hit_map_figure,
    make_ml_architecture_animation_figure,
    make_ml_feature_importance_figure,
    make_ml_per_geometry_figure,
    make_ml_robustness_figure,
    make_ml_roc_figure,
    make_ml_score_distribution_figure,
    make_ml_subtype_rejection_figure,
    make_multi_track_3d_figure,
    make_pe_figure,
    make_scan_figure,
    make_theta_figure,
    make_tilt_opacity_figure,
    make_tof_figure,
    make_tomography_inversion_figure,
    make_volcano_opacity_map_figure,
    summarize_activated_scintillators,
)
from muontoy.volcano import (
    SUPPORTED_VOLCANO_FORMATS,
    GravimetryCoupling,
    ModularExposureEstimator,
    ParametricVolcano3D,
    TimeOfFlightFilter,
    TopographicSurvey,
    calculate_rock_opacity,
    load_volcano_model,
)

PROJECT_ROOT = Path(__file__).resolve().parent

MODE_BOOK = "Modo Libro (Guiado)"
MODE_LAB = "Modo Laboratorio (Libre)"

VIEW_MULTI = "Todas las trazas juntas"
VIEW_SINGLE = "Inspeccionar 1 evento"

PANEL_CLEAN = "Vista limpia"
PANEL_EXPLAIN = "Interpretación"
PANEL_PLOTS = "Gráficas"
PANEL_HISTORY = "Historial de sesión"
PANEL_VOLCANO = "Planificador Volcán"
PANEL_ML = "Evaluación ML (PyTorch)"
PANEL_COST = "Costo vs. Rendimiento"
PANEL_SCAN = "Barridos (Zoom)"
PANEL_SAVED = "Corridas guardadas"
PANEL_EXPORT = "Guardar / Exportar"
PANEL_DOCS = "Glosario y Bibliografía"

CATEGORY_OPTIONS = [
    ("con_senal", "Todas con señal"),
    ("aceptados_ml", "Aceptadas por ML"),
    ("rechazados_ml", "Rechazadas por ML"),
    ("cruzan_todas", "Cruzan las 4 capas"),
    ("absorbidos", "Absorbidas (Pb / Volcán)"),
    ("todos", "Todos los eventos"),
]

st.set_page_config(
    page_title="MuonToy — Muografía Volcánica Interactiva",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .plain-box {
        background-color: #EBF4FF;
        border-left: 5px solid #1A365D;
        padding: 0.85rem 1.1rem;
        border-radius: 6px;
        margin: 0.4rem 0 0.85rem 0;
        color: #1A202C;
      }
      .book-card {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        color: #1E293B;
        line-height: 1.65;
      }
      .event-badge-ok {
        display: inline-block; background: #DCFCE7; color: #166534;
        padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.82rem;
      }
      .event-badge-warn {
        display: inline-block; background: #FEF3C7; color: #92400E;
        padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.82rem;
      }
      .event-badge-no {
        display: inline-block; background: #FEE2E2; color: #991B1B;
        padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.82rem;
      }
      .small-caption {
        color: #475569; font-size: 0.86rem; margin-top: -0.4rem; margin-bottom: 0.7rem;
      }
      .scint-chip {
        display: inline-block; background: #FEE2E2; color: #7F1D1D;
        border: 1px solid #FCA5A5; border-radius: 6px;
        padding: 2px 8px; margin: 2px 4px 2px 0; font-size: 0.80rem; font-weight: 600;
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
        names = ["X1", "Y1", "X2", "Y2"]
        axes = ["x", "y", "x", "y"]
        for i, (name, axis) in enumerate(zip(names, axes)):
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
    elif kind == "triangular_bars":
        names = ["T1_X", "T2_Y", "T3_X", "T4_Y"]
        axes = ["x", "y", "x", "y"]
        for i, (name, axis) in enumerate(zip(names, axes)):
            new_layers.append(
                {
                    "name": name,
                    "z_cm": float(i * layer_gap),
                    "kind": "triangular_bars",
                    "axis": axis,
                    "count": int(max(count_or_grid, 3)),
                    "width_cm": float(width_cm),
                    "thickness_cm": float(max(width_cm * 0.5, 1.0)),
                    "length_cm": float(max(count_or_grid * pitch_cm * 1.4, 20.0)),
                    "pitch_cm": float(max(pitch_cm, 0.5)),
                    "alternating": True,
                    "sipm_ends": "both",
                }
            )
    elif kind == "tubes":
        names = ["C1_X", "C2_Y", "C3_X", "C4_Y"]
        axes = ["x", "y", "x", "y"]
        r_out = max(float(width_cm) * 0.5, 0.5)
        for i, (name, axis) in enumerate(zip(names, axes)):
            new_layers.append(
                {
                    "name": name,
                    "z_cm": float(i * layer_gap),
                    "kind": "tubes",
                    "axis": axis,
                    "count": int(count_or_grid),
                    "radius_cm": r_out,
                    "inner_radius_cm": 0.0,
                    "length_cm": float(max(count_or_grid * pitch_cm, 20.0)),
                    "pitch_cm": float(max(pitch_cm, 2.0 * r_out + 0.1)),
                    "sipm_ends": "both",
                }
            )
    elif kind == "pyramids":
        grid_n = int(np.clip(count_or_grid, 2, 6))
        for i in range(4):
            new_layers.append(
                {
                    "name": f"P{i + 1}",
                    "z_cm": float(i * layer_gap),
                    "kind": "pyramids",
                    "grid": [grid_n, grid_n],
                    "base_cm": float(width_cm),
                    "top_cm": float(width_cm) * 0.35,
                    "thickness_cm": 3.0,
                    "pitch_cm": [float(max(pitch_cm, width_cm)), float(max(pitch_cm, width_cm))],
                    "orientation": 1,
                    "sipm": "base",
                }
            )
    elif kind == "hexagons":
        grid_n = int(np.clip(count_or_grid, 2, 6))
        for i in range(4):
            new_layers.append(
                {
                    "name": f"H{i + 1}",
                    "z_cm": float(i * layer_gap),
                    "kind": "hexagons",
                    "grid": [grid_n, grid_n],
                    "radius_cm": max(float(width_cm) * 0.5, 1.0),
                    "thickness_cm": 1.5,
                    "gap_cm": max(float(pitch_cm - width_cm), 0.1),
                    "sipm": "face",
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


def _sync_sidebar_from_config(preset_key: str, cfg: dict[str, Any], include_preset: bool = True) -> None:
    """Sincroniza los valores de widgets de la barra lateral desde un preset o corrida histórica."""
    first = cfg["detector"]["layers"][0]
    kind = str(first.get("kind", "bars")).lower()
    if include_preset:
        st.session_state["sb_preset"] = preset_key
    st.session_state["sb_n_events"] = int(np.clip(cfg["run"].get("n_events", 400), 100, MAX_SIM_EVENTS))
    st.session_state["sb_layer_gap"] = float(np.clip(_default_layer_gap(cfg), 5.0, 40.0))
    loss = str(cfg.get("energy_loss", {}).get("model", "landau")).lower()
    st.session_state["sb_loss_model"] = loss if loss in ("landau", "gaussian", "constant") else "landau"
    st.session_state["sb_noise"] = bool(cfg.get("sipm", {}).get("noise_enabled", True))
    st.session_state["sb_env"] = bool(cfg.get("environmental_background", {}).get("enabled", False))
    st.session_state["sb_lead"] = bool(cfg.get("lead_shield", {}).get("enabled", False))
    st.session_state["sb_ml"] = bool(cfg.get("ml_filter", {}).get("enabled", False))
    st.session_state["sb_volcano"] = bool(cfg.get("volcano_mode", {}).get("enabled", False))
    st.session_state["sb_kind"] = kind if kind in SHAPE_LABELS else "bars"
    st.session_state["sb_material"] = str(cfg["detector"].get("material", "EJ200")).upper()
    st.session_state["sb_flux_guan"] = str(cfg.get("source", {}).get("flux_model", "cos_power")).lower() == "guan2015"
    st.session_state["sb_volc_3d"] = str(cfg.get("volcano_mode", {}).get("model_type", "scalar")).lower() != "scalar"
    raw_plates = cfg.get("lead_shield", {}).get("plates") or []
    st.session_state["sb_lead_n_plates"] = int(np.clip(len(raw_plates) if raw_plates else 1, 1, 5))
    plate_t = float(raw_plates[0].get("thickness_cm", 2.0)) if raw_plates else float(cfg.get("lead_shield", {}).get("thickness_cm", 2.0))
    if kind in ("bars", "triangular_bars"):
        st.session_state["sb_count"] = int(np.clip(first.get("count", 5), 3, 15))
        st.session_state["sb_width"] = float(first.get("width_cm", 5.0))
        st.session_state["sb_pitch"] = float(first.get("pitch_cm", 5.2))
    elif kind == "tubes":
        st.session_state["sb_count"] = int(np.clip(first.get("count", 5), 3, 12))
        st.session_state["sb_width"] = float(2.0 * float(first.get("radius_cm", 2.0)))
        st.session_state["sb_pitch"] = float(first.get("pitch_cm", 4.2))
    elif kind == "pyramids":
        st.session_state["sb_count"] = int(np.clip(first.get("grid", [3, 3])[0], 2, 6))
        st.session_state["sb_width"] = float(first.get("base_cm", 8.0))
        st.session_state["sb_pitch"] = float(first.get("pitch_cm", [8.5, 8.5])[0])
    elif kind == "hexagons":
        st.session_state["sb_count"] = int(np.clip(first.get("grid", [3, 3])[0], 2, 6))
        st.session_state["sb_width"] = float(2.0 * float(first.get("radius_cm", 3.5)))
        st.session_state["sb_pitch"] = float(2.0 * float(first.get("radius_cm", 3.5)) + float(first.get("gap_cm", 0.3)))
    else:
        st.session_state["sb_count"] = int(np.clip(first.get("grid", [3, 3])[0], 2, 6))
        st.session_state["sb_width"] = float(first.get("tile_size_cm", [10.0, 10.0])[0])
        st.session_state["sb_pitch"] = float(first.get("pitch_cm", [10.2, 10.2])[0])
    st.session_state["sb_cos_power"] = float(np.clip(cfg.get("source", {}).get("cos_power", 2.0), 0.0, 12.0))
    st.session_state["sb_altitude_m"] = float(np.clip(cfg.get("source", {}).get("altitude_m", 0.0), 0.0, 6000.0))
    st.session_state["sb_seed"] = int(cfg.get("run", {}).get("seed", 12345))
    st.session_state["sb_temp"] = float(np.clip(cfg.get("sipm", {}).get("temperature_c", 21.0), -20.0, 45.0))
    st.session_state["sb_thresh"] = float(np.clip(cfg.get("trigger", {}).get("threshold_pe", 10.0), 1.0, 100.0))
    st.session_state["sb_min_layers"] = int(np.clip(cfg.get("trigger", {}).get("min_layers", 3), 2, len(cfg["detector"]["layers"])))
    st.session_state["sb_window"] = float(np.clip(cfg.get("trigger", {}).get("window_ns", 20.0), 2.0, 100.0))
    st.session_state["sb_env_name"] = str(cfg.get("environmental_background", {}).get("environment", "laboratory")).lower()
    st.session_state["sb_lead_thick"] = float(np.clip(plate_t, 0.5, 10.0))
    st.session_state["sb_ml_thresh"] = float(np.clip(cfg.get("ml_filter", {}).get("threshold", 0.5), 0.1, 0.95))
    st.session_state["sb_volc_target"] = str(cfg.get("volcano_mode", {}).get("target", "cotopaxi")).lower()
    st.session_state["sb_tilt"] = float(np.clip(cfg.get("volcano_mode", {}).get("tilt_deg", 10.0), 0.0, 25.0))
    st.session_state["sb_rock"] = float(np.clip(cfg.get("volcano_mode", {}).get("rock_path_m", 800.0), 100.0, 4000.0))
    st.session_state["sb_tof"] = bool(cfg.get("volcano_mode", {}).get("tof_filter", True))
    st.session_state["sb_fast_ps"] = float(np.clip(cfg.get("volcano_mode", {}).get("fast_output_ps", 300.0), 100.0, 1000.0))
    det_pos = cfg.get("volcano_mode", {}).get("detector_position_m", [-2300.0, 0.0, 1050.0])
    st.session_state["sb_det_dist_m"] = float(np.clip(abs(float(det_pos[0])), 500.0, 6000.0))
    st.session_state["sb_det_y_m"] = float(np.clip(float(det_pos[1]), -2500.0, 2500.0))
    st.session_state["sb_det_z_m"] = float(np.clip(float(det_pos[2]), 0.0, 2000.0))
    st.session_state["active_preset_key"] = preset_key


def _record_run(result: dict[str, Any], preset_key: str, label: str, set_as_ref_if_first: bool = False) -> dict[str, Any]:
    """Agrega una corrida ejecutada al historial de la sesión actual."""
    history: list[dict[str, Any]] = st.session_state.setdefault("run_history", [])
    next_id = (max(h["run_id"] for h in history) + 1) if history else 1
    entry = {
        "run_id": next_id,
        "timestamp": dt.datetime.now().strftime("%H:%M:%S"),
        "preset_key": preset_key,
        "label": label,
        "config": copy.deepcopy(result["config"]),
        "summary": copy.deepcopy(result["summary"]),
        "result": result,
        "is_reference": False,
    }
    if set_as_ref_if_first and not history:
        entry["is_reference"] = True
        st.session_state["reference_run_id"] = next_id
    history.append(entry)
    ref_id = st.session_state.get("reference_run_id")
    while len(history) > MAX_RUN_HISTORY:
        evict_idx = next((i for i, h in enumerate(history[:-1]) if h["run_id"] != ref_id), 0)
        history.pop(evict_idx)
    st.session_state["last_result"] = result
    st.session_state["active_run_id"] = next_id
    st.session_state["highlighted_event_id"] = None
    st.session_state["single_event_id"] = None
    return entry


def _get_reference_entry() -> dict[str, Any] | None:
    ref_id = st.session_state.get("reference_run_id")
    if ref_id is None:
        return None
    for entry in st.session_state.get("run_history", []):
        if entry["run_id"] == ref_id:
            return entry
    return None


@st.cache_data(show_spinner=False, max_entries=8)
def _load_json_cached(path_str: str, mtime_ns: int) -> dict[str, Any]:
    _ = mtime_ns
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, max_entries=4)
def _run_cached_demo(cfg_json: str, n_events: int, seed: int) -> dict[str, Any]:
    cfg = json.loads(cfg_json)
    return _run_simulation_safe(cfg, n_events=int(n_events), seed=int(seed))


def _run_simulation_safe(cfg: dict[str, Any], n_events: int, seed: int) -> dict[str, Any]:
    run_cfg = copy.deepcopy(cfg)
    run_cfg["run"]["n_events"] = int(n_events)
    run_cfg["run"]["seed"] = int(seed)
    return simulate(run_cfg, n_events=int(n_events), seed=int(seed), show_progress=False)


def _init_session_state(presets: dict[str, dict[str, Any]]) -> None:
    if "app_mode" not in st.session_state:
        st.session_state["app_mode"] = MODE_LAB
    if "book_chapter" not in st.session_state:
        st.session_state["book_chapter"] = 0
    if "active_panel" not in st.session_state:
        st.session_state["active_panel"] = PANEL_CLEAN
    if "viewer_mode" not in st.session_state:
        st.session_state["viewer_mode"] = VIEW_MULTI
    pending = st.session_state.pop("_pending_sidebar_sync", None)
    if pending is not None:
        _sync_sidebar_from_config(pending["preset_key"], pending["config"], include_preset=True)
    if "sb_preset" not in st.session_state:
        _sync_sidebar_from_config("laboratorio", presets["laboratorio"]["config"])
    if "run_history" not in st.session_state:
        st.session_state["run_history"] = []
    if "last_result" not in st.session_state:
        with st.spinner("Preparando simulación inicial de demostración..."):
            demo_cfg_json = json.dumps(presets["laboratorio"]["config"], sort_keys=True)
            res = _run_cached_demo(demo_cfg_json, n_events=300, seed=12345)
        _record_run(res, "laboratorio", presets["laboratorio"]["label"], set_as_ref_if_first=True)


def _render_scintillator_chips(event_hits: list[Any]) -> None:
    scints = summarize_activated_scintillators(event_hits)
    if not scints:
        st.caption("Ningún centellador activado en este evento.")
        return
    chips_html = "".join(
        f"<span class='scint-chip'>{html.escape(str(s['layer']))} #{s['bar_index']} · {s['edep_mev']:.2f} MeV · {s['total_n_fired']} p.e.</span>"
        for s in scints
    )
    st.markdown(f"**Centelladores activados ({len(scints)}):**<br>{chips_html}", unsafe_allow_html=True)


def _render_event_card(ev: Any, ev_hits: list[Any], compact: bool = False) -> None:
    if ev.stopped_in_lead:
        badge = "<span class='event-badge-warn'>Frenado en plomo</span>"
    elif ev.absorbed_in_volcano:
        badge = "<span class='event-badge-warn'>Absorbido en volcán</span>"
    elif ev.triggered and ev.ml_passed:
        badge = "<span class='event-badge-ok'>Aceptado (Trigger + ML)</span>"
    elif ev.triggered and not ev.ml_passed:
        badge = "<span class='event-badge-no'>Rechazado por ML (activó trigger)</span>"
    elif ev.n_hits > 0 and not ev.ml_passed:
        badge = "<span class='event-badge-no'>Rechazado por ML (señal parcial)</span>"
    else:
        badge = "<span class='event-badge-warn'>Sin trigger</span>"

    st.markdown(f"#### Muón #{ev.event_id}  {badge}", unsafe_allow_html=True)
    if compact:
        st.markdown(
            f"- **Energía:** `{ev.energy_gev:.2f} GeV` · **θ:** `{ev.theta_deg:.1f}°`\n"
            f"- **Depósito:** `{ev.total_edep_mev:.2f} MeV` · **Señal:** `{ev.total_n_fired:,} p.e.`\n"
            f"- **P(muón ML):** `{ev.ml_muon_prob:.2f}` · **ToF:** `{ev.tof_direction}`"
        )
    else:
        theta_reco = f"{ev.theta_reco_deg:.2f}°" if np.isfinite(ev.theta_reco_deg) else "n/a"
        ang_err = f"{ev.angular_error_deg:.2f}°" if np.isfinite(ev.angular_error_deg) else "n/a"
        st.markdown(
            f"- **Energía del muón:** `{ev.energy_gev:.2f} GeV`\n"
            f"- **Ángulo real (θ, φ):** `{ev.theta_deg:.2f}°`, `{ev.phi_deg:.1f}°`\n"
            f"- **Ángulo reconstruido:** `{theta_reco}`\n"
            f"- **Error angular 3D (Δψ):** `{ang_err}`\n"
            f"- **Energía depositada:** `{ev.total_edep_mev:.2f} MeV`\n"
            f"- **Señal SiPM total:** `{ev.total_n_fired:,} p.e.`\n"
            f"- **Probabilidad ML:** `{ev.ml_muon_prob:.2f}` (`{'Aceptado' if ev.ml_passed else 'Rechazado'}`)\n"
            f"- **Dirección ToF:** `{ev.tof_direction}`\n"
            f"- **Detenido en Pb / volcán:** `{'Sí' if ev.stopped_in_lead else 'No'}` / `{'Sí' if ev.absorbed_in_volcano else 'No'}`"
        )
    _render_scintillator_chips(ev_hits)
    if not compact:
        scints = summarize_activated_scintillators(ev_hits)
        if scints:
            with st.expander(f"Ver tabla detallada ({len(scints)} barras/tiles)", expanded=False):
                df_s = pd.DataFrame(
                    [
                        {
                            "Capa": s["layer"],
                            "Elem": s["bar_index"],
                            "MeV": round(s["edep_mev"], 2),
                            "p.e. total": s["total_n_fired"],
                            "DCR": s["n_dark"],
                            "t min [ns]": round(s["min_time_ns"], 2),
                        }
                        for s in scints
                    ]
                )
                st.dataframe(df_s, hide_index=True, width="stretch")


# =====================================================================
# MODO LIBRO (GUIADO)
# =====================================================================
def _render_book_mode(presets: dict[str, dict[str, Any]]) -> None:
    chapter_titles = [
        "1. ¿Qué es un muón y cómo ve dentro de un volcán?",
        "2. El telescopio de centelladores y SiPMs",
        "3. Lanza tu primera simulación",
        "4. Limpiando el ruido (plomo, frío, ToF e IA)",
        "5. Expedición al Cotopaxi y paso al Laboratorio",
    ]
    ch = int(np.clip(st.session_state.get("book_chapter", 0), 0, len(chapter_titles) - 1))

    st.progress((ch + 1) / len(chapter_titles), text=f"Capítulo {ch + 1} de {len(chapter_titles)}")

    nav_top1, nav_top2, nav_top3 = st.columns([1, 2.5, 1])
    if nav_top1.button("← Anterior", disabled=(ch == 0), key="book_prev_top", width="stretch"):
        st.session_state["book_chapter"] = ch - 1
        st.rerun()
    picked = nav_top2.selectbox(
        "Ir a capítulo",
        options=list(range(len(chapter_titles))),
        index=ch,
        format_func=lambda i: chapter_titles[i],
        label_visibility="collapsed",
    )
    if picked != ch:
        st.session_state["book_chapter"] = int(picked)
        st.rerun()
    if nav_top3.button("Siguiente →", disabled=(ch == len(chapter_titles) - 1), key="book_next_top", width="stretch"):
        st.session_state["book_chapter"] = ch + 1
        st.rerun()

    st.markdown(f"## {chapter_titles[ch]}")

    if ch == 0:
        st.markdown(
            "<div class='book-card'>"
            "Imagina una <b>radiografía médica</b>, pero del tamaño de una montaña. En lugar de rayos X artificiales, "
            "usamos <b>muones cósmicos</b>: partículas naturales e inofensivas que llueven constantemente desde la atmósfera.<br><br>"
            "Los muones atraviesan fácilmente el aire o el magma caliente (menos denso), pero la roca sólida los frena. "
            "Mientras más kilómetros de roca tenga que cruzar un muón, mayor energía necesita para sobrevivir."
            "</div>",
            unsafe_allow_html=True,
        )
        rock_m = st.slider("Prueba cambiar el espesor de roca del volcán [m]", 100, 3000, 800, 100)
        op = calculate_rock_opacity(float(rock_m), density_g_cm3=2.65)
        c1, c2, c3 = st.columns(3)
        c1.metric("Opacidad", f"{op.opacity_mwe:,.0f} m.w.e.", help="Metros de agua equivalente.")
        c2.metric("Energía mínima requerida", f"{op.min_energy_gev:,.0f} GeV" if np.isfinite(op.min_energy_gev) else "∞")
        c3.metric("Fracción que sobrevive", f"{op.transmitted_fraction * 100:.4f}%")
        st.plotly_chart(make_tilt_opacity_figure("cotopaxi", 2.65, 10.0), width="stretch")

    elif ch == 1:
        st.markdown(
            "<div class='book-card'>"
            "Nuestro detector tiene <b>4 capas apiladas</b> de plástico especial (EJ-200) dispuestas en cruz: "
            "<b>X1 – Y1 – X2 – Y2</b>. Cuando un muón atraviesa una barra, el plástico produce un destello azul "
            "que captan los sensores de silicio (<b>SiPM</b>) en los extremos.<br><br>"
            "Separar más las capas funciona exactamente igual que el <b>zoom de una cámara</b>: "
            "juntas captan muchos muones (gran angular), separadas ven con mucho más detalle (teleobjetivo)."
            "</div>",
            unsafe_allow_html=True,
        )
        gap_demo = st.slider("Mueve la separación entre capas [cm] y observa el telescopio 3D", 5.0, 30.0, 12.0, 1.0)
        demo_cfg = copy.deepcopy(presets["laboratorio"]["config"])
        _apply_geometry_to_config(demo_cfg, "bars", gap_demo, 5, 5.0, 5.2, "EJ200")
        demo_boxes = build_detector(demo_cfg)
        st.plotly_chart(make_detector_3d_figure(demo_boxes, demo_cfg), width="stretch")

    elif ch == 2:
        st.markdown(
            "<div class='book-card'>"
            "En una simulación <b>Monte Carlo</b> lanzamos cientos de «muones virtuales» desde el cielo "
            "siguiendo probabilidades físicas reales. Así podemos probar el diseño antes de soldar un solo cable.<br><br>"
            "Pulsa el botón de abajo para lanzar <b>300 muones</b> y ver cuáles atraviesan el telescopio."
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button("Simular 300 muones de demostración", type="primary"):
            with st.spinner("Lanzando 300 muones cósmicos virtuales..."):
                demo_res = _run_simulation_safe(presets["laboratorio"]["config"], n_events=300, seed=2026)
            st.session_state["book_demo_result"] = demo_res

        demo_res = st.session_state.get("book_demo_result") or st.session_state.get("last_result")
        s = demo_res["summary"]
        k1, k2, k3 = st.columns(3)
        k1.metric("Muones que cruzaron las 4 capas", s["n_cross_all_layers"])
        k2.metric("Eventos que activaron trigger", s["n_triggered"])
        k3.metric("Energía media depositada", f"{(s.get('mean_total_edep_mev') or 0):.2f} MeV")
        fig = make_multi_track_3d_figure(demo_res["boxes"], demo_res["config"], demo_res["events"], demo_res["hits"], max_tracks=30)
        st.plotly_chart(fig, width="stretch")
        st.caption("Pasa el mouse sobre cualquier línea para ver qué barras de plástico encendió ese muón.")

    elif ch == 3:
        st.markdown(
            "<div class='book-card'>"
            "En un volcán real no solo llegan muones limpios. También hay <b>calor</b> (ruido térmico DCR del SiPM), "
            "<b>rayos gamma naturales</b> de la roca y muones que entran por la espalda. Para limpiarlos usamos 4 escudos:<br>"
            "• <b>Frío natural:</b> en el Cotopaxi a -5 °C el ruido del SiPM baja ~83% frente al laboratorio.<br>"
            "• <b>Placa de plomo (2 cm):</b> frena gammas suaves sin detener muones rápidos.<br>"
            "• <b>Tiempo de Vuelo (ToF):</b> mide qué capa se encendió primero (~2 ns de diferencia).<br>"
            "• <b>Red neuronal (ML):</b> analiza alineación, capas y energía para descartar coincidencias falsas."
            "</div>",
            unsafe_allow_html=True,
        )
        demo_res = st.session_state.get("last_result")
        good = filter_events_by_category(demo_res["events"], "aceptados_ml")
        bad = filter_events_by_category(demo_res["events"], "rechazados_ml")
        choice = st.radio("Compara dos ejemplos reales de la simulación:", ["Muón limpio aceptado", "Evento rechazado por ML"], horizontal=True)
        chosen_list = good if choice == "Muón limpio aceptado" else bad
        if chosen_list:
            ev = chosen_list[0]
            ev_hits = [h for h in demo_res["hits"] if int(h.event_id) == int(ev.event_id)]
            col_l, col_r = st.columns([2, 1])
            with col_l:
                st.plotly_chart(make_detector_3d_figure(demo_res["boxes"], demo_res["config"], ev, ev_hits), width="stretch")
            with col_r:
                _render_event_card(ev, ev_hits, compact=False)
        else:
            st.info("No hay ejemplos de esa categoría en la última corrida. Ejecuta una en Laboratorio con ML y radiación ambiental activos.")

    else:
        st.markdown(
            "<div class='book-card'>"
            "Si miramos la base plana del Cotopaxi (2.5 km de roca) casi ningún muón logra pasar. "
            "Pero al ubicarnos en una ladera con <b>inclinación de +10°</b>, el camino se reduce a ~800 m "
            "y el flujo útil se multiplica por más de <b>100×</b>.<br><br>"
            "Ajusta cuántos paneles de 1×1 m² y cuántos meses mediríamos para ver qué tan precisa sería la imagen:"
            "</div>",
            unsafe_allow_html=True,
        )
        ec1, ec2 = st.columns(2)
        n_pan = ec1.selectbox("Paneles modulares (1×1 m²)", [1, 2, 4], index=0, key="book_panels")
        n_mon = ec2.slider("Meses de campaña", 1, 24, 6, key="book_months")
        est = ModularExposureEstimator(panel_area_m2=1.0, n_panels=n_pan).estimate_counts(800.0, n_mon * 30.4375, density_g_cm3=2.65)
        m1, m2 = st.columns(2)
        m1.metric("Muones útiles estimados", f"{est['expected_muon_counts']:,.0f}")
        m2.metric("Precisión en densidad", f"±{est['density_precision_pct']:.2f}%")
        st.plotly_chart(make_exposure_figure(800.0, 2.65, 0.15, n_pan, float(n_mon)), width="stretch")
        if st.button("Abrir el Modo Laboratorio (Libre)", type="primary"):
            st.session_state["app_mode"] = MODE_LAB
            st.rerun()

    st.divider()
    nav_b1, _, nav_b3 = st.columns([1, 2.5, 1])
    if nav_b1.button("← Anterior", disabled=(ch == 0), key="book_prev_bot", width="stretch"):
        st.session_state["book_chapter"] = ch - 1
        st.rerun()
    if nav_b3.button("Siguiente →", disabled=(ch == len(chapter_titles) - 1), key="book_next_bot", width="stretch"):
        st.session_state["book_chapter"] = ch + 1
        st.rerun()


# =====================================================================
# BARRA LATERAL MINIMALISTA (MODO LABORATORIO)
# =====================================================================
def _build_lab_sidebar(presets: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], int, int, str, bool]:
    st.sidebar.header("Configuración")

    preset_keys = list(presets.keys())
    prev_preset = st.session_state.get("active_preset_key", "laboratorio")
    preset_key = st.sidebar.selectbox(
        "Escenario rápido",
        options=preset_keys,
        key="sb_preset",
        format_func=lambda k: presets[k]["label"],
    )
    if preset_key != prev_preset:
        _sync_sidebar_from_config(preset_key, presets[preset_key]["config"], include_preset=False)
        st.rerun()

    st.sidebar.caption(presets[preset_key]["description"])
    run_clicked = st.sidebar.button("Ejecutar simulación", type="primary", width="stretch")

    # Solo 3 controles esenciales visibles
    n_events = int(st.sidebar.slider("Muones a simular", 100, MAX_SIM_EVENTS, step=100, key="sb_n_events"))
    layer_gap = float(
        st.sidebar.slider(
            "Separación entre capas [cm]",
            5.0,
            40.0,
            step=1.0,
            key="sb_layer_gap",
            help="Como el zoom de una cámara: más separación = mayor precisión angular.",
        )
    )
    loss_model = st.sidebar.selectbox(
        "Pérdida de energía (dE/dx)",
        options=["landau", "gaussian", "constant"],
        key="sb_loss_model",
        format_func=lambda m: {"landau": "Landau (realista)", "gaussian": "Gaussiano", "constant": "Constante"}[m],
    )
    altitude_m = float(
        st.sidebar.slider(
            "Altitud de la estación [m s.n.m.]",
            0.0,
            6000.0,
            step=50.0,
            key="sb_altitude_m",
            help="0 m = nivel del mar · 2 850 m = Quito · 4 500 m = ladera Cotopaxi.",
        )
    )
    st.sidebar.caption(
        f"Atmósfera: **{altitude_overburden_g_cm2(altitude_m):.0f} g/cm²** · "
        f"Flujo μ (3 GeV): **×{altitude_muon_flux_factor(altitude_m, 3.0):.2f}** · "
        f"Fondo EM suave: **×{altitude_em_background_factor(altitude_m):.2f}**"
    )

    cfg = copy.deepcopy(presets[preset_key]["config"])
    cfg.setdefault("energy_loss", {})["model"] = loss_model
    cfg.setdefault("source", {})["altitude_m"] = altitude_m

    # Expander 1: Filtros (cerrado por defecto)
    with st.sidebar.expander("Filtros (SiPM, ambiente, plomo, ML, volcán)", expanded=False):
        cfg.setdefault("sipm", {})["noise_enabled"] = st.toggle("Ruido SiPM real", key="sb_noise")
        cfg.setdefault("environmental_background", {})["enabled"] = st.toggle("Radiación ambiental", key="sb_env")
        cfg.setdefault("lead_shield", {})["enabled"] = st.toggle("Placa de plomo", key="sb_lead")
        cfg.setdefault("ml_filter", {})["enabled"] = st.toggle("Filtro Deep Learning (ML)", key="sb_ml")
        cfg.setdefault("volcano_mode", {})["enabled"] = st.toggle("Modo Volcán (roca + ToF)", key="sb_volcano")

        env_names = list(ENVIRONMENTS.keys())
        cfg["environmental_background"]["environment"] = st.selectbox(
            "Entorno / roca", options=env_names, key="sb_env_name", format_func=lambda k: ENVIRONMENTS[k].name
        )
        lead_n_plates = int(st.slider("Placas de plomo (Pb)", 1, 5, key="sb_lead_n_plates"))
        lead_thick = float(st.slider("Grosor por placa [cm]", 0.5, 10.0, step=0.5, key="sb_lead_thick"))
        cfg["lead_shield"]["thickness_cm"] = lead_thick
        cfg["ml_filter"]["threshold"] = float(st.slider("Umbral ML", 0.1, 0.95, step=0.05, key="sb_ml_thresh"))
        if str(cfg["source"]["kind"]).lower() == "cosmic":
            use_guan = st.toggle("Flujo continuo Guan-2015 (E–θ)", key="sb_flux_guan")
            cfg["source"]["flux_model"] = "guan2015" if use_guan else "cos_power"
        if cfg["volcano_mode"]["enabled"]:
            use_v3d = st.toggle("Volcán 3D heterogéneo (ray-tracing)", key="sb_volc_3d")
            cfg["volcano_mode"]["model_type"] = "parametric_3d" if use_v3d else "scalar"
            cfg["volcano_mode"]["target"] = st.selectbox("Volcán objetivo", ["cotopaxi", "antisana"], key="sb_volc_target", format_func=str.title)
            cfg["volcano_mode"]["tilt_deg"] = float(st.slider("Inclinación [°]", 0.0, 25.0, step=1.0, key="sb_tilt"))
            if use_v3d:
                det_dist_m = float(st.slider("Distancia horizontal al eje [m]", 500.0, 6000.0, step=100.0, key="sb_det_dist_m"))
                det_y_m = float(st.slider("Desplazamiento lateral Y [m]", -2500.0, 2500.0, step=100.0, key="sb_det_y_m"))
                det_z_m = float(st.slider("Altitud relativa sobre base Z [m]", 0.0, 2000.0, step=50.0, key="sb_det_z_m"))
                cfg["volcano_mode"]["detector_position_m"] = [-det_dist_m, det_y_m, det_z_m]
            if cfg["source"].get("flux_model") == "guan2015":
                z_center = 90.0 - float(cfg["volcano_mode"]["tilt_deg"])
                z_min = float(np.clip(z_center - 14.0, 1.0, 85.0))
                z_max = float(np.clip(z_center + 14.0, z_min + 2.0, 89.5))
                cfg["source"]["zenith_min_deg"] = z_min
                cfg["source"]["zenith_max_deg"] = z_max
            cfg["volcano_mode"]["rock_path_m"] = float(st.slider("Espesor roca [m]", 100.0, 4000.0, step=50.0, key="sb_rock"))
            cfg["volcano_mode"]["tof_filter"] = st.toggle("Filtro ToF", key="sb_tof")
            cfg["volcano_mode"]["fast_output_ps"] = float(st.slider("Fast Output [ps]", 100.0, 1000.0, step=50.0, key="sb_fast_ps"))

    # Expander 2: Geometría (6 formas) y avanzados
    with st.sidebar.expander("Geometría (6 formas) y ajustes avanzados", expanded=False):
        geom_kind = st.selectbox(
            "Forma del centellador",
            options=list(SHAPE_LABELS.keys()),
            key="sb_kind",
            format_func=lambda k: SHAPE_LABELS[k],
        )
        material = st.selectbox("Material centellador", ["EJ200", "BC408"], key="sb_material")
        max_c = 15 if geom_kind in ("bars", "triangular_bars") else (12 if geom_kind == "tubes" else 6)
        min_c = 3 if geom_kind in ("bars", "triangular_bars", "tubes") else 2
        st.session_state["sb_count"] = int(np.clip(st.session_state.get("sb_count", 5), min_c, max_c))
        count_val = int(st.slider("Elementos / lado N×N", min_c, max_c, key="sb_count"))
        width_val = float(st.number_input("Ancho / base / diámetro [cm]", 1.0, 25.0, step=0.5, key="sb_width"))
        pitch_val = float(st.number_input("Pitch [cm]", 1.0, 30.0, step=0.2, key="sb_pitch"))
        if geom_kind != "triangular_bars" and pitch_val < width_val:
            pitch_val = width_val
        _apply_geometry_to_config(cfg, geom_kind, layer_gap, count_val, width_val, pitch_val, material)

        # Distribuir placas de plomo entre las capas del detector
        z_layers = [float(l["z_cm"]) for l in cfg["detector"]["layers"]]
        if len(z_layers) >= 2 and cfg["lead_shield"]["enabled"]:
            z_lo, z_hi = min(z_layers), max(z_layers)
            if lead_n_plates == 1:
                cfg["lead_shield"]["plates"] = [{"z_cm": float(0.5 * (z_lo + z_hi)), "thickness_cm": lead_thick}]
            else:
                z_pts = np.linspace(z_hi - 0.17 * (z_hi - z_lo), z_lo + 0.17 * (z_hi - z_lo), lead_n_plates)
                cfg["lead_shield"]["plates"] = [{"z_cm": float(zv), "thickness_cm": lead_thick} for zv in z_pts]
        else:
            cfg["lead_shield"]["plates"] = []

        if str(cfg["source"]["kind"]).lower() == "cosmic":
            cfg["source"]["cos_power"] = float(st.slider("Exponente cosⁿθ", 0.0, 12.0, step=0.5, key="sb_cos_power"))
        seed = int(st.number_input("Semilla aleatoria", step=1, key="sb_seed"))
        temp_c = float(st.slider("Temperatura [°C]", -20.0, 45.0, step=1.0, key="sb_temp"))
        cfg["sipm"]["temperature_c"] = temp_c
        st.caption(f"DCR efectivo: **{effective_dcr_hz(cfg['sipm']) / 1000:.0f} kHz**")
        cfg["trigger"]["threshold_pe"] = float(st.slider("Umbral trigger [p.e.]", 1.0, 100.0, step=1.0, key="sb_thresh"))
        cfg["trigger"]["min_layers"] = int(st.slider("Capas mínimas", 2, len(cfg["detector"]["layers"]), key="sb_min_layers"))
        cfg["trigger"]["window_ns"] = float(st.slider("Ventana [ns]", 2.0, 100.0, step=1.0, key="sb_window"))

    seed = int(st.session_state.get("sb_seed", 12345))

    # Mini resumen del historial de sesión al pie de la barra lateral
    st.sidebar.divider()
    n_hist = len(st.session_state.get("run_history", []))
    ref_entry = _get_reference_entry()
    ref_txt = f"Ref: **#{ref_entry['run_id']}**" if ref_entry else "Sin referencia fijada"
    st.sidebar.caption(f"Historial de sesión: **{n_hist}** corrida(s) · {ref_txt}")

    return cfg, n_events, seed, preset_key, run_clicked


# =====================================================================
# SECCIONES DEL MODO LABORATORIO
# =====================================================================
def _render_kpis(summary: dict[str, Any]) -> None:
    ref = _get_reference_entry()
    active_id = st.session_state.get("active_run_id")
    use_ref = ref is not None and ref["run_id"] != active_id
    rs = ref["summary"] if use_ref else None

    k1, k2, k3 = st.columns(3)

    n_trig = int(summary.get("n_triggered", 0))
    n_ev = max(int(summary.get("n_events", 1)), 1)
    n_rej_ml = int(summary.get("n_rejected_by_ml", 0))
    if use_ref and rs is not None:
        d_eff = 100.0 * ((n_trig / n_ev) - (rs.get("n_triggered", 0) / max(rs.get("n_events", 1), 1)))
        trig_delta = f"{d_eff:+.1f} pp vs #{ref['run_id']}"
    else:
        trig_delta = f"{100.0 * n_trig / n_ev:.1f}% del total · {n_rej_ml} rech. ML"
    k1.metric("Eventos con trigger", f"{n_trig} / {n_ev}", trig_delta)

    rate = summary.get("weighted_rate_hz")
    if rate is None:
        k2.metric("Tasa estimada", "Modo haz", "Sin tasa cósmica")
    else:
        r_ref = rs.get("weighted_rate_hz") if (use_ref and rs is not None) else None
        r_delta = f"{rate - r_ref:+.3f} Hz vs #{ref['run_id']}" if r_ref is not None else f"~{rate * 60:.0f} muones/min"
        k2.metric("Tasa estimada", f"{rate:.3f} Hz", r_delta)

    ang = summary.get("mean_angular_resolution_deg")
    if ang is None:
        k3.metric("Resolución angular", "n/a", f"{summary.get('n_tracks_reconstructed', 0)} trazas")
    else:
        a_ref = rs.get("mean_angular_resolution_deg") if (use_ref and rs is not None) else None
        if a_ref is not None:
            k3.metric("Resolución angular", f"{ang:.2f}°", f"{ang - a_ref:+.2f}° vs #{ref['run_id']}", delta_color="inverse")
        else:
            k3.metric("Resolución angular", f"{ang:.2f}°", f"{summary.get('n_tracks_reconstructed', 0)} trazas (menor = mejor)")


def _render_3d_section(result: dict[str, Any]) -> None:
    events = result["events"]
    hits = result["hits"]
    boxes = result["boxes"]
    cfg = result["config"]

    counts = event_category_counts(events)
    cat_keys = [k for k, _ in CATEGORY_OPTIONS]
    cat_labels = {k: f"{lbl} ({counts[k]})" for k, lbl in CATEGORY_OPTIONS}

    c_mode, c_cat, c_extra = st.columns([1.6, 1.8, 1.2])
    with c_mode:
        vm = st.segmented_control(
            "Modo de visor",
            options=[VIEW_MULTI, VIEW_SINGLE],
            default=st.session_state.get("viewer_mode", VIEW_MULTI),
            selection_mode="single",
            label_visibility="collapsed",
        )
        if vm is not None:
            st.session_state["viewer_mode"] = vm
        viewer_mode = st.session_state["viewer_mode"]

    with c_cat:
        category = st.selectbox(
            "Filtrar eventos",
            options=cat_keys,
            format_func=lambda k: cat_labels[k],
            label_visibility="collapsed",
            key="viewer_category",
        )

    filtered = filter_events_by_category(events, category)
    if category == "rechazados_ml" and not cfg.get("ml_filter", {}).get("enabled", False):
        st.warning("El **Filtro Deep Learning (ML)** está desactivado en la barra lateral (expander *Filtros*). Actívalo y ejecuta para ver eventos rechazados.")

    if not filtered:
        st.info("No hay eventos en esta categoría para la corrida actual. Prueba otra categoría o ajusta los filtros.")
        st.plotly_chart(make_detector_3d_figure(boxes, cfg), width="stretch")
        return

    ids = [int(e.event_id) for e in filtered]
    hits_by_event: dict[int, list[Any]] = {}
    for h in hits:
        hits_by_event.setdefault(int(h.event_id), []).append(h)

    if viewer_mode == VIEW_MULTI:
        with c_extra:
            max_tracks = int(st.slider("Máx. trazas 3D", 10, 100, 40, 5, label_visibility="collapsed"))

        hl_id = st.session_state.get("highlighted_event_id")
        if hl_id is not None and hl_id not in ids:
            hl_id = None
            st.session_state["highlighted_event_id"] = None

        col_3d, col_side = st.columns([2.35, 1.0])
        with col_3d:
            fig_multi = make_multi_track_3d_figure(
                boxes,
                cfg,
                filtered,
                hits,
                max_tracks=max_tracks,
                highlighted_event_id=hl_id,
            )
            sel = st.plotly_chart(
                fig_multi,
                width="stretch",
                on_select="rerun",
                selection_mode="points",
                key="visor_3d_multi",
            )
            # Detectar clic en una traza para fijarla y resaltar todos sus centelladores
            pts = getattr(getattr(sel, "selection", None), "points", None) or []
            if pts:
                cd = pts[0].get("customdata")
                if isinstance(cd, (list, tuple)) and cd:
                    cd = cd[0]
                if cd is not None:
                    clicked_id = int(cd)
                    if clicked_id in ids and clicked_id != st.session_state.get("last_clicked_track_id"):
                        st.session_state["last_clicked_track_id"] = clicked_id
                        st.session_state["highlighted_event_id"] = clicked_id
                        st.rerun()
            st.caption("Pasa el mouse sobre cualquier traza para ver sus centelladores activados, o haz clic para resaltarla en 3D.")

        with col_side:
            pick_opts: list[int | None] = [None] + ids[:200]
            cur_hl = st.session_state.get("highlighted_event_id")
            if cur_hl not in pick_opts:
                cur_hl = None
            picked_hl = st.selectbox(
                "Resaltar traza",
                options=pick_opts,
                index=pick_opts.index(cur_hl),
                format_func=lambda v: "Ninguna (ver todas)" if v is None else f"Muón #{v}",
            )
            if picked_hl != cur_hl:
                st.session_state["highlighted_event_id"] = picked_hl
                st.rerun()

            if picked_hl is not None:
                ev = next(e for e in filtered if int(e.event_id) == int(picked_hl))
                ev_hits = hits_by_event.get(int(picked_hl), [])
                _render_event_card(ev, ev_hits, compact=True)
                if st.button("Aislar esta traza", width="stretch"):
                    st.session_state["viewer_mode"] = VIEW_SINGLE
                    st.session_state["single_event_id"] = int(picked_hl)
                    st.rerun()
            else:
                st.markdown(
                    "<div class='plain-box'><b>Leyenda rápida</b><br>"
                    "<span style='color:#15803D;font-weight:700;'>[Verde]</span> Aceptada (Trigger + ML)<br>"
                    "<span style='color:#DC2626;font-weight:700;'>[Rojo]</span> Rechazada por ML<br>"
                    "<span style='color:#7C3AED;font-weight:700;'>[Morado]</span> Absorbida (Pb / Volcán)<br>"
                    "<span style='color:#64748B;font-weight:700;'>[Gris]</span> Sin trigger<br><br>"
                    "Selecciona o haz clic en una traza para iluminar <b>todos los centelladores</b> que activó.</div>",
                    unsafe_allow_html=True,
                )
    else:
        cur_id = st.session_state.get("single_event_id")
        if cur_id not in ids:
            cur_id = ids[0]
            st.session_state["single_event_id"] = cur_id
        idx = ids.index(cur_id)

        with c_extra:
            b1, b2, b3 = st.columns(3)
            if b1.button("←", help="Evento anterior", width="stretch"):
                st.session_state["single_event_id"] = ids[(idx - 1) % len(ids)]
                st.rerun()
            if b2.button("Aleatorio", help="Evento aleatorio", width="stretch"):
                st.session_state["single_event_id"] = random.choice(ids)
                st.rerun()
            if b3.button("→", help="Evento siguiente", width="stretch"):
                st.session_state["single_event_id"] = ids[(idx + 1) % len(ids)]
                st.rerun()

        col_3d, col_info = st.columns([2.25, 1.05])
        ev = next(e for e in filtered if int(e.event_id) == int(cur_id))
        ev_hits = hits_by_event.get(int(cur_id), [])
        with col_3d:
            st.plotly_chart(make_detector_3d_figure(boxes, cfg, event=ev, event_hits=ev_hits), width="stretch")
        with col_info:
            picked_single = st.selectbox("Elegir evento", options=ids[:300], index=ids[:300].index(cur_id) if cur_id in ids[:300] else 0, format_func=lambda v: f"Muón #{v}")
            if int(picked_single) != int(cur_id):
                st.session_state["single_event_id"] = int(picked_single)
                st.rerun()
            _render_event_card(ev, ev_hits, compact=False)


def _render_explain_panel(result: dict[str, Any]) -> None:
    lines_html = []
    for line in explain_summary_plain_language(result["summary"], result["config"]):
        safe_line = html.escape(line)
        formatted = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe_line)
        formatted = re.sub(r"`(.+?)`", r"<code>\1</code>", formatted)
        lines_html.append(f"<li>{formatted}</li>")
    st.markdown(
        f"<div class='plain-box'><b>Resumen en lenguaje sencillo</b><ul style='margin:0.35rem 0 0 1.2rem;'>{''.join(lines_html)}</ul></div>",
        unsafe_allow_html=True,
    )


def _render_plots_panel(result: dict[str, Any]) -> None:
    events, hits, boxes, cfg = result["events"], result["hits"], result["boxes"], result["config"]
    pair = st.radio(
        "Elige qué par de gráficas ver:",
        ["Energía y luz SiPM", "Ángulo y mapa de barras", "Linealidad y resolución", "Ver todas (6)"],
        horizontal=True,
    )
    if pair in ("Energía y luz SiPM", "Ver todas (6)"):
        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(make_edep_figure(events), width="stretch")
            st.markdown("<p class='small-caption'>Pérdida típica de ~2 MeV/cm en plástico (pico ~8 MeV en 4 capas).</p>", unsafe_allow_html=True)
        with g2:
            st.plotly_chart(make_pe_figure(events), width="stretch")
            st.markdown("<p class='small-caption'>Microceldas disparadas (p.e.) por cada evento con señal.</p>", unsafe_allow_html=True)
    if pair in ("Linealidad y resolución", "Ver todas (6)"):
        g3, g4 = st.columns(2)
        with g3:
            st.plotly_chart(make_energy_vs_pe_figure(events), width="stretch")
            st.markdown("<p class='small-caption'>Relación lineal = el SiPM mide sin saturarse.</p>", unsafe_allow_html=True)
        with g4:
            st.plotly_chart(make_angular_res_figure(events), width="stretch")
            st.markdown("<p class='small-caption'>Error angular 3D Δψ (más cerca de 0° = mayor nitidez).</p>", unsafe_allow_html=True)
    if pair in ("Ángulo y mapa de barras", "Ver todas (6)"):
        g5, g6 = st.columns(2)
        with g5:
            st.plotly_chart(make_theta_figure(events, cfg), width="stretch")
            st.markdown("<p class='small-caption'>Ángulo real de llegada vs. curva teórica cósmica.</p>", unsafe_allow_html=True)
        with g6:
            st.plotly_chart(make_hit_map_figure(hits, boxes), width="stretch")
            st.markdown("<p class='small-caption'>Impactos registrados por cada barra o baldosa.</p>", unsafe_allow_html=True)


def _render_history_panel() -> None:
    history: list[dict[str, Any]] = st.session_state.get("run_history", [])
    if not history:
        st.info("Todavía no hay corridas en el historial de esta sesión.")
        return

    rows = [build_history_row(e) for e in reversed(history)]
    hist_df = pd.DataFrame(rows)
    st.dataframe(hist_df, hide_index=True, width="stretch")

    ids = [e["run_id"] for e in reversed(history)]
    label_map = {e["run_id"]: f"#{e['run_id']} — {e['label']} ({e['timestamp']})" for e in history}
    c_sel, c_restore, c_ref = st.columns([2.2, 1.4, 1.4])
    chosen_id = c_sel.selectbox("Seleccionar corrida", options=ids, format_func=lambda i: label_map[i], label_visibility="collapsed")
    chosen = next(e for e in history if e["run_id"] == chosen_id)

    if c_restore.button("Restaurar configuración", width="stretch"):
        st.session_state["last_result"] = chosen["result"]
        st.session_state["active_run_id"] = chosen["run_id"]
        st.session_state["highlighted_event_id"] = None
        st.session_state["_pending_sidebar_sync"] = {
            "preset_key": chosen["preset_key"],
            "config": copy.deepcopy(chosen["config"]),
        }
        st.rerun()

    is_ref = bool(chosen.get("is_reference"))
    btn_lbl = "Quitar Referencia" if is_ref else "Marcar como Referencia"
    if c_ref.button(btn_lbl, width="stretch"):
        for e in history:
            e["is_reference"] = False
        if is_ref:
            st.session_state["reference_run_id"] = None
        else:
            chosen["is_reference"] = True
            st.session_state["reference_run_id"] = chosen["run_id"]
        st.rerun()

    if len(history) >= 2:
        labels = [f"#{e['run_id']}" for e in history]
        rates = [e["summary"].get("weighted_rate_hz") for e in history]
        angs = [e["summary"].get("mean_angular_resolution_deg") for e in history]
        p1, p2 = st.columns(2)
        with p1:
            fig_r = go.Figure(go.Bar(x=labels, y=[r if r is not None else 0 for r in rates], marker_color=ACCENT_BLUE))
            fig_r.update_layout(title="Tasa [Hz] en la sesión", template="plotly_white", height=280, margin=dict(t=42, b=36))
            st.plotly_chart(fig_r, width="stretch")
        with p2:
            fig_a = go.Figure(go.Bar(x=labels, y=[a if a is not None else 0 for a in angs], marker_color=ACCENT_AMBER))
            fig_a.update_layout(title="Resolución angular [°] (menor = mejor)", template="plotly_white", height=280, margin=dict(t=42, b=36))
            st.plotly_chart(fig_a, width="stretch")


def _render_volcano_planner() -> None:
    st.subheader("Planificador de Muografía Volcánica")
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        volcano = st.selectbox("Volcán", ["cotopaxi", "antisana"], format_func=str.title)
        use_topo = st.checkbox("Espesor topográfico automático", value=True)
    with r1c2:
        tilt_deg = st.slider("Inclinación topográfica [°]", 0.0, 25.0, 10.0, 0.5)
        topo_path = TopographicSurvey(volcano_name=volcano).rock_path_m(tilt_deg)
    with r1c3:
        density = st.slider("Densidad media de roca [g/cm³]", 1.8, 3.2, 2.65, 0.05)

    if use_topo:
        rock_path_m = topo_path
    else:
        rock_path_m = st.slider(
            "Espesor manual de roca [m]",
            100.0,
            4000.0,
            float(np.clip(topo_path, 100.0, 4000.0)),
            50.0,
        )

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        tof_dist_cm = st.slider("Separación frontal-trasera [cm]", 20.0, 150.0, 60.0, 5.0)
        fast_ps = st.slider("Jitter Fast Output SiPM [ps]", 100.0, 1000.0, 300.0, 25.0)
    with r2c2:
        n_panels = st.selectbox("Paneles de 1×1 m²", [1, 2, 4], index=0)
        months = st.slider("Duración de campaña [meses]", 1.0, 24.0, 6.0, 1.0)
    with r2c3:
        temp_mtn = st.slider("Temperatura en montaña [°C]", -15.0, 25.0, -5.0, 1.0)
        volc_alt_m = st.slider(
            "Altitud de estación [m s.n.m.]",
            0.0,
            6000.0,
            4500.0,
            50.0,
            key="volc_altitude_m",
            help="Ej.: Quito ~2 850 m, Refugio José Ribas (Cotopaxi) ~4 864 m.",
        )

    opacity = calculate_rock_opacity(rock_path_m, density_g_cm3=density)
    tof = TimeOfFlightFilter(distance_layers_cm=tof_dist_cm, sigma_timing_ps=fast_ps)
    n_sigmas = (2.0 * tof.expected_tof_ns) / tof.sigma_tof_ns
    exp_res = ModularExposureEstimator(panel_area_m2=1.0, n_panels=n_panels).estimate_counts(
        rock_path_m, months * 30.4375, solid_angle_sr=0.15, density_g_cm3=density, altitude_m=volc_alt_m
    )
    dcr_mtn = effective_dcr_hz({"dcr_hz": 1_200_000.0, "temperature_c": temp_mtn}) / 1000.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "E_min requerida",
        f"{opacity.min_energy_gev:.0f} GeV" if np.isfinite(opacity.min_energy_gev) else "∞",
        f"{rock_path_m:.0f} m · {opacity.opacity_mwe:.0f} m.w.e.",
    )
    m2.metric("Separación ToF", f"{n_sigmas:.1f} σ", f"Δt = ±{tof.expected_tof_ns:.2f} ns")
    m3.metric("Precisión densidad", f"±{exp_res['density_precision_pct']:.2f}%", f"{exp_res['expected_muon_counts']:,.0f} muones")
    m4.metric("DCR en montaña", f"{dcr_mtn:.0f} kHz", f"{temp_mtn:+.0f} °C")

    t_op, t_map3d, t_inv, t_tof, t_exp, t_grav = st.tabs(
        [
            "Topografía y Opacidad",
            "Mapa 3D / Cargar Modelo",
            "Inversión Tomográfica 2D",
            "Tiempo de Vuelo (ToF)",
            "Exposición Modular",
            "Acoplamiento Gravimétrico",
        ]
    )
    with t_op:
        st.plotly_chart(make_tilt_opacity_figure(volcano, density, tilt_deg), width="stretch")
        st.caption("Inclinar el telescopio hacia el cono superior reduce drásticamente el espesor de roca y la energía mínima requerida.")
    with t_map3d:
        mc1, mc2 = st.columns([1.4, 1.0])
        with mc1:
            uploaded = st.file_uploader(
                "Cargar modelo volcánico propio (DEM / voxel / malla 3D)",
                type=[ext.lstrip(".") for ext in SUPPORTED_VOLCANO_FORMATS],
                help="Formatos aceptados: .asc, .csv, .xyz, .npz, .npy, .tif, .tiff, .obj, .stl",
                key="volc_file_uploader",
            )
        with mc2:
            map_metric = st.selectbox(
                "Magnitud en el mapa",
                options=["opacity_mwe", "mean_density_g_cm3", "path_length_m", "e_min_gev"],
                format_func=lambda k: {
                    "opacity_mwe": "Opacidad [m.w.e.]",
                    "mean_density_g_cm3": "Densidad media [g/cm³]",
                    "path_length_m": "Espesor de roca [m]",
                    "e_min_gev": "Energía mínima E_min [GeV]",
                }[k],
                key="volc_map_metric",
            )
        pc1, pc2 = st.columns(2)
        det_x_m = pc1.slider("Distancia del detector al centro del volcán [m]", 500.0, 6000.0, 2300.0, 100.0, key="volc_det_x")
        det_z_m = pc2.slider("Altitud relativa del detector Z [m]", 0.0, 1800.0, 1050.0, 50.0, key="volc_det_z")
        active_model = None
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix.lower()
            raw_bytes = uploaded.getvalue()
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                st.error(
                    f"El archivo `{uploaded.name}` supera el límite de {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
                )
            else:
                tmp_path: Path | None = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(raw_bytes)
                        tmp_path = Path(tmp.name)
                    active_model = load_volcano_model(tmp_path)
                    st.success(f"Modelo cargado: **{uploaded.name}** (tipo: `{active_model.model_type}`).")
                except Exception as exc:
                    st.error(f"No se pudo cargar `{uploaded.name}`: {exc}")
                finally:
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)
        if active_model is None:
            active_model = ParametricVolcano3D.antisana_3d() if "antisana" in volcano else ParametricVolcano3D.cotopaxi_3d()
        st.plotly_chart(
            make_volcano_opacity_map_figure(active_model, origin_m=[-det_x_m, 0.0, det_z_m], metric=map_metric),
            width="stretch",
        )
        st.caption("La zona más clara/menos densa alrededor de acimut 0° refleja el conducto y cámara magmática de baja densidad en el modelo 3D heterogéneo.")
    with t_inv:
        ic1, ic2, ic3, ic4 = st.columns([1.4, 1.0, 1.2, 0.7])
        inv_filter = ic1.selectbox(
            "Filtro de fondo ML",
            options=list(ML_FILTER_PRESETS.keys()),
            format_func=lambda k: ML_FILTER_PRESETS[k]["label"],
            key="inv_filter_mode",
        )
        inv_lambda = ic2.slider("Suavizado Tikhonov λ", 0.1, 8.0, 1.5, 0.1, key="inv_lambda")
        inv_grav = ic3.checkbox("Acoplar gravimetría conjunta (Nishiyama 2014)", value=False, key="inv_use_grav")
        inv_seed = int(ic4.number_input("Semilla", value=42, step=1, key="inv_seed"))

        inv_campaign = simulate_muography_campaign(
            active_model,
            origin_m=[-det_x_m, 0.0, det_z_m],
            exposure_months=float(months),
            panel_area_m2=1.0,
            n_panels=int(n_panels),
            altitude_m=float(volc_alt_m),
            filter_mode=inv_filter,
            seed=inv_seed,
        )
        inv_res = invert_density_2d(
            inv_campaign,
            smoothing_lambda=float(inv_lambda),
            use_gravimetry=bool(inv_grav),
            seed=inv_seed,
        )
        im = inv_res["metrics"]
        im1, im2, im3, im4 = st.columns(4)
        im1.metric(
            "RMSE invertido",
            f"{im['rmse_inverted_g_cm3']:.3f} g/cm³",
            f"Crudo: {im['rmse_raw_g_cm3']:.3f} g/cm³",
            delta_color="inverse",
        )
        im2.metric("Correlación r", f"{im['pearson_r']:.3f}", f"σ post. media: {im['mean_posterior_sigma_g_cm3']:.2f}")
        im3.metric(
            "SNR conducto",
            f"{im['conduit_snr_sigma']:.1f} σ",
            "Detectado" if im["conduit_detected"] else "Débil (< 3σ)",
        )
        im4.metric("Muones útiles", f"{im['total_signal_counts']:,.0f}", f"Fondo res.: {im['total_bkg_counts']:,.0f}")

        st.plotly_chart(make_tomography_inversion_figure(inv_res), width="stretch")
        st.caption(
            "La inversión 2D regularizada (Tikhonov / MAP) recupera la zona de baja densidad del conducto central "
            "a partir de conteos Poisson con fondo residual según el clasificador ML seleccionado. "
            f"Contraste conducto − flanco: **{im['density_contrast_g_cm3']:+.2f} g/cm³**."
        )
        inv_rows = []
        for i_el, el_v in enumerate(inv_res["elev_deg"]):
            for j_az, az_v in enumerate(inv_res["azim_deg"]):
                if not inv_res["rock_mask"][i_el, j_az]:
                    continue
                inv_rows.append(
                    {
                        "elev_deg": round(float(el_v), 2),
                        "azim_deg": round(float(az_v), 2),
                        "rho_true_g_cm3": round(float(inv_res["true_density_g_cm3"][i_el, j_az]), 4),
                        "rho_inverted_g_cm3": round(float(inv_res["inverted_density_g_cm3"][i_el, j_az]), 4),
                        "anomaly_g_cm3": round(float(inv_res["anomaly_g_cm3"][i_el, j_az]), 4),
                        "sigma_post_g_cm3": round(float(inv_res["posterior_sigma_g_cm3"][i_el, j_az]), 4),
                    }
                )
        st.download_button(
            "Descargar malla invertida (CSV)",
            pd.DataFrame(inv_rows).to_csv(index=False),
            "inversion_tomografica_2d.csv",
            "text/csv",
            width="stretch",
        )
    with t_tof:
        st.plotly_chart(make_tof_figure(tof_dist_cm, fast_ps), width="stretch")
        st.caption("La separación entre las campanas forward (+Δt) y backward (−Δt) permite rechazar muones que entran por la espalda del detector.")
    with t_exp:
        st.plotly_chart(make_exposure_figure(rock_path_m, density, 0.15, n_panels, months, altitude_m=volc_alt_m), width="stretch")
        st.caption("Aumentar el área modular (1, 2 o 4 m²) o el tiempo de campaña reduce la incertidumbre estadística en densidad.")
    with t_grav:
        gc1, gc2, gc3 = st.columns(3)
        d_rho = gc1.slider("Contraste de densidad Δρ [g/cm³]", -1.0, 0.8, -0.4, 0.05)
        rad_m = gc2.slider("Radio de cámara [m]", 100.0, 1200.0, 500.0, 50.0)
        depth_m = gc3.slider("Profundidad [m]", 300.0, 3000.0, 1200.0, 100.0)
        bouguer = GravimetryCoupling.bouguer_slab_mgal(d_rho, 2.0 * rad_m)
        st.plotly_chart(make_gravimetry_figure(d_rho, rad_m, depth_m), width="stretch")
        st.caption(f"Referencia rápida (placa de Bouguer equivalente de {2 * rad_m:.0f} m): **Δg ≈ {bouguer:+.2f} mGal**.")


def _render_scan_panel(active_cfg: dict[str, Any]) -> None:
    param_labels = {
        "layer_gap": "Separación entre capas [cm]",
        "pitch_cm": "Pitch entre centros [cm]",
        "width_cm": "Ancho de barras [cm]",
        "count": "Barras por capa",
        "threshold_pe": "Umbral trigger [p.e.]",
        "cos_power": "Exponente cosⁿθ",
    }
    defaults = {
        "layer_gap": "5, 10, 15, 20, 25",
        "pitch_cm": "5.0, 5.2, 5.6, 6.2, 7.0",
        "width_cm": "3.0, 4.0, 5.0, 6.0",
        "count": "3, 4, 5, 6, 8",
        "threshold_pe": "5, 10, 25, 50, 100",
        "cos_power": "0, 2, 4, 6, 10",
    }
    s1, s2, s3, s4 = st.columns([2, 2, 1, 1])
    param = s1.selectbox("Parámetro", options=list(param_labels.keys()), format_func=lambda k: param_labels[k])
    raw_values = s2.text_input("Valores", value=defaults[param])
    scan_events_max = 2000 if PUBLIC_MODE else 5000
    scan_events = s3.number_input("Eventos/pt", 100, scan_events_max, 400, 100)
    if s4.button("Barrer", type="primary", width="stretch"):
        try:
            values = [float(v.strip()) for v in raw_values.split(",") if v.strip()]
        except ValueError:
            st.error("Ingresa únicamente números separados por coma (ej. 5, 10, 15).")
            return
        if not all(np.isfinite(values)):
            st.error("Todos los valores del barrido deben ser números finitos.")
            return
        if len(values) < 2:
            st.warning("Ingresa al menos 2 valores separados por coma.")
        elif len(values) > MAX_SCAN_POINTS:
            st.warning(f"Por estabilidad, el máximo permitido es {MAX_SCAN_POINTS} puntos por barrido.")
        else:
            with st.spinner(f"Ejecutando barrido de '{param}'..."):
                st.session_state["last_scan"] = run_scan(copy.deepcopy(active_cfg), param, values, int(scan_events), int(active_cfg["run"].get("seed", 12345)), output_dir=None)

    scan_data = st.session_state.get("last_scan")
    if scan_data is None:
        st.info("Elige un parámetro y pulsa **Barrer** para comparar tasa vs. resolución angular.")
        return
    st.plotly_chart(make_scan_figure(scan_data), width="stretch")
    df = pd.DataFrame(scan_data["results"])
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Descargar CSV", df.to_csv(index=False), f"scan_{scan_data['param_name']}.csv", "text/csv")


def _render_saved_runs_panel() -> None:
    runs = list_saved_runs(PROJECT_ROOT / "results")
    if not runs:
        st.info("No hay corridas guardadas en `results/`.")
        return
    names = [r["name"] for r in runs]
    selected = st.multiselect("Comparar corridas en disco", options=names, default=names[: min(4, len(names))])
    chosen = [r for r in runs if r["name"] in selected]
    if chosen:
        df = pd.DataFrame(
            [
                {
                    "Corrida": r["name"],
                    "Eventos": r["summary"].get("n_events"),
                    "Triggers": r["summary"].get("n_triggered"),
                    "Tasa [Hz]": round(r["summary"]["weighted_rate_hz"], 3) if r["summary"].get("weighted_rate_hz") is not None else None,
                    "Res. [°]": round(r["summary"]["mean_angular_resolution_deg"], 2) if r["summary"].get("mean_angular_resolution_deg") is not None else None,
                    "dE/dx": r["summary"].get("energy_loss", {}).get("model", "n/a"),
                }
                for r in chosen
            ]
        )
        st.dataframe(df, hide_index=True, width="stretch")

    inspect_name = st.selectbox("Inspeccionar detalles de", options=names)
    run = next(r for r in runs if r["name"] == inspect_name)
    with st.expander("Ver summary.json", expanded=False):
        st.json(run["summary"])
    if run["npz_path"]:
        with np.load(run["npz_path"], allow_pickle=False) as data:
            npz_dict = {k: data[k] for k in data.files}
        c1, c2 = st.columns(2)
        c1.plotly_chart(make_edep_figure(npz_dict), width="stretch")
        c2.plotly_chart(make_pe_figure(npz_dict), width="stretch")


def _render_export_panel(result: dict[str, Any]) -> None:
    summary, cfg = result["summary"], result["config"]
    ex1, ex2, ex3, ex4 = st.columns([2, 1, 1, 1])
    save_name = ex1.text_input("Nombre de carpeta", value="streamlit_run", label_visibility="collapsed")
    if ex2.button("Guardar en results/", width="stretch", disabled=PUBLIC_MODE):
        safe = "".join(c for c in save_name if c.isalnum() or c in ("_", "-")) or "streamlit_run"
        out_dir = save_run(result, PROJECT_ROOT / "results" / safe, make_plots=False)
        st.success(f"Guardado en `{out_dir.relative_to(PROJECT_ROOT)}`.")
    ex3.download_button("Descargar summary.json", json.dumps(summary, indent=2, ensure_ascii=False), "summary.json", "application/json", width="stretch")
    ex4.download_button("Descargar config.yaml", yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), "config.yaml", "application/x-yaml", width="stretch")
    if PUBLIC_MODE:
        st.caption("Modo público activo: la escritura en disco del servidor está deshabilitada; usa los botones de descarga directa.")


def _resolve_doc_path(primary: str, fallback: str) -> Path | None:
    p1 = PROJECT_ROOT / primary
    if p1.exists():
        return p1
    p2 = PROJECT_ROOT / fallback
    if p2.exists():
        return p2
    return None


def _render_docs_panel() -> None:
    q = st.text_input("Buscar en glosario", placeholder="Ej: muón, SiPM, Landau, ToF...").strip().lower()
    matches = [i for i in GLOSSARY_ITEMS if not q or q in i[0].lower() or q in i[1].lower() or q in i[2].lower()]
    if matches:
        st.dataframe(pd.DataFrame(matches, columns=["Término", "Categoría", "Explicación"]), hide_index=True, width="stretch")
    bib_md = _resolve_doc_path("BIBLIOGRAFIA.md", "docs/BIBLIOGRAFIA_ES.md")
    bib_tex = _resolve_doc_path("referencias.bib", "docs/referencias.bib")
    d1, d2 = st.columns(2)
    if bib_md is not None:
        txt = bib_md.read_text(encoding="utf-8")
        d1.download_button("Descargar BIBLIOGRAFIA.md", txt, bib_md.name, "text/markdown", width="stretch")
        with st.expander("Ver bibliografía completa (52 referencias)", expanded=False):
            st.markdown(txt)
    if bib_tex is not None:
        d2.download_button("Descargar referencias.bib", bib_tex.read_text(encoding="utf-8"), bib_tex.name, "application/x-bibtex", width="stretch")


def _render_ml_eval_panel() -> None:
    report_path = PROJECT_ROOT / "models" / "ml_evaluation_report.json"
    if not report_path.exists():
        st.info(
            "Aún no existe `models/ml_evaluation_report.json`. Genera un dataset y entrena con:\n"
            "`python -m muontoy dataset --config configs/volcano_cotopaxi_ml.yaml --events 45000 --out datasets/volcano_ml_45k`\n"
            "`python scripts/train_ml.py --dataset datasets/volcano_ml_45k --out models --device auto`"
        )
        return

    report = _load_json_cached(str(report_path), report_path.stat().st_mtime_ns)
    models = report.get("models", {})
    dnn = models.get("residual_dnn", {})
    gbdt = models.get("gbdt", {})
    cls = models.get("classical_cuts", {})

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("PyTorch ROC-AUC", f"{dnn.get('roc_auc', 0.0):.4f}", f"{(dnn.get('roc_auc', 0.0) - cls.get('roc_auc', 0.0)):+.4f} vs cortes")
    k2.metric("Rechazo fondo @95%", f"{100.0 * dnn.get('bkg_rej_at_95_eff', 0.0):.1f}%", f"GBDT: {100.0 * gbdt.get('bkg_rej_at_95_eff', 0.0):.1f}%")
    k3.metric("F1 en test (DNN)", f"{dnn.get('f1', 0.0):.4f}", f"Umbral = {dnn.get('threshold', 0.5):.2f}")
    k4.metric("Dispositivo", str(report.get("device_used", "cpu")).upper(), f"T_cal = {dnn.get('temperature', 1.0):.2f}")

    rows = []
    for key, label in [
        ("residual_dnn", "PyTorch Residual DNN"),
        ("gbdt", "GBDT (HistGradientBoosting)"),
        ("ensemble_dnn_gbdt", "Ensemble (DNN + GBDT)"),
        ("classical_cuts", "Cortes clásicos (χ²+ToF+kink)"),
    ]:
        m = models.get(key)
        if not m:
            continue
        rows.append(
            {
                "Modelo": label,
                "ROC-AUC": round(float(m.get("roc_auc", 0.0)), 4),
                "PR-AUC": round(float(m.get("pr_auc", 0.0)), 4),
                "F1": round(float(m.get("f1", 0.0)), 4),
                "Brier": round(float(m.get("brier", 0.0)), 4),
                "ECE": round(float(m.get("ece", 0.0)), 4),
                "Ef. señal [%]": round(100.0 * float(m.get("signal_efficiency", 0.0)), 2),
                "Rech. fondo @95% [%]": round(100.0 * float(m.get("bkg_rej_at_95_eff", 0.0)), 2),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    t_arch, t_geo, t_roc, t_sub, t_imp, t_score, t_rob = st.tabs(
        [
            "Arquitectura (Animada)",
            "Por Geometría y Validación",
            "Curvas ROC",
            "Rechazo por subtipo",
            "Importancia de variables",
            "Distribución P(muón)",
            "Robustez en Campo",
        ]
    )
    with t_arch:
        if report.get("sample_traces"):
            sample_choice = st.radio(
                "Evento real de test para animar paso a paso:",
                options=["signal", "background"],
                horizontal=True,
                format_func=lambda k: "Muón volcánico real (Señal)" if k == "signal" else "Evento de fondo real (Rechazado)",
                key="ml_arch_sample_kind",
            )
            st.plotly_chart(make_ml_architecture_animation_figure(report, sample_choice), width="stretch")
            st.caption("Pulsa **Reproducir** o mueve el control deslizante (P1–P6) para observar las activaciones reales capa por capa y las conexiones residuales skip.")
        else:
            st.info("Vuelve a entrenar con `scripts/train_ml.py` para registrar activaciones reales capa por capa.")
        diag_path = PROJECT_ROOT / "docs" / "arquitectura_ml_muontoy.png"
        if diag_path.exists():
            with st.expander("Ver y descargar diagrama de arquitectura en alta resolución (PNG 300 DPI)", expanded=False):
                st.image(str(diag_path), width="stretch")
                st.download_button(
                    "Descargar arquitectura_ml_muontoy.png",
                    diag_path.read_bytes(),
                    "arquitectura_ml_muontoy.png",
                    "image/png",
                    width="stretch",
                )
    with t_geo:
        per_g = report.get("per_geometry_metrics", {})
        cv = report.get("cv_summary")
        logo = report.get("logo_generalization", {})
        if per_g:
            st.plotly_chart(make_ml_per_geometry_figure(report), width="stretch")
            g_rows = []
            for gname, gm in per_g.items():
                d = gm.get("residual_dnn", {})
                g = gm.get("gbdt", {})
                l = logo.get(gname, {})
                g_rows.append(
                    {
                        "Geometría": SHAPE_LABELS.get(gname, gname),
                        "Test N": d.get("n_test", 0),
                        "DNN AUC": round(float(d.get("roc_auc", 0.0)), 4),
                        "GBDT AUC": round(float(g.get("roc_auc", 0.0)), 4),
                        "DNN Rech@95% [%]": round(100.0 * float(d.get("bkg_rej_at_95_eff", 0.0)), 2),
                        "LOGO DNN AUC": round(float(l.get("roc_auc", 0.0)), 4) if l else None,
                        "LOGO Ens. AUC": round(float(l.get("ensemble_roc_auc", 0.0)), 4) if (l and "ensemble_roc_auc" in l) else None,
                    }
                )
            st.dataframe(pd.DataFrame(g_rows), hide_index=True, width="stretch")
        else:
            st.info("Este reporte corresponde a una sola geometría. Entrena con `--all-geometries` para ver el desglose de las 6 formas.")
        if cv:
            st.caption(
                f"Validación cruzada estratificada ({cv['n_folds']}-fold): "
                f"**ROC-AUC = {cv['roc_auc_mean']:.4f} ± {cv['roc_auc_std']:.4f}** · "
                f"**F1 = {cv['f1_mean']:.4f} ± {cv['f1_std']:.4f}**."
            )
        edge = report.get("edge_export")
        if edge:
            fmt = str(edge.get("export_format", "torch.export (.pt2)"))
            st.markdown(f"##### Exportación Edge / Latencia ({fmt})")
            ec1, ec2, ec3, ec4 = st.columns(4)
            ec1.metric("Tamaño artefacto", f"{edge.get('artifact_size_kb', 0.0):.1f} KB", str(edge.get("artifact_path", "")))
            ec2.metric("Latencia CPU (1 evt)", f"{edge.get('cpu_single_us_per_event', 0.0):.1f} µs", f"{edge.get('cpu_single_events_per_sec', 0):,.0f} evt/s")
            ec3.metric("Throughput lote 1024", f"{edge.get('cpu_batch1024_events_per_sec', 0):,.0f} evt/s", f"{edge.get('cpu_batch1024_us_per_event', 0.0):.2f} µs/evt")
            ec4.metric("Paridad numérica", f"{edge.get('parity_max_abs_diff', 0.0):.2e}", "ONNX ok" if edge.get("onnx_exported") else fmt)
    with t_roc:
        st.plotly_chart(make_ml_roc_figure(report), width="stretch")
    with t_sub:
        st.plotly_chart(make_ml_subtype_rejection_figure(report), width="stretch")
    with t_imp:
        st.plotly_chart(make_ml_feature_importance_figure(report), width="stretch")
    with t_score:
        st.plotly_chart(make_ml_score_distribution_figure(report), width="stretch")
    with t_rob:
        rob_path = PROJECT_ROOT / "models" / "ml_robustness_report.json"
        if rob_path.exists():
            rob_rep = _load_json_cached(str(rob_path), rob_path.stat().st_mtime_ns)
            rs = rob_rep.get("robustness_summary", {})
            rk1, rk2, rk3, rk4 = st.columns(4)
            rk1.metric("AUC nominal", f"{rs.get('nominal_auc', 0.0):.4f}", f"F1: {rs.get('nominal_f1', 0.0):.3f}")
            rk2.metric(
                "Peor escenario",
                f"{rs.get('worst_auc', 0.0):.4f}",
                str(rs.get("worst_scenario_label", "n/a")),
            )
            rk3.metric("Caída máx. ΔAUC", f"-{rs.get('max_auc_drop', 0.0):.4f}", f"Media shift: {rs.get('mean_auc_across_shifts', 0.0):.4f}")
            rk4.metric("Diagnóstico", str(rs.get("status", "n/a")), f"{rob_rep.get('n_events_per_scenario', 0)} evt/esc.")
            st.plotly_chart(make_ml_robustness_figure(rob_rep), width="stretch")
            rob_rows = []
            for s in rob_rep.get("scenarios", []):
                rob_rows.append(
                    {
                        "Escenario": s.get("label"),
                        "DNN AUC": round(float(s["residual_dnn"]["roc_auc"]), 4),
                        "ΔAUC": round(float(s.get("delta_auc_vs_nominal", 0.0)), 4),
                        "DNN F1": round(float(s["residual_dnn"]["f1"]), 4),
                        "DNN Rech@95% [%]": round(100.0 * float(s["residual_dnn"]["bkg_rej_at_95_eff"]), 2),
                        "Cortes AUC": round(float(s["classical_cuts"]["roc_auc"]), 4),
                    }
                )
            st.dataframe(pd.DataFrame(rob_rows), hide_index=True, width="stretch")
        else:
            st.info(
                "Aún no existe `models/ml_robustness_report.json`. Ejecuta:\n"
                "`python -m muontoy robustness --events 800 --seed 123 --out models/ml_robustness_report.json`"
            )

        with st.expander("Probar condición extrema personalizada (modelo congelado)", expanded=False):
            sc1, sc2, sc3 = st.columns(3)
            c_temp = sc1.slider("Temperatura [°C]", -15.0, 25.0, 10.0, 1.0, key="rob_c_temp")
            c_dcr = sc1.slider("Factor DCR [×]", 1.0, 6.0, 2.0, 0.5, key="rob_c_dcr")
            c_pde = sc2.slider("Escala PDE", 0.5, 1.1, 0.85, 0.05, key="rob_c_pde")
            c_tof = sc2.slider("Jitter ToF [ps]", 200.0, 800.0, 450.0, 50.0, key="rob_c_tof")
            c_env = sc3.selectbox("Entorno", options=list(ENVIRONMENTS.keys()), index=0, key="rob_c_env")
            if st.button(f"Evaluar estrés personalizado ({ROB_CUSTOM_EVENTS} eventos)", key="rob_c_btn", width="stretch"):
                with st.spinner("Evaluando modelo PyTorch congelado bajo condición extrema..."):
                    c_rep = evaluate_model_under_domain_shift(
                        scenarios=[
                            {
                                "key": "custom",
                                "label": "Condición personalizada",
                                "temperature_c": c_temp,
                                "dcr_scale": c_dcr,
                                "pde_scale": c_pde,
                                "fast_output_ps": c_tof,
                                "environment": c_env,
                            }
                        ],
                        n_events_per_scenario=ROB_CUSTOM_EVENTS,
                        seed=77,
                    )
                st.session_state["rob_custom_result"] = c_rep["scenarios"][0]
            c_res = st.session_state.get("rob_custom_result")
            if c_res is not None:
                cm1, cm2, cm3 = st.columns(3)
                cm1.metric("DNN ROC-AUC", f"{c_res['residual_dnn']['roc_auc']:.4f}", f"Cortes: {c_res['classical_cuts']['roc_auc']:.4f}")
                cm2.metric("DNN F1", f"{c_res['residual_dnn']['f1']:.4f}")
                cm3.metric("Rechazo @95%", f"{100.0 * c_res['residual_dnn']['bkg_rej_at_95_eff']:.1f}%")


def _render_cost_panel(active_cfg: dict[str, Any]) -> None:
    st.markdown("#### Costo vs. Rendimiento (6 geometrías de centelladores)")
    st.caption(
        "Separa estrictamente partidas con fuente verificada (catálogos públicos y literatura científica) "
        "de partidas que requieren cotización directa (RFQ) o dependen de la logística local."
    )

    profile_keys = list(COST_PROFILES.keys())
    selected_profile = st.selectbox(
        "Perfil de referencia de costos",
        options=profile_keys,
        index=0,
        format_func=lambda k: COST_PROFILES[k]["label"],
        key="cost_profile_key",
    )
    st.info(COST_PROFILES[selected_profile]["description"])

    base_a = get_profile_assumptions(selected_profile)
    with st.expander("Configurar precios unitarios y supuestos RFQ", expanded=False):
        cc1, cc2, cc3 = st.columns(3)
        sipm_u = cc1.number_input(
            "SiPM MicroFC-60035 [USD/u] [Catálogo]",
            min_value=0.0,
            max_value=500.0,
            value=float(base_a.sipm_usd_per_ch),
            step=1.0,
            key=f"cost_sipm_{selected_profile}",
        )
        ext_kg = cc1.number_input(
            "Centellador extruido [USD/kg] [Lit.]",
            min_value=0.0,
            max_value=500.0,
            value=float(base_a.scint_extruded_usd_per_kg),
            step=1.0,
            key=f"cost_ext_{selected_profile}",
        )
        cast_kg = cc1.number_input(
            "Centellador colado [USD/kg] [Lit.]",
            min_value=0.0,
            max_value=1000.0,
            value=float(base_a.scint_cast_usd_per_kg),
            step=5.0,
            key=f"cost_cast_{selected_profile}",
        )
        wls_m = cc2.number_input(
            "Fibra WLS Kuraray Y-11 [USD/m] [Lit.]",
            min_value=0.0,
            max_value=100.0,
            value=float(base_a.wls_fiber_usd_per_m),
            step=0.5,
            key=f"cost_wls_{selected_profile}",
        )
        lead_kg = cc2.number_input(
            "Plomo blindaje [USD/kg] [Catálogo]",
            min_value=0.0,
            max_value=100.0,
            value=float(base_a.lead_usd_per_kg),
            step=0.5,
            key=f"cost_lead_{selected_profile}",
        )
        use_ext = cc2.checkbox(
            "Usar extrusión en barras/triangulares",
            value=bool(base_a.use_extruded_when_possible),
            key=f"cost_use_ext_{selected_profile}",
        )
        use_wls = cc2.checkbox(
            "Incluir fibra WLS en barras/tubos",
            value=bool(base_a.use_wls_for_bars),
            key=f"cost_use_wls_{selected_profile}",
        )
        daq_ch = cc3.number_input(
            "Electrónica DAQ/AFE [USD/canal] [RFQ]",
            min_value=0.0,
            max_value=500.0,
            value=float(base_a.daq_usd_per_ch),
            step=5.0,
            key=f"cost_daq_{selected_profile}",
        )
        mach_pc = cc3.number_input(
            "Mecanizado CNC no extruible [USD/pz] [RFQ]",
            min_value=0.0,
            max_value=500.0,
            value=float(base_a.custom_machining_usd_per_piece),
            step=2.0,
            key=f"cost_mach_{selected_profile}",
        )
        fixed_usd = cc3.number_input(
            "Costos fijos de campo [USD] [RFQ]",
            min_value=0.0,
            max_value=50000.0,
            value=float(base_a.fixed_field_usd),
            step=100.0,
            key=f"cost_fixed_{selected_profile}",
        )

    assumptions = CostAssumptions(
        profile_key=selected_profile,
        sipm_usd_per_ch=sipm_u,
        scint_extruded_usd_per_kg=ext_kg,
        scint_cast_usd_per_kg=cast_kg,
        use_extruded_when_possible=use_ext,
        use_wls_for_bars=use_wls,
        wls_fiber_usd_per_m=wls_m,
        lead_usd_per_kg=lead_kg,
        daq_usd_per_ch=daq_ch,
        custom_machining_usd_per_piece=mach_pc,
        fixed_field_usd=fixed_usd,
    )

    st.markdown("##### BOM del detector actual")
    curr_bom = estimate_detector_bom(active_cfg, assumptions=assumptions)
    qty = curr_bom["quantities"]
    bk1, bk2, bk3, bk4 = st.columns(4)
    bk1.metric("Hardware verificable", f"${curr_bom['verifiable_cost_usd']:,.2f}", f"{qty['n_sipm']} SiPMs")
    bk2.metric("Supuestos RFQ", f"${curr_bom['configurable_rfq_cost_usd']:,.2f}", f"{qty['non_extrudable_pieces']} pz no extr.")
    bk3.metric("Total estimado", f"${curr_bom['total_cost_usd']:,.2f}", f"${curr_bom['cost_per_channel_usd']:,.2f}/canal")
    bk4.metric("Masa centellador", f"{qty['scint_mass_kg']:.2f} kg", f"{qty['scint_volume_cm3']:,.0f} cm³")

    bd = curr_bom["breakdown"]
    bom_df = pd.DataFrame(
        [
            {"Partida": "SiPM (MicroFC-60035)", "Tipo": "Catálogo", "Cantidad": f"{qty['n_sipm']} canales", "Subtotal [USD]": bd["sipm_usd"]},
            {"Partida": f"Centellador ({curr_bom['scint_process']})", "Tipo": "Literatura", "Cantidad": f"{qty['scint_mass_kg']:.3f} kg", "Subtotal [USD]": bd["scintillator_usd"]},
            {"Partida": "Fibra WLS (Kuraray Y-11)", "Tipo": "Literatura", "Cantidad": f"{qty['wls_length_m']:.2f} m" if assumptions.use_wls_for_bars else "No activa", "Subtotal [USD]": bd["wls_fiber_usd"]},
            {"Partida": "Blindaje plomo (99.9% Pb)", "Tipo": "Catálogo / USGS", "Cantidad": f"{qty['lead_mass_kg']:.2f} kg", "Subtotal [USD]": bd["lead_usd"]},
            {"Partida": "DAQ / AFE", "Tipo": "Configurable / RFQ", "Cantidad": f"{qty['n_sipm']} canales", "Subtotal [USD]": bd["daq_usd"]},
            {"Partida": "Mecanizado CNC / pulido", "Tipo": "Configurable / RFQ", "Cantidad": f"{qty['non_extrudable_pieces']} piezas", "Subtotal [USD]": bd["custom_machining_usd"]},
            {"Partida": "Logística / gabinete campo", "Tipo": "Configurable / RFQ", "Cantidad": "1 sistema", "Subtotal [USD]": bd["fixed_field_usd"]},
        ]
    )
    st.dataframe(bom_df, hide_index=True, width="stretch")

    st.divider()
    st.markdown("##### Comparación estandarizada de las 6 geometrías (Pareto)")
    fc1, fc2, fc3 = st.columns([1.4, 1.0, 1.4])
    n_evt_cmp = fc1.slider("Eventos cósmicos por geometría", 200, MAX_COST_CMP_EVENTS, min(400, MAX_COST_CMP_EVENTS), 100, key="cost_cmp_events")
    inc_lead_cmp = fc2.checkbox("Incluir placa Pb (2 cm)", value=False, key="cost_cmp_lead")
    run_cmp = fc3.button("Ejecutar comparación de las 6 geometrías", type="primary", width="stretch", key="cost_cmp_btn")

    if run_cmp:
        with st.spinner(f"Simulando 6 geometrías ({n_evt_cmp} eventos c/u) y calculando frontera de Pareto..."):
            st.session_state["cost_comparison"] = compare_geometries_cost_performance(
                assumptions=assumptions,
                n_events=int(n_evt_cmp),
                seed=12345,
                include_lead=bool(inc_lead_cmp),
            )

    comp = st.session_state.get("cost_comparison")
    if comp is not None:
        y_choice = st.selectbox(
            "Métrica de rendimiento para el eje Y (Frontera de Pareto)",
            options=["dnn_roc_auc", "logo_dnn_auc", "overall_efficiency", "mean_angular_resolution_deg"],
            format_func=lambda k: {
                "dnn_roc_auc": "DNN ROC-AUC (60k multigeometría)",
                "logo_dnn_auc": "LOGO DNN ROC-AUC (generalización)",
                "overall_efficiency": "Eficiencia global simulada",
                "mean_angular_resolution_deg": "Resolución angular media [°] (menor es mejor)",
            }[k],
            key="cost_y_metric",
        )
        st.plotly_chart(make_cost_pareto_figure(comp, y_metric=y_choice), width="stretch")
        disp_rows = [
            {
                "Geometría": SHAPE_LABELS.get(r["geometry"], r["geometry"]),
                "Proceso": r["scint_process"],
                "SiPMs": r["n_sipm"],
                "Masa [kg]": r["scint_mass_kg"],
                "Verificable [$]": r["verifiable_cost_usd"],
                "RFQ [$]": r["configurable_rfq_cost_usd"],
                "Total [$]": r["total_cost_usd"],
                "$/canal": r["cost_per_channel_usd"],
                "Ef. global": r["overall_efficiency"],
                "Res. ang. [°]": r["mean_angular_resolution_deg"],
                "DNN AUC": r["dnn_roc_auc"],
                "LOGO AUC": r["logo_dnn_auc"],
                "Pareto ML": "Sí" if r["pareto_ml"] else "No",
                "Pareto Ang.": "Sí" if r["pareto_angular"] else "No",
            }
            for r in comp["rows"]
        ]
        df_cmp = pd.DataFrame(disp_rows)
        st.dataframe(df_cmp, hide_index=True, width="stretch")
        st.download_button(
            "Descargar comparación CSV",
            df_cmp.to_csv(index=False).encode("utf-8"),
            "comparacion_costo_geometrias.csv",
            "text/csv",
            width="stretch",
        )

    with st.expander("Trazabilidad de fuentes de costo (Catálogo, Literatura y RFQ)", expanded=False):
        st.dataframe(pd.DataFrame(COST_SOURCES_METADATA), hide_index=True, width="stretch")


def _render_lab_mode(presets: dict[str, dict[str, Any]]) -> None:
    active_cfg, n_events, seed, preset_key, run_clicked = _build_lab_sidebar(presets)
    if run_clicked:
        with st.spinner(f"Simulando {n_events:,} muones cósmicos..."):
            res = _run_simulation_safe(active_cfg, n_events=n_events, seed=seed)
        _record_run(res, preset_key, presets[preset_key]["label"])

    result = st.session_state["last_result"]
    _render_kpis(result["summary"])

    st.divider()
    # Vista previa 3D inmediata si la geometría o placas de plomo cambiaron antes de simular
    last_geom = json.dumps(result["config"].get("detector", {}), sort_keys=True)
    curr_geom = json.dumps(active_cfg.get("detector", {}), sort_keys=True)
    last_pb = json.dumps(result["config"].get("lead_shield", {}), sort_keys=True)
    curr_pb = json.dumps(active_cfg.get("lead_shield", {}), sort_keys=True)
    if last_geom != curr_geom or last_pb != curr_pb:
        st.info("Vista previa en vivo de la geometría/plomo actual. Pulsa **Ejecutar simulación** para actualizar trazas y métricas.")
        preview_boxes = build_detector(active_cfg)
        st.plotly_chart(make_detector_3d_figure(preview_boxes, active_cfg), width="stretch")
    else:
        _render_3d_section(result)

    st.divider()
    st.caption("Explora más herramientas solo cuando las necesites:")
    panel_opts = [
        PANEL_CLEAN,
        PANEL_EXPLAIN,
        PANEL_PLOTS,
        PANEL_HISTORY,
        PANEL_VOLCANO,
        PANEL_ML,
        PANEL_COST,
        PANEL_SCAN,
        PANEL_SAVED,
        PANEL_EXPORT,
        PANEL_DOCS,
    ]
    picked_panel = st.segmented_control(
        "Panel adicional",
        options=panel_opts,
        default=st.session_state.get("active_panel", PANEL_CLEAN),
        selection_mode="single",
        label_visibility="collapsed",
    )
    if picked_panel is not None:
        st.session_state["active_panel"] = picked_panel
    panel = st.session_state["active_panel"]

    if panel == PANEL_EXPLAIN:
        _render_explain_panel(result)
    elif panel == PANEL_PLOTS:
        _render_plots_panel(result)
    elif panel == PANEL_HISTORY:
        _render_history_panel()
    elif panel == PANEL_VOLCANO:
        _render_volcano_planner()
    elif panel == PANEL_ML:
        _render_ml_eval_panel()
    elif panel == PANEL_COST:
        _render_cost_panel(active_cfg)
    elif panel == PANEL_SCAN:
        _render_scan_panel(active_cfg)
    elif panel == PANEL_SAVED:
        _render_saved_runs_panel()
    elif panel == PANEL_EXPORT:
        _render_export_panel(result)
    elif panel == PANEL_DOCS:
        _render_docs_panel()


def main() -> None:
    presets = get_presets()
    _init_session_state(presets)

    h1, h2 = st.columns([1.4, 2.2])
    with h1:
        st.markdown("### MuonToy")
        if PUBLIC_MODE:
            st.caption("Modo nube (solo lectura): descargas directas activas.")
    with h2:
        mode = st.segmented_control(
            "Modo de la app",
            options=[MODE_BOOK, MODE_LAB],
            default=st.session_state.get("app_mode", MODE_LAB),
            selection_mode="single",
            label_visibility="collapsed",
        )
        if mode is not None:
            st.session_state["app_mode"] = mode

    if st.session_state["app_mode"] == MODE_BOOK:
        _render_book_mode(presets)
    else:
        _render_lab_mode(presets)


if __name__ == "__main__":
    main()
