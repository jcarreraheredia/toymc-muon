"""Aplicación web interactiva de MuonToy — Estudio de Geometrías (sin PyTorch).

Modos disponibles:
- Modo Libro (Guiado): recorrido paso a paso en 5 capítulos sobre geometría y detección.
- Modo Laboratorio (Libre): selector en vivo de 6 formas de centelladores, vista previa
  3D inmediata, visor multi-traza/individual e historial comparativo por sesión.
"""

from __future__ import annotations

import copy
import datetime as dt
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

from muontoy.geometry import build_detector, element_volume_cm3
from muontoy.output import save_run
from muontoy.scan import run_scan
from muontoy.simulate import simulate
from muontoy.sipm import effective_dcr_hz
from muontoy.ui_plots import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    SHAPE_LABELS,
    build_history_row,
    event_category_counts,
    explain_summary_plain_language,
    filter_events_by_category,
    get_presets,
    list_saved_runs,
    make_angular_res_figure,
    make_detector_3d_figure,
    make_edep_figure,
    make_energy_vs_pe_figure,
    make_hit_map_figure,
    make_multi_track_3d_figure,
    make_pe_figure,
    make_scan_figure,
    make_theta_figure,
    summarize_activated_scintillators,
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
PANEL_SCAN = "Barridos (Zoom)"
PANEL_SAVED = "Corridas guardadas"
PANEL_EXPORT = "Guardar / Exportar"
PANEL_DOCS = "Glosario y Bibliografía"

CATEGORY_OPTIONS = [
    ("con_trigger", "Con trigger"),
    ("con_senal", "Todas con señal"),
    ("cruzan_todas", "Cruzan las 4 capas"),
    ("detenidos_plomo", "Detenidas en plomo"),
    ("todos", "Todos los eventos"),
]

st.set_page_config(
    page_title="MuonToy — Estudio de Geometrías de Centelladores",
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
    ("Muón", "Partícula cósmica", "Partícula parecida al electrón pero ~200 veces más pesada. Llega continuamente desde la atmósfera."),
    ("Centellador (EJ-200 / BC-408)", "Detector", "Plástico especial que emite destellos de luz azul cuando un muón deposita energía al cruzarlo."),
    ("Barras triangulares intercaladas", "Geometría", "Barras de sección isósceles colocadas punta arriba y punta abajo para eliminar huecos y mejorar la posición mediante reparto de carga."),
    ("Tubos / cilindros", "Geometría", "Varillas cilíndricas sólidas o huecas. La longitud recorrida varía con la distancia al eje del tubo."),
    ("Pirámides / troncos", "Geometría", "Elementos piramidales en cuadrícula 2D cuyo espesor disminuye hacia el vértice."),
    ("Panal hexagonal", "Geometría", "Arreglo de prismas hexagonales regulares que empaqueta el área activa de forma compacta."),
    ("SiPM (MicroFC-60035)", "Sensor de luz", "Fotomultiplicador de silicio de 6x6 mm con 18,980 microceldas que convierte luz en pulsos eléctricos."),
    ("Fotoelectrón (p.e.)", "Unidad de señal", "Cantidad de avalanchas eléctricas generadas en el SiPM. Un muón produce cientos o miles de p.e."),
    ("DCR (Dark Count Rate)", "Ruido térmico", "Pulsos falsos por calor en el SiPM. Se duplica aproximadamente cada +10 °C."),
    ("Distribución de Landau", "Física de energía", "Fluctuación asimétrica de la energía depositada en plástico delgado, con cola hacia energías altas."),
    ("Trigger (coincidencia)", "Electrónica", "Regla para guardar un evento: exigir señal por encima del umbral en varias capas dentro de una ventana temporal."),
    ("Resolución angular (Δψ)", "Calidad de imagen", "Error en grados entre la dirección reconstruida y la dirección verdadera del muón."),
    ("Placa de plomo (Pb)", "Blindaje opcional", "Absorbedor denso colocado entre capas intermedias que frena muones lentos y produce dispersión múltiple (Highland)."),
]


def _default_layer_gap(cfg: dict[str, Any]) -> float:
    layers = cfg["detector"]["layers"]
    if len(layers) >= 2:
        return float(abs(layers[1]["z_cm"] - layers[0]["z_cm"]))
    return 10.0


def _build_layers_for_shape(
    shape_kind: str,
    layer_gap: float,
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    layers: list[dict[str, Any]] = []
    if shape_kind == "bars":
        for i, (name, axis) in enumerate(zip(["X1", "Y1", "X2", "Y2"], ["x", "y", "x", "y"])):
            layers.append(
                {
                    "name": name,
                    "z_cm": float(i * layer_gap),
                    "kind": "bars",
                    "axis": axis,
                    "count": int(params["count"]),
                    "thickness_cm": float(params["thickness_cm"]),
                    "width_cm": float(params["width_cm"]),
                    "length_cm": float(params["length_cm"]),
                    "pitch_cm": float(params["pitch_cm"]),
                    "sipm_ends": str(params.get("sipm_ends", "both")),
                }
            )
    elif shape_kind == "triangular_bars":
        for i, (name, axis) in enumerate(zip(["X1", "Y1", "X2", "Y2"], ["x", "y", "x", "y"])):
            layers.append(
                {
                    "name": name,
                    "z_cm": float(i * layer_gap),
                    "kind": "triangular_bars",
                    "axis": axis,
                    "count": int(params["count"]),
                    "width_cm": float(params["width_cm"]),
                    "thickness_cm": float(params["thickness_cm"]),
                    "length_cm": float(params["length_cm"]),
                    "pitch_cm": float(params["pitch_cm"]),
                    "alternating": bool(params["alternating"]),
                    "sipm_ends": str(params.get("sipm_ends", "both")),
                }
            )
    elif shape_kind == "tubes":
        axis_mode = str(params.get("tube_axis", "xy"))
        if axis_mode == "z":
            g = int(params["grid_n"])
            p = float(params["pitch_cm"])
            for i in range(4):
                layers.append(
                    {
                        "name": f"C{i + 1}",
                        "z_cm": float(i * layer_gap),
                        "kind": "tubes",
                        "axis": "z",
                        "grid": [g, g],
                        "radius_cm": float(params["radius_cm"]),
                        "inner_radius_cm": float(params["inner_radius_cm"]),
                        "length_cm": float(params["length_cm"]),
                        "pitch_cm": [p, p],
                        "sipm_ends": str(params.get("sipm_ends", "positive")),
                    }
                )
        else:
            for i, (name, axis) in enumerate(zip(["X1", "Y1", "X2", "Y2"], ["x", "y", "x", "y"])):
                layers.append(
                    {
                        "name": name,
                        "z_cm": float(i * layer_gap),
                        "kind": "tubes",
                        "axis": axis,
                        "count": int(params["count"]),
                        "radius_cm": float(params["radius_cm"]),
                        "inner_radius_cm": float(params["inner_radius_cm"]),
                        "length_cm": float(params["length_cm"]),
                        "pitch_cm": float(params["pitch_cm"]),
                        "sipm_ends": str(params.get("sipm_ends", "both")),
                    }
                )
    elif shape_kind == "pyramids":
        g = int(params["grid_n"])
        p = float(params["pitch_cm"])
        for i in range(4):
            layers.append(
                {
                    "name": f"P{i + 1}",
                    "z_cm": float(i * layer_gap),
                    "kind": "pyramids",
                    "grid": [g, g],
                    "base_cm": float(params["base_cm"]),
                    "top_cm": float(params["top_cm"]),
                    "thickness_cm": float(params["height_cm"]),
                    "orientation": int(params["orientation"]),
                    "pitch_cm": [p, p],
                    "sipm": str(params.get("sipm", "base")),
                }
            )
    elif shape_kind == "hexagons":
        g = int(params["grid_n"])
        for i in range(4):
            layers.append(
                {
                    "name": f"H{i + 1}",
                    "z_cm": float(i * layer_gap),
                    "kind": "hexagons",
                    "grid": [g, g],
                    "radius_cm": float(params["radius_cm"]),
                    "thickness_cm": float(params["thickness_cm"]),
                    "gap_cm": float(params["gap_cm"]),
                    "sipm": str(params.get("sipm", "face")),
                }
            )
    else:  # tiles
        g = int(params["grid_n"])
        w = float(params["width_cm"])
        p = float(params["pitch_cm"])
        for i in range(4):
            layers.append(
                {
                    "name": f"T{i + 1}",
                    "z_cm": float(i * layer_gap),
                    "kind": "tiles",
                    "grid": [g, g],
                    "tile_size_cm": [w, w],
                    "thickness_cm": float(params["thickness_cm"]),
                    "pitch_cm": [p, p],
                    "sipm": str(params.get("sipm", "face")),
                }
            )
    return layers


def _geometry_signature(cfg: dict[str, Any]) -> str:
    return json.dumps(
        {
            "material": cfg["detector"]["material"],
            "layers": cfg["detector"]["layers"],
            "lead_shield": cfg.get("lead_shield", {}),
        },
        sort_keys=True,
    )


def _sync_sidebar_from_config(preset_key: str, cfg: dict[str, Any]) -> None:
    first = cfg["detector"]["layers"][0]
    kind = str(first.get("kind", "bars")).lower()
    st.session_state["sb_preset"] = preset_key
    st.session_state["active_preset_key"] = preset_key
    st.session_state["sb_shape"] = kind
    st.session_state["sb_n_events"] = int(np.clip(cfg["run"].get("n_events", 500), 100, 10000))
    st.session_state["sb_layer_gap"] = float(np.clip(_default_layer_gap(cfg), 5.0, 40.0))
    st.session_state["sb_material"] = str(cfg["detector"].get("material", "EJ200")).upper()
    loss = str(cfg.get("energy_loss", {}).get("model", "landau")).lower()
    st.session_state["sb_loss_model"] = loss if loss in ("landau", "gaussian", "constant") else "landau"
    st.session_state["sb_noise"] = bool(cfg.get("sipm", {}).get("noise_enabled", True))
    st.session_state["sb_temp"] = float(np.clip(cfg.get("sipm", {}).get("temperature_c", 21.0), -20.0, 45.0))
    st.session_state["sb_lead"] = bool(cfg.get("lead_shield", {}).get("enabled", False))
    st.session_state["sb_lead_thick"] = float(np.clip(cfg.get("lead_shield", {}).get("thickness_cm", 2.0), 0.5, 10.0))
    st.session_state["sb_cos_power"] = float(np.clip(cfg.get("source", {}).get("cos_power", 2.0), 0.0, 12.0))
    st.session_state["sb_seed"] = int(cfg.get("run", {}).get("seed", 12345))
    st.session_state["sb_thresh"] = float(np.clip(cfg.get("trigger", {}).get("threshold_pe", 10.0), 1.0, 100.0))
    st.session_state["sb_min_layers"] = int(np.clip(cfg.get("trigger", {}).get("min_layers", 3), 2, len(cfg["detector"]["layers"])))
    st.session_state["sb_window"] = float(np.clip(cfg.get("trigger", {}).get("window_ns", 20.0), 2.0, 100.0))

    # Parámetros específicos de forma con valores seguros
    st.session_state["sb_bar_count"] = int(first.get("count", 5)) if kind == "bars" else 5
    st.session_state["sb_bar_width"] = float(first.get("width_cm", 5.0)) if kind == "bars" else 5.0
    st.session_state["sb_bar_thick"] = float(first.get("thickness_cm", 1.0)) if kind == "bars" else 1.0
    st.session_state["sb_bar_len"] = float(first.get("length_cm", 25.0)) if kind == "bars" else 25.0
    st.session_state["sb_bar_pitch"] = float(first.get("pitch_cm", 5.2)) if kind == "bars" else 5.2

    st.session_state["sb_tri_count"] = int(first.get("count", 11)) if kind == "triangular_bars" else 11
    st.session_state["sb_tri_width"] = float(first.get("width_cm", 4.0)) if kind == "triangular_bars" else 4.0
    st.session_state["sb_tri_thick"] = float(first.get("thickness_cm", 2.0)) if kind == "triangular_bars" else 2.0
    st.session_state["sb_tri_len"] = float(first.get("length_cm", 24.0)) if kind == "triangular_bars" else 24.0
    st.session_state["sb_tri_pitch"] = float(first.get("pitch_cm", 2.0)) if kind == "triangular_bars" else 2.0
    st.session_state["sb_tri_alt"] = bool(first.get("alternating", True)) if kind == "triangular_bars" else True

    st.session_state["sb_tube_axis"] = "z" if (kind == "tubes" and str(first.get("axis", "x")).lower() == "z") else "xy"
    st.session_state["sb_tube_count"] = int(first.get("count", 7)) if kind == "tubes" and "count" in first else 7
    st.session_state["sb_tube_grid"] = int(first.get("grid", [3, 3])[0]) if kind == "tubes" and "grid" in first else 3
    st.session_state["sb_tube_r"] = float(first.get("radius_cm", 1.5)) if kind == "tubes" else 1.5
    st.session_state["sb_tube_rin"] = float(first.get("inner_radius_cm", 0.0)) if kind == "tubes" else 0.0
    st.session_state["sb_tube_len"] = float(first.get("length_cm", 24.0)) if kind == "tubes" else 24.0
    raw_tp = first.get("pitch_cm", 3.2) if kind == "tubes" else 3.2
    st.session_state["sb_tube_pitch"] = float(raw_tp[0] if isinstance(raw_tp, list) else raw_tp)

    st.session_state["sb_pyr_grid"] = int(first.get("grid", [3, 3])[0]) if kind == "pyramids" else 3
    st.session_state["sb_pyr_base"] = float(first.get("base_cm", 8.0)) if kind == "pyramids" else 8.0
    st.session_state["sb_pyr_top"] = float(first.get("top_cm", 2.0)) if kind == "pyramids" else 2.0
    st.session_state["sb_pyr_h"] = float(first.get("thickness_cm", 4.0)) if kind == "pyramids" else 4.0
    st.session_state["sb_pyr_ori"] = "Vértice arriba" if (int(first.get("orientation", 1)) >= 0 if kind == "pyramids" else True) else "Vértice abajo"
    raw_pp = first.get("pitch_cm", [8.4, 8.4]) if kind == "pyramids" else [8.4, 8.4]
    st.session_state["sb_pyr_pitch"] = float(raw_pp[0] if isinstance(raw_pp, list) else raw_pp)

    st.session_state["sb_hex_grid"] = int(first.get("grid", [3, 3])[0]) if kind == "hexagons" else 3
    st.session_state["sb_hex_r"] = float(first.get("radius_cm", 4.5)) if kind == "hexagons" else 4.5
    st.session_state["sb_hex_t"] = float(first.get("thickness_cm", 1.5)) if kind == "hexagons" else 1.5
    st.session_state["sb_hex_gap"] = float(first.get("gap_cm", 0.3)) if kind == "hexagons" else 0.3

    st.session_state["sb_tile_grid"] = int(first.get("grid", [3, 3])[0]) if kind == "tiles" else 3
    st.session_state["sb_tile_w"] = float(first.get("tile_size_cm", [10.0, 10.0])[0]) if kind == "tiles" else 10.0
    st.session_state["sb_tile_t"] = float(first.get("thickness_cm", 1.0)) if kind == "tiles" else 1.0
    st.session_state["sb_tile_pitch"] = float(first.get("pitch_cm", [10.2, 10.2])[0]) if kind == "tiles" else 10.2


def _record_run(result: dict[str, Any], preset_key: str, label: str, set_as_ref_if_first: bool = False) -> dict[str, Any]:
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
    if "sb_preset" not in st.session_state:
        _sync_sidebar_from_config("barras", presets["barras"]["config"])
    if "run_history" not in st.session_state:
        st.session_state["run_history"] = []
    if "last_result" not in st.session_state:
        with st.spinner("Preparando simulación inicial de demostración..."):
            res = _run_simulation_safe(presets["barras"]["config"], n_events=300, seed=12345)
        _record_run(res, "barras", presets["barras"]["label"], set_as_ref_if_first=True)


def _render_scintillator_chips(event_hits: list[Any]) -> None:
    scints = summarize_activated_scintillators(event_hits)
    if not scints:
        st.caption("Ningún centellador activado en este evento.")
        return
    chips_html = "".join(
        f"<span class='scint-chip'>{s['layer']} #{s['bar_index']} · {s['edep_mev']:.2f} MeV · {s['total_n_fired']} p.e.</span>"
        for s in scints
    )
    st.markdown(f"**Centelladores activados ({len(scints)}):**<br>{chips_html}", unsafe_allow_html=True)


def _render_event_card(ev: Any, ev_hits: list[Any], compact: bool = False) -> None:
    if ev.stopped_in_lead:
        badge = "<span class='event-badge-warn'>Detenido en plomo</span>"
    elif ev.crosses_all_layers and ev.triggered:
        badge = "<span class='event-badge-ok'>Cruza 4 capas (Trigger)</span>"
    elif ev.triggered:
        badge = "<span class='event-badge-ok'>Trigger activado</span>"
    elif ev.n_hits > 0:
        badge = "<span class='event-badge-warn'>Señal parcial</span>"
    else:
        badge = "<span class='event-badge-no'>Sin señal</span>"

    st.markdown(f"#### Muón #{ev.event_id}  {badge}", unsafe_allow_html=True)
    if compact:
        st.markdown(
            f"- **Energía:** `{ev.energy_gev:.2f} GeV` · **θ:** `{ev.theta_deg:.1f}°`\n"
            f"- **Depósito:** `{ev.total_edep_mev:.2f} MeV` · **Señal:** `{ev.total_n_fired:,} p.e.`"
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
            f"- **Detenido en plomo:** `{'Sí' if ev.stopped_in_lead else 'No'}`"
        )
    _render_scintillator_chips(ev_hits)
    if not compact:
        scints = summarize_activated_scintillators(ev_hits)
        if scints:
            with st.expander(f"Ver tabla detallada ({len(scints)} elementos)", expanded=False):
                st.dataframe(
                    pd.DataFrame(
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
                    ),
                    hide_index=True,
                    width="stretch",
                )


def _render_book_mode(presets: dict[str, dict[str, Any]]) -> None:
    chapter_titles = [
        "1. Rayos cósmicos y flujo angular",
        "2. Formas de centelladores en 3D",
        "3. Centelleo Landau y sensor SiPM MicroFC-60035",
        "4. Lanza tu primera simulación",
        "5. El efecto «zoom» y comparación de diseños",
    ]
    ch = int(np.clip(st.session_state.get("book_chapter", 0), 0, len(chapter_titles) - 1))
    st.progress((ch + 1) / len(chapter_titles), text=f"Capítulo {ch + 1} de {len(chapter_titles)}")

    nt1, nt2, nt3 = st.columns([1, 2.5, 1])
    if nt1.button("Anterior", disabled=(ch == 0), key="book_prev_top", width="stretch"):
        st.session_state["book_chapter"] = ch - 1
        st.rerun()
    picked = nt2.selectbox("Ir a capítulo", list(range(len(chapter_titles))), index=ch, format_func=lambda i: chapter_titles[i], label_visibility="collapsed")
    if picked != ch:
        st.session_state["book_chapter"] = int(picked)
        st.rerun()
    if nt3.button("Siguiente", disabled=(ch == len(chapter_titles) - 1), key="book_next_top", width="stretch"):
        st.session_state["book_chapter"] = ch + 1
        st.rerun()

    st.markdown(f"## {chapter_titles[ch]}")

    if ch == 0:
        st.markdown(
            "<div class='book-card'>Los muones cósmicos caen continuamente desde la atmósfera siguiendo aproximadamente "
            "una ley angular <b>cosⁿ(θ)</b> (para flujo cósmico real, <b>n = 2</b>). Un valor más alto de <b>n</b> "
            "concentra los muones cerca de la vertical; <b>n = 0</b> representa llegada isotrópica.</div>",
            unsafe_allow_html=True,
        )
        n_demo = st.slider("Exponente angular n", 0.0, 10.0, 2.0, 0.5)
        grid_deg = np.linspace(0.0, 89.0, 180)
        grid_rad = np.radians(grid_deg)
        pdf = (n_demo + 1.0) * (np.cos(grid_rad) ** n_demo) * np.sin(grid_rad) * (np.pi / 180.0)
        fig = go.Figure(go.Scatter(x=grid_deg, y=pdf, mode="lines", fill="tozeroy", line=dict(color=ACCENT_BLUE, width=2.5), name=f"cos^{n_demo:g}(θ)·sin(θ)"))
        fig.update_layout(title=f"Distribución angular f(θ) para n = {n_demo:g}", xaxis_title="Ángulo cenital θ [°]", yaxis_title="Densidad de probabilidad [1/°]", template="plotly_white", height=380)
        st.plotly_chart(fig, width="stretch")

    elif ch == 1:
        st.markdown(
            "<div class='book-card'>Esta versión simple te permite intercambiar <b>6 geometrías reales de centelladores</b> "
            "con intersección 3D analítica exacta. Cambia la forma abajo y arrastra el visor para explorar sus dimensiones, "
            "volumen de plástico y ubicación de SiPMs.</div>",
            unsafe_allow_html=True,
        )
        pk = st.selectbox("Elige una forma para explorar", ["barras", "triangulos", "tubos", "piramides", "hexagonos", "tiles"], format_func=lambda k: presets[k]["label"])
        pcfg = presets[pk]["config"]
        pboxes = build_detector(pcfg)
        vol = sum(element_volume_cm3(b) for b in pboxes)
        c1, c2, c3 = st.columns(3)
        c1.metric("Elementos", len(pboxes))
        c2.metric("Sensores SiPM", sum(len(b.sipm_positions) for b in pboxes))
        c3.metric("Volumen total", f"{vol:,.0f} cm³")
        st.plotly_chart(make_detector_3d_figure(pboxes, pcfg), width="stretch")

    elif ch == 2:
        st.markdown(
            "<div class='book-card'>Un muón pierde alrededor de <b>2 MeV/cm</b> en plástico EJ-200 siguiendo una "
            "<b>distribución de Landau</b> (pico principal + cola asimétrica por electrones delta). El sensor <b>SiPM MicroFC-60035</b> "
            "convierte esa luz en fotoelectrones (p.e.), pero también tiene ruido térmico (DCR) que cambia fuertemente con la temperatura.</div>",
            unsafe_allow_html=True,
        )
        t_demo = st.slider("Temperatura ambiente del SiPM [°C]", -15.0, 40.0, 21.0, 1.0)
        dcr_val = effective_dcr_hz({"dcr_hz": 1_200_000.0, "temperature_c": t_demo}) / 1000.0
        temps = np.linspace(-20.0, 45.0, 66)
        dcrs = [effective_dcr_hz({"dcr_hz": 1_200_000.0, "temperature_c": float(t)}) / 1000.0 for t in temps]
        c1, c2 = st.columns(2)
        c1.metric("DCR efectivo", f"{dcr_val:,.0f} kHz")
        c2.metric("Cuentas oscuras esperadas en 20 ns", f"{dcr_val * 1000 * 20e-9:.3f} p.e.")
        fig_d = go.Figure()
        fig_d.add_trace(go.Scatter(x=temps, y=dcrs, mode="lines", name="DCR(T)", line=dict(color=ACCENT_BLUE, width=2.5)))
        fig_d.add_trace(go.Scatter(x=[t_demo], y=[dcr_val], mode="markers", marker=dict(size=10, color=ACCENT_AMBER), name="Temperatura elegida"))
        fig_d.update_layout(title="Ruido térmico DCR del MicroFC-60035 vs. temperatura", xaxis_title="Temperatura [°C]", yaxis_title="DCR [kHz]", template="plotly_white", height=360)
        st.plotly_chart(fig_d, width="stretch")

    elif ch == 3:
        st.markdown(
            "<div class='book-card'>Una simulación Monte Carlo lanza cientos de muones virtuales a través del detector "
            "para medir qué porcentaje activa el trigger y cuánta energía deposita. Pulsa el botón para probarlo en vivo.</div>",
            unsafe_allow_html=True,
        )
        shape_pick = st.selectbox("Forma para la demostración", ["barras", "triangulos", "tubos", "piramides", "hexagonos", "tiles"], format_func=lambda k: presets[k]["label"], key="book_sim_shape")
        if st.button("Simular 300 muones", type="primary"):
            with st.spinner("Ejecutando simulación de demostración..."):
                st.session_state["book_demo_result"] = _run_simulation_safe(presets[shape_pick]["config"], n_events=300, seed=2026)
        demo_res = st.session_state.get("book_demo_result") or st.session_state.get("last_result")
        s = demo_res["summary"]
        k1, k2, k3 = st.columns(3)
        k1.metric("Cruzan 4 capas", s["n_cross_all_layers"])
        k2.metric("Activan trigger", s["n_triggered"])
        k3.metric("Energía media", f"{(s.get('mean_total_edep_mev') or 0):.2f} MeV")
        st.plotly_chart(make_multi_track_3d_figure(demo_res["boxes"], demo_res["config"], demo_res["events"], demo_res["hits"], max_tracks=30), width="stretch")

    else:
        st.markdown(
            "<div class='book-card'>Separar las capas del detector actúa como el <b>zoom de una cámara</b>: "
            "capas cercanas aumentan la tasa de muones (gran angular), mientras capas separadas reducen el error angular "
            "(teleobjetivo). En el Modo Laboratorio puedes comparar las 6 formas, guardar cada corrida en el historial "
            "y fijar una como referencia para medir mejoras.</div>",
            unsafe_allow_html=True,
        )
        if st.button("Abrir el Modo Laboratorio (Libre)", type="primary"):
            st.session_state["app_mode"] = MODE_LAB
            st.rerun()

    st.divider()
    nb1, _, nb3 = st.columns([1, 2.5, 1])
    if nb1.button("Anterior", disabled=(ch == 0), key="book_prev_bot", width="stretch"):
        st.session_state["book_chapter"] = ch - 1
        st.rerun()
    if nb3.button("Siguiente", disabled=(ch == len(chapter_titles) - 1), key="book_next_bot", width="stretch"):
        st.session_state["book_chapter"] = ch + 1
        st.rerun()


def _build_lab_sidebar(presets: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], int, int, str, bool]:
    st.sidebar.header("Configuración")

    prev_preset = st.session_state.get("active_preset_key", "barras")
    preset_key = st.sidebar.selectbox(
        "Escenario rápido",
        options=list(presets.keys()),
        key="sb_preset",
        format_func=lambda k: presets[k]["label"],
    )
    if preset_key != prev_preset:
        _sync_sidebar_from_config(preset_key, presets[preset_key]["config"])
        st.rerun()

    st.sidebar.caption(presets[preset_key]["description"])
    run_clicked = st.sidebar.button("Ejecutar simulación", type="primary", width="stretch")

    shape_kind = st.sidebar.selectbox(
        "Forma del centellador",
        options=list(SHAPE_LABELS.keys()),
        key="sb_shape",
        format_func=lambda k: SHAPE_LABELS[k],
    )
    layer_gap = float(st.sidebar.slider("Separación entre capas [cm]", 5.0, 40.0, step=1.0, key="sb_layer_gap"))
    n_events = int(st.sidebar.slider("Muones a simular", 100, 10000, step=100, key="sb_n_events"))

    # Controles dinámicos según la forma seleccionada
    shape_params: dict[str, Any] = {}
    with st.sidebar.container():
        if shape_kind == "bars":
            c1, c2 = st.columns(2)
            shape_params["count"] = int(c1.slider("Barras/capa", 2, 14, key="sb_bar_count"))
            shape_params["width_cm"] = float(c2.number_input("Ancho [cm]", 1.0, 15.0, step=0.5, key="sb_bar_width"))
            c3, c4 = st.columns(2)
            shape_params["thickness_cm"] = float(c3.number_input("Espesor [cm]", 0.5, 5.0, step=0.2, key="sb_bar_thick"))
            shape_params["pitch_cm"] = float(c4.number_input("Pitch [cm]", 1.0, 20.0, step=0.2, key="sb_bar_pitch"))
            shape_params["length_cm"] = float(st.number_input("Largo [cm]", 5.0, 80.0, step=1.0, key="sb_bar_len"))
        elif shape_kind == "triangular_bars":
            c1, c2 = st.columns(2)
            shape_params["count"] = int(c1.slider("Triángulos/capa", 3, 25, key="sb_tri_count"))
            shape_params["width_cm"] = float(c2.number_input("Base [cm]", 1.0, 12.0, step=0.5, key="sb_tri_width"))
            c3, c4 = st.columns(2)
            shape_params["thickness_cm"] = float(c3.number_input("Altura [cm]", 0.5, 8.0, step=0.2, key="sb_tri_thick"))
            shape_params["pitch_cm"] = float(c4.number_input("Pitch [cm]", 0.5, 15.0, step=0.2, key="sb_tri_pitch"))
            shape_params["length_cm"] = float(st.number_input("Largo [cm]", 5.0, 80.0, step=1.0, key="sb_tri_len"))
            shape_params["alternating"] = st.checkbox("Intercalar arriba/abajo", key="sb_tri_alt")
        elif shape_kind == "tubes":
            shape_params["tube_axis"] = st.radio("Orientación", ["xy", "z"], horizontal=True, key="sb_tube_axis", format_func=lambda v: "Cruzados (X-Y)" if v == "xy" else "Verticales (Z)")
            c1, c2 = st.columns(2)
            shape_params["radius_cm"] = float(c1.number_input("Radio ext. [cm]", 0.5, 8.0, step=0.1, key="sb_tube_r"))
            max_rin = max(shape_params["radius_cm"] - 0.1, 0.0)
            if st.session_state.get("sb_tube_rin", 0.0) > max_rin:
                st.session_state["sb_tube_rin"] = 0.0
            shape_params["inner_radius_cm"] = float(c2.number_input("Radio int. [cm]", 0.0, max_rin, step=0.1, key="sb_tube_rin"))
            c3, c4 = st.columns(2)
            if shape_params["tube_axis"] == "z":
                shape_params["grid_n"] = int(c3.slider("Cuadrícula N×N", 2, 6, key="sb_tube_grid"))
            else:
                shape_params["count"] = int(c3.slider("Tubos/capa", 2, 16, key="sb_tube_count"))
            shape_params["pitch_cm"] = float(c4.number_input("Pitch [cm]", 1.0, 20.0, step=0.2, key="sb_tube_pitch"))
            shape_params["length_cm"] = float(st.number_input("Largo [cm]", 2.0, 80.0, step=1.0, key="sb_tube_len"))
        elif shape_kind == "pyramids":
            c1, c2 = st.columns(2)
            shape_params["grid_n"] = int(c1.slider("Cuadrícula N×N", 2, 6, key="sb_pyr_grid"))
            shape_params["base_cm"] = float(c2.number_input("Base [cm]", 2.0, 18.0, step=0.5, key="sb_pyr_base"))
            max_top = max(shape_params["base_cm"] - 0.2, 0.0)
            if st.session_state.get("sb_pyr_top", 2.0) > max_top:
                st.session_state["sb_pyr_top"] = 0.0
            c3, c4 = st.columns(2)
            shape_params["top_cm"] = float(c3.number_input("Tope [cm] (0=punta)", 0.0, max_top, step=0.5, key="sb_pyr_top"))
            shape_params["height_cm"] = float(c4.number_input("Altura [cm]", 1.0, 12.0, step=0.5, key="sb_pyr_h"))
            shape_params["pitch_cm"] = float(st.number_input("Pitch [cm]", 2.0, 25.0, step=0.2, key="sb_pyr_pitch"))
            ori_str = st.radio("Orientación", ["Vértice arriba", "Vértice abajo"], horizontal=True, key="sb_pyr_ori")
            shape_params["orientation"] = 1 if ori_str == "Vértice arriba" else -1
        elif shape_kind == "hexagons":
            c1, c2 = st.columns(2)
            shape_params["grid_n"] = int(c1.slider("Panal N×N", 2, 6, key="sb_hex_grid"))
            shape_params["radius_cm"] = float(c2.number_input("Radio hex. [cm]", 1.0, 12.0, step=0.5, key="sb_hex_r"))
            c3, c4 = st.columns(2)
            shape_params["thickness_cm"] = float(c3.number_input("Espesor [cm]", 0.5, 6.0, step=0.2, key="sb_hex_t"))
            shape_params["gap_cm"] = float(c4.number_input("Holgura [cm]", 0.0, 5.0, step=0.1, key="sb_hex_gap"))
        else:  # tiles
            c1, c2 = st.columns(2)
            shape_params["grid_n"] = int(c1.slider("Cuadrícula N×N", 2, 6, key="sb_tile_grid"))
            shape_params["width_cm"] = float(c2.number_input("Lado tile [cm]", 2.0, 20.0, step=0.5, key="sb_tile_w"))
            c3, c4 = st.columns(2)
            shape_params["thickness_cm"] = float(c3.number_input("Espesor [cm]", 0.5, 5.0, step=0.2, key="sb_tile_t"))
            shape_params["pitch_cm"] = float(c4.number_input("Pitch [cm]", 2.0, 25.0, step=0.2, key="sb_tile_pitch"))

    cfg = copy.deepcopy(presets[preset_key]["config"])
    cfg["detector"]["layers"] = _build_layers_for_shape(shape_kind, layer_gap, shape_params)

    # Expander 1: Física, SiPM y Plomo
    with st.sidebar.expander("Física, SiPM y Plomo", expanded=False):
        cfg["detector"]["material"] = st.selectbox("Material centellador", ["EJ200", "BC408"], key="sb_material")
        cfg.setdefault("energy_loss", {})["model"] = st.selectbox(
            "Pérdida de energía (dE/dx)",
            ["landau", "gaussian", "constant"],
            key="sb_loss_model",
            format_func=lambda m: {"landau": "Landau (realista)", "gaussian": "Gaussiano", "constant": "Constante"}[m],
        )
        cfg.setdefault("sipm", {})["noise_enabled"] = st.toggle("Ruido SiPM real (DCR/OCT/AP)", key="sb_noise")
        temp_c = float(st.slider("Temperatura [°C]", -20.0, 45.0, step=1.0, key="sb_temp"))
        cfg["sipm"]["temperature_c"] = temp_c
        st.caption(f"DCR efectivo: **{effective_dcr_hz(cfg['sipm']) / 1000:.0f} kHz**")
        lead_on = st.toggle("Placa de plomo opcional", key="sb_lead")
        lead_thick = float(st.slider("Grosor plomo [cm]", 0.5, 10.0, step=0.5, key="sb_lead_thick"))
        layers = cfg["detector"]["layers"]
        cfg["lead_shield"] = {
            "enabled": lead_on,
            "thickness_cm": lead_thick,
            "z_cm": float(0.5 * (layers[1]["z_cm"] + layers[2]["z_cm"])) if len(layers) >= 3 else float(layer_gap),
        }

    # Expander 2: Fuente y Trigger
    with st.sidebar.expander("Fuente y Trigger", expanded=False):
        if str(cfg["source"]["kind"]).lower() == "cosmic":
            cfg["source"]["cos_power"] = float(st.slider("Exponente angular cosⁿθ", 0.0, 12.0, step=0.5, key="sb_cos_power"))
        seed = int(st.number_input("Semilla aleatoria", step=1, key="sb_seed"))
        cfg["trigger"]["threshold_pe"] = float(st.slider("Umbral trigger [p.e.]", 1.0, 100.0, step=1.0, key="sb_thresh"))
        cfg["trigger"]["min_layers"] = int(st.slider("Capas mínimas", 2, len(cfg["detector"]["layers"]), key="sb_min_layers"))
        cfg["trigger"]["window_ns"] = float(st.slider("Ventana [ns]", 2.0, 100.0, step=1.0, key="sb_window"))

    seed = int(st.session_state.get("sb_seed", 12345))
    st.sidebar.divider()
    n_hist = len(st.session_state.get("run_history", []))
    ref_entry = _get_reference_entry()
    ref_txt = f"Ref: **#{ref_entry['run_id']}**" if ref_entry else "Sin referencia fijada"
    st.sidebar.caption(f"Historial de sesión: **{n_hist}** corrida(s) · {ref_txt}")
    return cfg, n_events, seed, preset_key, run_clicked


def _render_kpis(summary: dict[str, Any]) -> None:
    ref = _get_reference_entry()
    active_id = st.session_state.get("active_run_id")
    use_ref = ref is not None and ref["run_id"] != active_id
    rs = ref["summary"] if use_ref else None

    k1, k2, k3 = st.columns(3)
    n_trig = int(summary.get("n_triggered", 0))
    n_ev = max(int(summary.get("n_events", 1)), 1)
    if use_ref and rs is not None:
        d_eff = 100.0 * ((n_trig / n_ev) - (rs.get("n_triggered", 0) / max(rs.get("n_events", 1), 1)))
        trig_delta = f"{d_eff:+.1f} pp vs #{ref['run_id']}"
    else:
        trig_delta = f"{100.0 * n_trig / n_ev:.1f}% · {summary.get('scintillator_volume_cm3', 0):,.0f} cm³ plástico"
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


def _render_3d_section(result: dict[str, Any], active_cfg: dict[str, Any]) -> None:
    geom_changed = _geometry_signature(active_cfg) != _geometry_signature(result["config"])
    if geom_changed:
        st.info("Cambiaste la geometría en la barra lateral. Pulsa **Ejecutar simulación** para actualizar las métricas y trazas.")
        if st.checkbox("Ver previsualización 3D de la nueva geometría", value=True, key="show_live_preview"):
            try:
                p_boxes = build_detector(active_cfg)
                p_vol = sum(element_volume_cm3(b) for b in p_boxes)
                st.caption(
                    f"Previsualización en vivo: **{len(p_boxes)} elementos**, "
                    f"**{sum(len(b.sipm_positions) for b in p_boxes)} SiPMs**, "
                    f"**{p_vol:,.0f} cm³** de plástico."
                )
                st.plotly_chart(make_detector_3d_figure(p_boxes, active_cfg), width="stretch")
                return
            except Exception as exc:
                st.error(f"Geometría inválida: {exc}")

    events, hits, boxes, cfg = result["events"], result["hits"], result["boxes"], result["config"]
    counts = event_category_counts(events)
    cat_keys = [k for k, _ in CATEGORY_OPTIONS]
    cat_labels = {k: f"{lbl} ({counts[k]})" for k, lbl in CATEGORY_OPTIONS}

    c_mode, c_cat, c_extra = st.columns([1.6, 1.8, 1.2])
    with c_mode:
        vm = st.segmented_control("Modo de visor", [VIEW_MULTI, VIEW_SINGLE], default=st.session_state.get("viewer_mode", VIEW_MULTI), selection_mode="single", label_visibility="collapsed")
        if vm is not None:
            st.session_state["viewer_mode"] = vm
        viewer_mode = st.session_state["viewer_mode"]
    with c_cat:
        category = st.selectbox("Filtrar eventos", cat_keys, format_func=lambda k: cat_labels[k], label_visibility="collapsed", key="viewer_category")

    filtered = filter_events_by_category(events, category)
    if not filtered:
        st.info("No hay eventos en esta categoría para la corrida actual.")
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
            fig_multi = make_multi_track_3d_figure(boxes, cfg, filtered, hits, max_tracks=max_tracks, highlighted_event_id=hl_id)
            sel = st.plotly_chart(fig_multi, width="stretch", on_select="rerun", selection_mode="points", key="visor_3d_multi")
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
            picked_hl = st.selectbox("Resaltar traza", pick_opts, index=pick_opts.index(cur_hl), format_func=lambda v: "Ninguna (ver todas)" if v is None else f"Muón #{v}")
            if picked_hl != cur_hl:
                st.session_state["highlighted_event_id"] = picked_hl
                st.rerun()
            if picked_hl is not None:
                ev = next(e for e in filtered if int(e.event_id) == int(picked_hl))
                _render_event_card(ev, hits_by_event.get(int(picked_hl), []), compact=True)
                if st.button("Aislar esta traza", width="stretch"):
                    st.session_state["viewer_mode"] = VIEW_SINGLE
                    st.session_state["single_event_id"] = int(picked_hl)
                    st.rerun()
            else:
                st.markdown(
                    "<div class='plain-box'><b>Leyenda rápida</b><br>"
                    "<span style='color:#15803D;font-weight:700;'>[Verde]</span> Trigger activado<br>"
                    "<span style='color:#2563EB;font-weight:700;'>[Azul]</span> Señal parcial<br>"
                    "<span style='color:#7C3AED;font-weight:700;'>[Morado]</span> Detenida en plomo<br>"
                    "<span style='color:#64748B;font-weight:700;'>[Gris]</span> Sin trigger</div>",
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
            picked_single = st.selectbox("Elegir evento", ids[:300], index=ids[:300].index(cur_id) if cur_id in ids[:300] else 0, format_func=lambda v: f"Muón #{v}")
            if int(picked_single) != int(cur_id):
                st.session_state["single_event_id"] = int(picked_single)
                st.rerun()
            _render_event_card(ev, ev_hits, compact=False)


def _render_explain_panel(result: dict[str, Any]) -> None:
    lines_html = []
    for line in explain_summary_plain_language(result["summary"], result["config"]):
        formatted = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
        formatted = re.sub(r"`(.+?)`", r"<code>\1</code>", formatted)
        lines_html.append(f"<li>{formatted}</li>")
    st.markdown(f"<div class='plain-box'><b>Resumen en lenguaje sencillo</b><ul style='margin:0.35rem 0 0 1.2rem;'>{''.join(lines_html)}</ul></div>", unsafe_allow_html=True)


def _render_plots_panel(result: dict[str, Any]) -> None:
    events, hits, boxes, cfg = result["events"], result["hits"], result["boxes"], result["config"]
    pair = st.radio("Elige qué par de gráficas ver:", ["Energía y luz SiPM", "Ángulo y mapa de elementos", "Linealidad y resolución", "Ver todas (6)"], horizontal=True)
    if pair in ("Energía y luz SiPM", "Ver todas (6)"):
        g1, g2 = st.columns(2)
        g1.plotly_chart(make_edep_figure(events), width="stretch")
        g2.plotly_chart(make_pe_figure(events), width="stretch")
    if pair in ("Linealidad y resolución", "Ver todas (6)"):
        g3, g4 = st.columns(2)
        g3.plotly_chart(make_energy_vs_pe_figure(events), width="stretch")
        g4.plotly_chart(make_angular_res_figure(events), width="stretch")
    if pair in ("Ángulo y mapa de elementos", "Ver todas (6)"):
        g5, g6 = st.columns(2)
        g5.plotly_chart(make_theta_figure(events, cfg), width="stretch")
        g6.plotly_chart(make_hit_map_figure(hits, boxes), width="stretch")


def _render_history_panel() -> None:
    history: list[dict[str, Any]] = st.session_state.get("run_history", [])
    if not history:
        st.info("Todavía no hay corridas en el historial de esta sesión.")
        return
    hist_df = pd.DataFrame([build_history_row(e) for e in reversed(history)])
    st.dataframe(hist_df, hide_index=True, width="stretch")

    ids = [e["run_id"] for e in reversed(history)]
    label_map = {e["run_id"]: f"#{e['run_id']} — {e['label']} ({e['timestamp']})" for e in history}
    c_sel, c_restore, c_ref = st.columns([2.2, 1.4, 1.4])
    chosen_id = c_sel.selectbox("Seleccionar corrida", ids, format_func=lambda i: label_map[i], label_visibility="collapsed")
    chosen = next(e for e in history if e["run_id"] == chosen_id)
    if c_restore.button("Restaurar configuración", width="stretch"):
        st.session_state["last_result"] = chosen["result"]
        st.session_state["active_run_id"] = chosen["run_id"]
        st.session_state["highlighted_event_id"] = None
        _sync_sidebar_from_config(chosen["preset_key"], chosen["config"])
        st.rerun()
    is_ref = bool(chosen.get("is_reference"))
    if c_ref.button("Quitar Referencia" if is_ref else "Marcar como Referencia", width="stretch"):
        for e in history:
            e["is_reference"] = False
        st.session_state["reference_run_id"] = None if is_ref else chosen["run_id"]
        if not is_ref:
            chosen["is_reference"] = True
        st.rerun()

    if len(history) >= 2:
        labels = [f"#{e['run_id']}" for e in history]
        rates = [e["summary"].get("weighted_rate_hz") for e in history]
        angs = [e["summary"].get("mean_angular_resolution_deg") for e in history]
        p1, p2 = st.columns(2)
        fig_r = go.Figure(go.Bar(x=labels, y=[r if r is not None else 0 for r in rates], marker_color=ACCENT_BLUE))
        fig_r.update_layout(title="Tasa [Hz] en la sesión", template="plotly_white", height=280, margin=dict(t=42, b=36))
        p1.plotly_chart(fig_r, width="stretch")
        fig_a = go.Figure(go.Bar(x=labels, y=[a if a is not None else 0 for a in angs], marker_color=ACCENT_AMBER))
        fig_a.update_layout(title="Resolución angular [°] (menor = mejor)", template="plotly_white", height=280, margin=dict(t=42, b=36))
        p2.plotly_chart(fig_a, width="stretch")


def _render_scan_panel(active_cfg: dict[str, Any]) -> None:
    param_labels = {
        "layer_gap": "Separación entre capas [cm]",
        "pitch_cm": "Pitch / holgura [cm]",
        "count": "Elementos por capa / lado N×N",
        "width_cm": "Ancho / base [cm]",
        "radius_cm": "Radio (tubos/hexágonos) [cm]",
        "thickness_cm": "Espesor / altura [cm]",
        "threshold_pe": "Umbral trigger [p.e.]",
        "cos_power": "Exponente cosⁿθ",
    }
    defaults = {
        "layer_gap": "5, 10, 15, 20, 25",
        "pitch_cm": "5.0, 5.2, 5.6, 6.2, 7.0",
        "count": "3, 4, 5, 6",
        "width_cm": "3.0, 4.0, 5.0, 6.0",
        "radius_cm": "1.0, 1.5, 2.0, 2.5",
        "thickness_cm": "1.0, 1.5, 2.0, 3.0",
        "threshold_pe": "5, 10, 25, 50, 100",
        "cos_power": "0, 2, 4, 6, 10",
    }
    s1, s2, s3, s4 = st.columns([2, 2, 1, 1])
    param = s1.selectbox("Parámetro", list(param_labels.keys()), format_func=lambda k: param_labels[k])
    raw_values = s2.text_input("Valores", value=defaults[param])
    scan_events = s3.number_input("Eventos/pt", 100, 5000, 400, 100)
    if s4.button("Barrer", type="primary", width="stretch"):
        values = [float(v.strip()) for v in raw_values.split(",") if v.strip()]
        if len(values) < 2:
            st.warning("Ingresa al menos 2 valores separados por coma.")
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
    selected = st.multiselect("Comparar corridas en disco", names, default=names[: min(4, len(names))])
    chosen = [r for r in runs if r["name"] in selected]
    if chosen:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Corrida": r["name"],
                        "Forma": r["summary"].get("geometry_kind", "n/a"),
                        "Eventos": r["summary"].get("n_events"),
                        "Triggers": r["summary"].get("n_triggered"),
                        "Tasa [Hz]": round(r["summary"]["weighted_rate_hz"], 3) if r["summary"].get("weighted_rate_hz") is not None else None,
                        "Res. [°]": round(r["summary"]["mean_angular_resolution_deg"], 2) if r["summary"].get("mean_angular_resolution_deg") is not None else None,
                    }
                    for r in chosen
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    inspect_name = st.selectbox("Inspeccionar detalles de", names)
    run = next(r for r in runs if r["name"] == inspect_name)
    with st.expander("Ver summary.json", expanded=False):
        st.json(run["summary"])
    if run["npz_path"]:
        with np.load(run["npz_path"]) as data:
            npz_dict = {k: data[k] for k in data.files}
        c1, c2 = st.columns(2)
        c1.plotly_chart(make_edep_figure(npz_dict), width="stretch")
        c2.plotly_chart(make_pe_figure(npz_dict), width="stretch")


def _render_export_panel(result: dict[str, Any]) -> None:
    summary, cfg = result["summary"], result["config"]
    ex1, ex2, ex3, ex4 = st.columns([2, 1, 1, 1])
    save_name = ex1.text_input("Nombre de carpeta", value="geom_run", label_visibility="collapsed")
    if ex2.button("Guardar en results/", width="stretch"):
        safe = "".join(c for c in save_name if c.isalnum() or c in ("_", "-")) or "geom_run"
        out_dir = save_run(result, PROJECT_ROOT / "results" / safe, make_plots=False)
        st.success(f"Guardado en `{out_dir.relative_to(PROJECT_ROOT)}`.")
    ex3.download_button("Descargar summary.json", json.dumps(summary, indent=2, ensure_ascii=False), "summary.json", "application/json", width="stretch")
    ex4.download_button("Descargar config.yaml", yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), "config.yaml", "application/x-yaml", width="stretch")


def _resolve_doc_path(primary: str, fallback: str) -> Path | None:
    p1 = PROJECT_ROOT / primary
    if p1.exists():
        return p1
    p2 = PROJECT_ROOT / fallback
    if p2.exists():
        return p2
    return None


def _render_docs_panel() -> None:
    q = st.text_input("Buscar en glosario", placeholder="Ej: triángulo, tubo, SiPM, Landau...").strip().lower()
    matches = [i for i in GLOSSARY_ITEMS if not q or q in i[0].lower() or q in i[1].lower() or q in i[2].lower()]
    if matches:
        st.dataframe(pd.DataFrame(matches, columns=["Término", "Categoría", "Explicación"]), hide_index=True, width="stretch")
    bib_md = _resolve_doc_path("BIBLIOGRAFIA.md", "docs/BIBLIOGRAFIA_ES.md")
    bib_tex = _resolve_doc_path("referencias.bib", "docs/referencias.bib")
    d1, d2 = st.columns(2)
    if bib_md is not None:
        txt = bib_md.read_text(encoding="utf-8")
        d1.download_button("Descargar BIBLIOGRAFIA.md", txt, bib_md.name, "text/markdown", width="stretch")
        with st.expander("Ver bibliografía completa (34 referencias)", expanded=False):
            st.markdown(txt)
    if bib_tex is not None:
        d2.download_button("Descargar referencias.bib", bib_tex.read_text(encoding="utf-8"), bib_tex.name, "application/x-bibtex", width="stretch")


def _render_lab_mode(presets: dict[str, dict[str, Any]]) -> None:
    active_cfg, n_events, seed, preset_key, run_clicked = _build_lab_sidebar(presets)
    if run_clicked:
        with st.spinner(f"Simulando {n_events:,} muones cósmicos..."):
            res = _run_simulation_safe(active_cfg, n_events=n_events, seed=seed)
        shape_lbl = SHAPE_LABELS.get(res["summary"]["geometry_kind"], presets[preset_key]["label"])
        _record_run(res, preset_key, shape_lbl)

    result = st.session_state["last_result"]
    _render_kpis(result["summary"])
    st.divider()
    _render_3d_section(result, active_cfg)
    st.divider()
    st.caption("Explora más herramientas solo cuando las necesites:")
    panel_opts = [PANEL_CLEAN, PANEL_EXPLAIN, PANEL_PLOTS, PANEL_HISTORY, PANEL_SCAN, PANEL_SAVED, PANEL_EXPORT, PANEL_DOCS]
    picked_panel = st.segmented_control("Panel adicional", panel_opts, default=st.session_state.get("active_panel", PANEL_CLEAN), selection_mode="single", label_visibility="collapsed")
    if picked_panel is not None:
        st.session_state["active_panel"] = picked_panel
    panel = st.session_state["active_panel"]

    if panel == PANEL_EXPLAIN:
        _render_explain_panel(result)
    elif panel == PANEL_PLOTS:
        _render_plots_panel(result)
    elif panel == PANEL_HISTORY:
        _render_history_panel()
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
    h1.markdown("### MuonToy — Geometría Simple")
    with h2:
        mode = st.segmented_control("Modo de la app", [MODE_BOOK, MODE_LAB], default=st.session_state.get("app_mode", MODE_LAB), selection_mode="single", label_visibility="collapsed")
        if mode is not None:
            st.session_state["app_mode"] = mode

    if st.session_state["app_mode"] == MODE_BOOK:
        _render_book_mode(presets)
    else:
        _render_lab_mode(presets)


if __name__ == "__main__":
    main()
