"""Guardado de resultados y gráficas de diagnóstico."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # permite generar figuras sin abrir una ventana

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .simulate import Event, Hit


def _dataclass_arrays(items: list[Any]) -> dict[str, np.ndarray]:
    """Convierte una lista de dataclasses en un diccionario de arreglos."""

    if not items:
        return {}
    names = [field.name for field in fields(items[0])]
    return {name: np.array([getattr(item, name) for item in items]) for name in names}


def save_run(
    result: dict[str, Any],
    output_dir: str | Path,
    make_plots: bool = True,
) -> Path:
    """Guarda eventos, hits, resumen y (opcionalmente) figuras."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    for name, value in _dataclass_arrays(result["events"]).items():
        arrays[f"event_{name}"] = value
    for name, value in _dataclass_arrays(result["hits"]).items():
        arrays[f"hit_{name}"] = value

    np.savez_compressed(output_path / "events.npz", **arrays)

    with (output_path / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(result["summary"], handle, indent=2, ensure_ascii=False)

    if make_plots:
        plot_all(result, output_path / "plots")

    return output_path


def _save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _box_edges(center: np.ndarray, size: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Devuelve las 12 aristas de una caja."""

    low = center - size / 2.0
    high = center + size / 2.0
    corners = np.array(
        [
            [low[0], low[1], low[2]],
            [high[0], low[1], low[2]],
            [high[0], high[1], low[2]],
            [low[0], high[1], low[2]],
            [low[0], low[1], high[2]],
            [high[0], low[1], high[2]],
            [high[0], high[1], high[2]],
            [low[0], high[1], high[2]],
        ]
    )
    pairs = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    return [(corners[a], corners[b]) for a, b in pairs]


def plot_geometry(boxes: list[Any], path: Path) -> None:
    """Dibuja las cajas del detector y las posiciones de los SiPM."""

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    layer_names: list[str] = []
    for box in boxes:
        if box.layer not in layer_names:
            layer_names.append(box.layer)

    colors = {name: plt.cm.tab10(index % 10) for index, name in enumerate(layer_names)}
    for box in boxes:
        color = colors[box.layer]
        for start, end in _box_edges(box.center, box.size):
            ax.plot(
                [start[0], end[0]],
                [start[1], end[1]],
                [start[2], end[2]],
                color=color,
                linewidth=1.0,
                alpha=0.8,
            )

    sipm_points = [position for box in boxes for position in box.sipm_positions]
    if sipm_points:
        sipm_array = np.array(sipm_points)
        ax.scatter(
            sipm_array[:, 0],
            sipm_array[:, 1],
            sipm_array[:, 2],
            color="black",
            s=14,
            marker="o",
            depthshade=False,
            label="SiPM",
        )

    handles = [
        Line2D([0], [0], color=colors[name], lw=2, label=name) for name in layer_names
    ]
    if sipm_points:
        handles.append(Line2D([0], [0], color="black", marker="o", lw=0, label="SiPM"))
    ax.legend(handles=handles, loc="upper right", fontsize=8)

    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_zlabel("z [cm]")
    ax.set_title("Geometría del detector")

    centers = np.array([box.center for box in boxes])
    sizes = np.array([box.size for box in boxes])
    ranges = (centers + sizes / 2).max(axis=0) - (centers - sizes / 2).min(axis=0)
    ranges[ranges <= 0] = 1.0
    ax.set_box_aspect(ranges)
    ax.view_init(elev=25, azim=-60)

    _save_figure(fig, path)


def plot_edep(events: list[Event], path: Path) -> None:
    """Histograma de energía depositada total por evento."""

    values = [event.total_edep_mev for event in events if event.total_edep_mev > 0]
    if not values:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(values, bins=60, histtype="stepfilled", alpha=0.75, color="tab:blue", label="Distribución")
    mean_val = float(np.mean(values))
    ax.axvline(mean_val, color="red", linestyle="--", linewidth=1.5, label=f"Media: {mean_val:.2f} MeV")
    ax.set_xlabel("Energía depositada total [MeV]")
    ax.set_ylabel("Eventos")
    ax.set_title("Energía depositada por evento")
    ax.grid(alpha=0.3)
    ax.legend()
    _save_figure(fig, path)


def plot_pe(events: list[Event], path: Path) -> None:
    """Histograma de celdas disparadas (p.e.) por evento."""

    values = [event.total_n_fired for event in events if event.total_n_fired > 0]
    if not values:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(values, bins=60, histtype="stepfilled", alpha=0.75, color="tab:orange", label="Distribución")
    mean_val = float(np.mean(values))
    ax.axvline(mean_val, color="brown", linestyle="--", linewidth=1.5, label=f"Media: {mean_val:.1f} p.e.")
    ax.set_xlabel("Celdas disparadas por evento (p.e.)")
    ax.set_ylabel("Eventos")
    ax.set_title("Respuesta del SiPM")
    ax.grid(alpha=0.3)
    ax.legend()
    _save_figure(fig, path)


def plot_hit_map(hits: list[Hit], boxes: list[Any], path: Path) -> None:
    """Mapa de ocupación: capa contra índice de barra/tile."""

    # Cada barra puede tener dos SiPM; para el mapa contamos una vez por caja.
    selected = []
    seen_boxes: set[tuple[int, int]] = set()
    for hit in hits:
        key = (hit.event_id, hit.box_id)
        if hit.n_fired > 0 and key not in seen_boxes:
            seen_boxes.add(key)
            selected.append(hit)
    if not selected:
        return

    layer_names: list[str] = []
    for box in boxes:
        if box.layer not in layer_names:
            layer_names.append(box.layer)

    x_values = np.array([hit.bar_index for hit in selected])
    y_values = np.array([hit.layer_index for hit in selected])
    max_bar = int(max(x_values)) + 1
    n_layers = int(max(y_values)) + 1

    fig, ax = plt.subplots(figsize=(7, 4.5))
    histogram, x_edges, y_edges, image = ax.hist2d(
        x_values,
        y_values,
        bins=[
            np.arange(-0.5, max_bar + 0.5),
            np.arange(-0.5, n_layers + 0.5),
        ],
        cmap="viridis",
    )
    ax.set_xticks(range(max_bar))
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels(layer_names[:n_layers])
    ax.set_xlabel("Índice de barra/tile")
    ax.set_ylabel("Capa")
    ax.set_title("Mapa de hits")
    fig.colorbar(image, ax=ax, label="Hits")
    _save_figure(fig, path)


def plot_theta(events: list[Event], config: dict[str, Any], path: Path) -> None:
    """Distribución angular de los muones generados con barras de error Poisson."""

    values = [event.theta_deg for event in events]
    if not values:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    n_bins = 45
    bin_range = (0.0, 90.0)
    counts, bin_edges = np.histogram(values, bins=n_bins, range=bin_range)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_width = bin_edges[1] - bin_edges[0]
    total_events = len(values)

    density = counts / (total_events * bin_width)
    density_err = np.sqrt(counts) / (total_events * bin_width)

    # Gráfica de puntos simulados con barras de error Poisson (sqrt(N))
    ax.errorbar(
        bin_centers,
        density,
        yerr=density_err,
        fmt="o",
        markersize=3,
        color="tab:green",
        ecolor="tab:green",
        elinewidth=1,
        capsize=2,
        label="Simulación (error $\\sqrt{N}$)",
    )

    if str(config["source"]["kind"]).lower() == "cosmic":
        n = float(config["source"]["cos_power"])
        theta_deg = np.linspace(0.0, 90.0, 400)
        theta_rad = np.radians(theta_deg)
        pdf_rad = (n + 1.0) * np.cos(theta_rad) ** n * np.sin(theta_rad)
        pdf_deg = pdf_rad * np.pi / 180.0
        ax.plot(theta_deg, pdf_deg, color="black", lw=2, label=f"Teoría $\\cos^{{{n:g}}}\\theta\\sin\\theta$")

    ax.set_xlabel("Ángulo cenital θ [grados]")
    ax.set_ylabel("Densidad de probabilidad [grados$^{-1}$]")
    ax.set_title("Distribución angular de los muones")
    ax.grid(alpha=0.3)
    ax.legend()
    _save_figure(fig, path)


def plot_energy_vs_pe(events: list[Event], path: Path) -> None:
    """Relación entre energía depositada y señal del SiPM."""

    selected = [event for event in events if event.n_hits > 0 and event.total_n_fired > 0]
    if not selected:
        return

    x_values = [event.total_edep_mev for event in selected]
    y_values = [event.total_n_fired for event in selected]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(x_values, y_values, s=10, alpha=0.3, color="tab:purple")
    ax.set_xlabel("Energía depositada [MeV]")
    ax.set_ylabel("Celdas disparadas (p.e.)")
    ax.set_title("Energía depositada vs señal del SiPM")
    ax.grid(alpha=0.3)
    _save_figure(fig, path)


def plot_tracking_resolution(events: list[Event], path: Path) -> None:
    """Distribución del error angular de reconstrucción de trazas."""

    errors = [e.angular_error_deg for e in events if not np.isnan(e.angular_error_deg)]
    if not errors:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(errors, bins=40, histtype="stepfilled", alpha=0.75, color="teal", label="Trazas")
    mean_val = float(np.mean(errors))
    std_val = float(np.std(errors))
    ax.axvline(mean_val, color="darkred", linestyle="--", linewidth=1.5,
               label=f"Media: {mean_val:.2f}° (RMS: {std_val:.2f}°)")
    ax.set_xlabel("Error angular 3D $\\Delta\\psi$ [grados]")
    ax.set_ylabel("Trazas reconstruidas")
    ax.set_title("Resolución angular del detector")
    ax.grid(alpha=0.3)
    ax.legend()
    _save_figure(fig, path)


def plot_all(result: dict[str, Any], plot_dir: str | Path) -> None:
    """Genera todas las figuras de diagnóstico."""

    output = Path(plot_dir)
    output.mkdir(parents=True, exist_ok=True)

    plot_geometry(result["boxes"], output / "geometry_3d.png")
    plot_edep(result["events"], output / "edep_spectrum.png")
    plot_pe(result["events"], output / "pe_spectrum.png")
    plot_hit_map(result["hits"], result["boxes"], output / "hit_map.png")
    plot_theta(result["events"], result["config"], output / "theta_distribution.png")
    plot_energy_vs_pe(result["events"], output / "energy_vs_pe.png")
    plot_tracking_resolution(result["events"], output / "angular_resolution.png")
