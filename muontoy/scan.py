"""Barridos automáticos de parámetros de geometría y simulación."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .simulate import simulate


def run_scan(
    base_config: dict[str, Any],
    param_name: str,
    values: list[float],
    n_events: int = 2000,
    seed: int = 12345,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Ejecuta una serie de simulaciones variando un parámetro sistemáticamente."""

    results: list[dict[str, Any]] = []

    for val in values:
        cfg = copy.deepcopy(base_config)
        cfg["run"]["n_events"] = n_events
        cfg["run"]["seed"] = seed

        p = param_name.lower().strip()
        if p in ("pitch_cm", "pitch"):
            for layer in cfg["detector"]["layers"]:
                kind = str(layer.get("kind", "bars")).lower()
                if kind in ("bars", "triangular_bars", "tubes"):
                    if str(layer.get("axis", "x")).lower() == "z":
                        layer["pitch_cm"] = [float(val), float(val)]
                    else:
                        layer["pitch_cm"] = float(val)
                elif kind in ("tiles", "pyramids"):
                    layer["pitch_cm"] = [float(val), float(val)]
                elif kind == "hexagons":
                    layer["gap_cm"] = max(float(val), 0.0)
        elif p in ("count", "n_bars"):
            for layer in cfg["detector"]["layers"]:
                kind = str(layer.get("kind", "bars")).lower()
                if kind in ("bars", "triangular_bars", "tubes") and str(layer.get("axis", "x")).lower() != "z":
                    layer["count"] = int(val)
                elif kind in ("tiles", "pyramids", "hexagons") or str(layer.get("axis", "x")).lower() == "z":
                    n = max(int(val), 1)
                    layer["grid"] = [n, n]
        elif p in ("width_cm", "width"):
            for layer in cfg["detector"]["layers"]:
                kind = str(layer.get("kind", "bars")).lower()
                if kind in ("bars", "triangular_bars"):
                    layer["width_cm"] = float(val)
                elif kind == "tiles":
                    layer["tile_size_cm"] = [float(val), float(val)]
                elif kind == "pyramids":
                    layer["base_cm"] = float(val)
                elif kind in ("tubes", "hexagons"):
                    layer["radius_cm"] = float(val) / 2.0
        elif p in ("radius_cm", "radius"):
            for layer in cfg["detector"]["layers"]:
                kind = str(layer.get("kind", "bars")).lower()
                if kind in ("tubes", "hexagons"):
                    layer["radius_cm"] = float(val)
        elif p in ("thickness_cm", "thickness"):
            for layer in cfg["detector"]["layers"]:
                layer["thickness_cm"] = float(val)
                if str(layer.get("kind", "")).lower() == "pyramids":
                    layer["height_cm"] = float(val)
        elif p in ("layer_gap", "gap", "z_spacing"):
            gap = float(val)
            layers = cfg["detector"]["layers"]
            for i, layer in enumerate(layers):
                layer["z_cm"] = float(i * gap)
            if len(layers) >= 3:
                cfg.setdefault("lead_shield", {})["z_cm"] = float(0.5 * (layers[1]["z_cm"] + layers[2]["z_cm"]))
        elif p in ("threshold_pe", "threshold"):
            cfg["trigger"]["threshold_pe"] = float(val)
        elif p in ("min_layers",):
            cfg["trigger"]["min_layers"] = int(val)
        elif p in ("cos_power", "n"):
            cfg["source"]["cos_power"] = float(val)
        else:
            raise ValueError(f"Parámetro de barrido desconocido: {param_name!r}")

        sim_res = simulate(cfg, n_events=n_events, seed=seed, show_progress=False)
        summary = sim_res["summary"]

        results.append({
            "param_value": val,
            "n_triggered": summary["n_triggered"],
            "n_cross_all": summary["n_cross_all_layers"],
            "overall_efficiency": summary["overall_efficiency"],
            "overall_efficiency_err": summary.get("overall_efficiency_uncertainty", 0.0),
            "trigger_efficiency": summary["trigger_efficiency"],
            "trigger_efficiency_err": summary.get("trigger_efficiency_uncertainty", 0.0),
            "weighted_rate_hz": summary["weighted_rate_hz"],
            "rate_uncertainty_hz": summary.get("rate_uncertainty_hz", 0.0),
            "mean_angular_resolution_deg": summary.get("mean_angular_resolution_deg"),
            "n_tracks_reconstructed": summary.get("n_tracks_reconstructed", 0),
            "scintillator_volume_cm3": summary.get("scintillator_volume_cm3", 0.0),
        })

    scan_data = {
        "param_name": param_name,
        "values": values,
        "n_events": n_events,
        "seed": seed,
        "results": results,
    }

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / f"scan_{param_name}.json", "w", encoding="utf-8") as f:
            json.dump(scan_data, f, indent=2, ensure_ascii=False)

        plot_scan(scan_data, out_path / f"scan_{param_name}.png")

    return scan_data


def plot_scan(scan_data: dict[str, Any], path: Path) -> None:
    """Grafica la eficiencia/tasa y resolución angular frente al parámetro barrido."""

    values = np.array(scan_data["values"], dtype=float)
    results = scan_data["results"]
    rates = np.array([r["weighted_rate_hz"] if r["weighted_rate_hz"] is not None else np.nan for r in results], dtype=float)
    rate_errs = np.array([r["rate_uncertainty_hz"] if r["rate_uncertainty_hz"] is not None else 0.0 for r in results], dtype=float)
    res_deg = np.array([r["mean_angular_resolution_deg"] if r["mean_angular_resolution_deg"] is not None else np.nan for r in results], dtype=float)
    param = scan_data["param_name"]

    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    color_rate = "#1A365D"
    color_res = "#D97706"

    if not np.all(np.isnan(rates)):
        ax1.errorbar(values, rates, yerr=rate_errs, marker="o", color=color_rate, capsize=4, label="Tasa [Hz]")
        ax1.set_ylabel("Tasa estimada de trigger [Hz]", color=color_rate)
        ax1.tick_params(axis="y", labelcolor=color_rate)
    ax1.set_xlabel(param)
    ax1.grid(True, linestyle="--", alpha=0.4)

    if not np.all(np.isnan(res_deg)):
        ax2 = ax1.twinx()
        ax2.plot(values, res_deg, marker="s", linestyle="--", color=color_res, label="Resolución [°]")
        ax2.set_ylabel("Error angular medio [°]", color=color_res)
        ax2.tick_params(axis="y", labelcolor=color_res)

    ax1.set_title(f"Barrido de '{param}'")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
