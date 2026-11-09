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

        # Aplicamos la modificación según el nombre del parámetro
        p = param_name.lower().strip()
        if p in ("pitch_cm", "pitch"):
            for layer in cfg["detector"]["layers"]:
                if layer.get("kind") == "bars":
                    layer["pitch_cm"] = float(val)
        elif p in ("count", "n_bars"):
            for layer in cfg["detector"]["layers"]:
                if layer.get("kind") == "bars":
                    layer["count"] = int(val)
        elif p in ("width_cm", "width"):
            for layer in cfg["detector"]["layers"]:
                if layer.get("kind") == "bars":
                    layer["width_cm"] = float(val)
        elif p in ("thickness_cm", "thickness"):
            for layer in cfg["detector"]["layers"]:
                layer["thickness_cm"] = float(val)
        elif p in ("layer_gap", "gap", "z_spacing"):
            gap = float(val)
            for i, layer in enumerate(cfg["detector"]["layers"]):
                layer["z_cm"] = float(i * gap)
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


def plot_scan(scan_data: dict[str, Any], save_path: Path) -> None:
    """Genera gráfica del barrido de parámetros con barras de error."""

    param_name = scan_data["param_name"]
    res = scan_data["results"]
    x = [r["param_value"] for r in res]

    rates = [r["weighted_rate_hz"] for r in res]
    has_rates = all(r is not None for r in rates)
    rate_errs = [r["rate_uncertainty_hz"] or 0.0 for r in res]

    effs = [r["overall_efficiency"] * 100.0 for r in res]
    eff_errs = [(r["overall_efficiency_err"] or 0.0) * 100.0 for r in res]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.8))

    color1 = "tab:blue"
    ax1.set_xlabel(f"Parámetro: {param_name}", fontsize=11)
    ax1.set_ylabel("Eficiencia global [%]", color=color1, fontsize=11)
    ax1.errorbar(x, effs, yerr=eff_errs, fmt="o-", color=color1, capsize=3, lw=1.5, label="Eficiencia global")
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.grid(alpha=0.3)

    if has_rates:
        ax2 = ax1.twinx()
        color2 = "tab:red"
        ax2.set_ylabel("Tasa de trigger [Hz]", color=color2, fontsize=11)
        ax2.errorbar(x, rates, yerr=rate_errs, fmt="s--", color=color2, capsize=3, lw=1.5, label="Tasa [Hz]")
        ax2.tick_params(axis="y", labelcolor=color2)

    plt.title(f"Barrido de parámetro: {param_name}", fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
