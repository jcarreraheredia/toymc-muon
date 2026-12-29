"""Script interactivo de análisis para inspeccionar corridas de muontoy.

Uso:
    python scripts/analyze_run.py --dir results/presentacion
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Analizar resultados de una corrida de muontoy.")
    parser.add_argument("--dir", default="results/default", help="Ruta de la carpeta de salida (con summary.json y events.npz).")
    args = parser.parse_args()

    run_path = Path(args.dir)
    summary_file = run_path / "summary.json"
    events_file = run_path / "events.npz"

    if not summary_file.exists() or not events_file.exists():
        print(f"Error: No se encontraron los archivos requeridos en '{run_path}'.")
        print("Asegúrate de que la carpeta contenga 'summary.json' y 'events.npz'.")
        return 1

    with open(summary_file, "r", encoding="utf-8") as f:
        summary = json.load(f)

    print("\n" + "=" * 65)
    print(f" ANÁLISIS DE CORRIDA: {run_path.resolve().name}")
    print("=" * 65)
    print(f"Eventos totales:             {summary.get('n_events')}")
    print(f"Fuente:                      {summary.get('source_kind')}")
    print(f"Modelo de pérdida dE/dx:     {summary.get('energy_loss', {}).get('model', 'constant')}")
    print(f"Muones que cruzan todas:     {summary.get('n_cross_all_layers')}")
    print(f"Eventos con trigger:         {summary.get('n_triggered')}")

    eff = summary.get("overall_efficiency")
    eff_err = summary.get("overall_efficiency_uncertainty")
    if eff is not None:
        print(f"Eficiencia global:           {eff:.2%} ± {eff_err:.2%}")

    rate = summary.get("weighted_rate_hz")
    rate_err = summary.get("rate_uncertainty_hz")
    if rate is not None:
        print(f"Tasa física estimada:        {rate:.3f} ± {rate_err:.3f} Hz")

    if summary.get("n_tracks_reconstructed"):
        print(f"Trazas 3D reconstruidas:     {summary['n_tracks_reconstructed']}")
        print(f"Resolución angular media:    {summary.get('mean_angular_resolution_deg', 0):.2f}°")

    # Cargar arreglos de eventos
    with np.load(events_file, allow_pickle=False) as data:
        print("\nArreglos disponibles en events.npz:")
        print("  " + ", ".join(data.files))

        if "event_total_edep_mev" in data:
            edeps = data["event_total_edep_mev"]
            nonzero = edeps[edeps > 0]
            if len(nonzero) > 0:
                print("\nDistribución de Energía Depositada Total [MeV]:")
                print(f"  Media:     {np.mean(nonzero):.2f} MeV")
                print(f"  Mediana:   {np.median(nonzero):.2f} MeV")
                print(f"  Desv. Est: {np.std(nonzero):.2f} MeV")
                print(f"  Percentil [10, 50, 90]: {np.percentile(nonzero, [10, 50, 90]).round(2)}")

        if "event_total_n_fired" in data:
            fired = data["event_total_n_fired"]
            nonzero_fired = fired[fired > 0]
            if len(nonzero_fired) > 0:
                print("\nDistribución de Celdas Disparadas (p.e.):")
                print(f"  Media:     {np.mean(nonzero_fired):.1f} p.e.")
                print(f"  Mediana:   {np.median(nonzero_fired):.1f} p.e.")
                print(f"  Percentil [10, 50, 90]: {np.percentile(nonzero_fired, [10, 50, 90]).round(1)}")

    if "event_angular_error_deg" in data:
        errs = data["event_angular_error_deg"]
        valid_errs = errs[np.isfinite(errs)]
        if len(valid_errs) > 0:
            print("\nDistribución de Error de Reconstrucción de Trazas [grados]:")
            print(f"  Media:     {np.mean(valid_errs):.2f}°")
            print(f"  RMS:       {np.std(valid_errs):.2f}°")
            print(f"  Percentil 68%: {np.percentile(valid_errs, 68):.2f}°")

    print("\n" + "=" * 65 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
