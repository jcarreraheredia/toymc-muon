"""Interfaz de línea de comandos de muontoy (versión geometría simple)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from .config import load_config, resolve_output_dir
from .output import save_run
from .scan import run_scan
from .simulate import simulate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="muontoy",
        description="Simulación Monte Carlo de muones en centelladores con SiPM (6 geometrías).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Ejecutar una simulación.")
    run_parser.add_argument("--config", default="configs/default.yaml", help="Archivo YAML de configuración.")
    run_parser.add_argument("--events", type=int, default=None, help="Sobrescribe run.n_events del YAML.")
    run_parser.add_argument("--seed", type=int, default=None, help="Sobrescribe run.seed del YAML.")
    run_parser.add_argument("--out", default=None, help="Carpeta de salida; sobrescribe run.output_dir.")
    run_parser.add_argument("--no-plots", action="store_true", help="No generar las figuras de diagnóstico.")
    run_parser.add_argument("--noise", dest="noise_enabled", action="store_true", default=None, help="Activa el ruido del SiPM.")
    run_parser.add_argument("--no-noise", dest="noise_enabled", action="store_false", default=None, help="Desactiva el ruido del SiPM.")
    run_parser.add_argument("--threshold-pe", type=float, default=None, help="Sobrescribe trigger.threshold_pe.")
    run_parser.add_argument("--min-layers", type=int, default=None, help="Sobrescribe trigger.min_layers.")
    run_parser.add_argument("--window-ns", type=float, default=None, help="Sobrescribe trigger.window_ns.")
    run_parser.add_argument("--lead-shield", dest="lead_shield_enabled", action="store_true", default=None, help="Activa placa de plomo.")
    run_parser.add_argument("--no-lead-shield", dest="lead_shield_enabled", action="store_false", default=None, help="Desactiva placa de plomo.")
    run_parser.add_argument("--lead-thickness", type=float, default=None, help="Grosor de la placa de plomo en cm.")
    run_parser.add_argument("--landau", dest="use_landau", action="store_true", default=False, help="Usa pérdida de energía Landau.")
    run_parser.add_argument("--energy-loss-model", choices=["constant", "gaussian", "landau"], default=None, help="Modelo dE/dx.")

    scan_parser = subparsers.add_parser("scan", help="Barrer un parámetro y comparar eficiencia, tasa y resolución.")
    scan_parser.add_argument("--config", default="configs/default.yaml", help="Archivo YAML de configuración.")
    scan_parser.add_argument("--param", required=True, help="Parámetro (pitch_cm, count, width_cm, radius_cm, thickness_cm, layer_gap, threshold_pe, cos_power).")
    scan_parser.add_argument("--values", required=True, help="Valores separados por coma.")
    scan_parser.add_argument("--events", type=int, default=2000, help="Número de eventos por punto.")
    scan_parser.add_argument("--seed", type=int, default=12345, help="Semilla fija.")
    scan_parser.add_argument("--out", default="results/scan", help="Carpeta de salida.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "scan":
        config = load_config(Path(args.config))
        values = [float(v.strip()) for v in args.values.split(",") if v.strip()]
        out_dir = Path(args.out)

        print(f"\nIniciando barrido de '{args.param}' con {len(values)} puntos ({args.events} eventos/punto)...")
        scan_data = run_scan(config, param_name=args.param, values=values, n_events=args.events, seed=args.seed, output_dir=out_dir)

        print(f"\nResultados del barrido: {args.param}")
        print("-" * 75)
        print(f"{'Valor':<10} {'Triggers':<12} {'Efic. Global':<18} {'Tasa [Hz]':<20} {'Res. Angular':<12}")
        print("-" * 75)
        for r in scan_data["results"]:
            val_str = f"{r['param_value']:g}"
            trig_str = f"{r['n_triggered']} / {args.events}"
            eff = r["overall_efficiency"]
            eff_err = r["overall_efficiency_err"]
            eff_str = f"{eff:.1%} ± {eff_err:.1%}" if eff is not None else "n/a"
            rate = r["weighted_rate_hz"]
            rate_err = r["rate_uncertainty_hz"]
            rate_str = f"{rate:.3f} ± {rate_err:.3f} Hz" if rate is not None else "n/a"
            res = r["mean_angular_resolution_deg"]
            res_str = f"{res:.2f}°" if res is not None else "n/a"
            print(f"{val_str:<10} {trig_str:<12} {eff_str:<18} {rate_str:<20} {res_str:<12}")
        print("-" * 75)
        print(f"Reporte y gráfica guardados en: {out_dir}\n")
        return 0

    if args.command != "run":
        parser.error(f"Comando desconocido: {args.command}")

    config = load_config(Path(args.config))
    output_dir = resolve_output_dir(config, args.out)

    if args.noise_enabled is not None:
        config["sipm"]["noise_enabled"] = bool(args.noise_enabled)
    if args.threshold_pe is not None:
        config["trigger"]["threshold_pe"] = float(args.threshold_pe)
    if args.min_layers is not None:
        config["trigger"]["min_layers"] = int(args.min_layers)
    if args.window_ns is not None:
        config["trigger"]["window_ns"] = float(args.window_ns)
    if args.lead_shield_enabled is not None:
        config.setdefault("lead_shield", {})["enabled"] = bool(args.lead_shield_enabled)
    if args.lead_thickness is not None:
        config.setdefault("lead_shield", {})["thickness_cm"] = float(args.lead_thickness)
    if args.energy_loss_model is not None:
        config.setdefault("energy_loss", {})["model"] = str(args.energy_loss_model)
    elif args.use_landau:
        config.setdefault("energy_loss", {})["model"] = "landau"

    result = simulate(config, n_events=args.events, seed=args.seed, show_progress=True)
    save_run(result, output_dir, make_plots=not args.no_plots)

    summary = result["summary"]
    efficiency = summary["trigger_efficiency"]
    eff_err = summary.get("trigger_efficiency_uncertainty")
    overall_eff = summary.get("overall_efficiency")
    overall_eff_err = summary.get("overall_efficiency_uncertainty")
    rate = summary.get("weighted_rate_hz")
    rate_err = summary.get("rate_uncertainty_hz")

    eff_text = f"{efficiency:.1%} ± {eff_err:.1%}" if (efficiency is not None and eff_err is not None) else (f"{efficiency:.1%}" if efficiency is not None else "n/a")
    overall_text = f"{overall_eff:.1%} ± {overall_eff_err:.1%}" if (overall_eff is not None and overall_eff_err is not None) else (f"{overall_eff:.1%}" if overall_eff is not None else "n/a")
    rate_text = f"{rate:.3f} ± {rate_err:.3f} Hz" if (rate is not None and rate_err is not None) else (f"{rate:.3f} Hz" if rate is not None else "n/a")

    print()
    print("Resumen de la simulación")
    print("------------------------")
    print(f"Geometría:                      {summary['geometry_kind']}")
    print(f"Volumen de plástico:            {summary['scintillator_volume_cm3']:.1f} cm³")
    print(f"Centelladores / SiPM:           {summary['n_boxes']} / {summary['n_sipm']}")
    print(f"Ruido del SiPM:                 {'ACTIVADO' if config['sipm'].get('noise_enabled', True) else 'DESACTIVADO'}")
    print(f"Placa de Plomo:                 {'ACTIVADA' if summary['lead_shield_enabled'] else 'DESACTIVADA'}")
    print(f"Pérdida de Energía (dE/dx):     {summary['energy_loss']['model'].upper()}")
    print(f"Eventos simulados:              {summary['n_events']}")
    print(f"Eventos que cruzan todas:       {summary['n_cross_all_layers']}")
    print(f"Eventos con trigger:            {summary['n_triggered']}")
    if summary.get("n_stopped_in_lead", 0) > 0:
        print(f"Muones detenidos en plomo:      {summary['n_stopped_in_lead']}")
    print(f"Eficiencia global:              {overall_text}")
    print(f"Eficiencia de trigger:          {eff_text}")
    if rate is not None:
        print(f"Tasa estimada de trigger:       {rate_text}")
    if summary.get("n_tracks_reconstructed", 0) > 0:
        res_deg = summary.get("mean_angular_resolution_deg")
        res_str = f"{res_deg:.2f}°" if res_deg is not None else "n/a"
        print(f"Trazas reconstruidas:           {summary['n_tracks_reconstructed']} (resolución angular media: {res_str})")
    print(f"Resultados en:                  {output_dir}")
    return 0
