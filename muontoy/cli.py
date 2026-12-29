"""Interfaz de línea de comandos de muontoy."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# En Windows la consola puede usar una codificación distinta a UTF-8.
# Esto evita que los acentos se vean como caracteres raros al imprimir.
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
        description="Simulación Monte Carlo de muones en centelladores con SiPM.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Ejecutar una simulación.")
    run_parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Archivo YAML de configuración (por defecto: configs/default.yaml).",
    )
    run_parser.add_argument(
        "--events",
        type=int,
        default=None,
        help="Sobrescribe run.n_events del YAML.",
    )
    run_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sobrescribe run.seed del YAML.",
    )
    run_parser.add_argument(
        "--out",
        default=None,
        help="Carpeta de salida; sobrescribe run.output_dir.",
    )
    run_parser.add_argument(
        "--no-plots",
        action="store_true",
        help="No generar las figuras de diagnóstico.",
    )
    run_parser.add_argument(
        "--noise",
        dest="noise_enabled",
        action="store_true",
        default=None,
        help="Activa el ruido estocástico del SiPM (DCR, crosstalk, afterpulsing).",
    )
    run_parser.add_argument(
        "--no-noise",
        dest="noise_enabled",
        action="store_false",
        default=None,
        help="Desactiva el ruido del SiPM (modo ideal sin ruido).",
    )
    run_parser.add_argument(
        "--threshold-pe",
        type=float,
        default=None,
        help="Sobrescribe trigger.threshold_pe del YAML (umbral en p.e.).",
    )
    run_parser.add_argument(
        "--min-layers",
        type=int,
        default=None,
        help="Sobrescribe trigger.min_layers del YAML (capas mínimas requeridas).",
    )
    run_parser.add_argument(
        "--window-ns",
        type=float,
        default=None,
        help="Sobrescribe trigger.window_ns del YAML (ventana de coincidencia en ns).",
    )
    run_parser.add_argument(
        "--env-noise",
        dest="env_noise_enabled",
        action="store_true",
        default=None,
        help="Activa la radiación ambiental natural (gammas volcánicos).",
    )
    run_parser.add_argument(
        "--no-env-noise",
        dest="env_noise_enabled",
        action="store_false",
        default=None,
        help="Desactiva la radiación ambiental natural.",
    )
    run_parser.add_argument(
        "--rock-type",
        default=None,
        help="Tipo de roca / entorno volcánico (cotopaxi, antisana, basalt, fumarole_radon).",
    )
    run_parser.add_argument(
        "--lead-shield",
        dest="lead_shield_enabled",
        action="store_true",
        default=None,
        help="Activa la placa de plomo protectora entre capas.",
    )
    run_parser.add_argument(
        "--no-lead-shield",
        dest="lead_shield_enabled",
        action="store_false",
        default=None,
        help="Desactiva la placa de plomo protectora.",
    )
    run_parser.add_argument(
        "--lead-thickness",
        type=float,
        default=None,
        help="Grosor de la placa de plomo en cm (ej. 2.0).",
    )
    run_parser.add_argument(
        "--ml-filter",
        dest="ml_filter_enabled",
        action="store_true",
        default=None,
        help="Activa el modelo de Deep Learning para supresión de fondo.",
    )
    run_parser.add_argument(
        "--no-ml-filter",
        dest="ml_filter_enabled",
        action="store_false",
        default=None,
        help="Desactiva el filtro de Deep Learning.",
    )
    run_parser.add_argument(
        "--ml-threshold",
        type=float,
        default=None,
        help="Umbral de probabilidad P(muon) para aceptar el evento (por defecto 0.50).",
    )
    run_parser.add_argument(
        "--volcano-mode",
        dest="volcano_mode_enabled",
        action="store_true",
        default=None,
        help="Activa el modo de muografía en la base del volcán (theta ~ 80°-90°).",
    )
    run_parser.add_argument(
        "--no-volcano-mode",
        dest="volcano_mode_enabled",
        action="store_false",
        default=None,
        help="Desactiva el modo de muografía volcánica.",
    )
    run_parser.add_argument(
        "--tilt-deg",
        type=float,
        default=None,
        help="Inclinación topográfica del telescopio en grados (+5° a +15°).",
    )
    run_parser.add_argument(
        "--rock-path-m",
        type=float,
        default=None,
        help="Espesor de roca atravesado en metros (ej. 800 o 2500).",
    )
    run_parser.add_argument(
        "--tof-filter",
        dest="tof_filter_enabled",
        action="store_true",
        default=None,
        help="Activa el filtro de Tiempo de Vuelo (ToF) con SiPM Fast Output.",
    )
    run_parser.add_argument(
        "--no-tof-filter",
        dest="tof_filter_enabled",
        action="store_false",
        default=None,
        help="Desactiva el filtro de Tiempo de Vuelo (ToF).",
    )
    run_parser.add_argument(
        "--fast-output-ps",
        type=float,
        default=None,
        help="Resolución temporal del Fast Output en picosegundos (por defecto 300 ps).",
    )
    run_parser.add_argument(
        "--landau",
        dest="use_landau",
        action="store_true",
        default=False,
        help="Activa el modelo de pérdida de energía de Landau (fluctuaciones asimétricas y cola delta).",
    )
    run_parser.add_argument(
        "--energy-loss-model",
        choices=["constant", "gaussian", "landau"],
        default=None,
        help="Modelo de pérdida de energía: constant, gaussian o landau.",
    )
    run_parser.add_argument(
        "--altitude-m",
        type=float,
        default=None,
        help="Altitud de la estación sobre el nivel del mar [m] (0 a 6000; ej. Quito 2850, Cotopaxi 4500).",
    )

    scan_parser = subparsers.add_parser(
        "scan", help="Barrer un parámetro y comparar eficiencia y tasa."
    )
    scan_parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Archivo YAML de configuración (por defecto: configs/default.yaml).",
    )
    scan_parser.add_argument(
        "--param",
        required=True,
        help="Parámetro a variar (pitch_cm, count, width_cm, layer_gap, threshold_pe, cos_power).",
    )
    scan_parser.add_argument(
        "--values",
        required=True,
        help="Valores separados por coma (ej. '5.0,5.2,5.5,6.0').",
    )
    scan_parser.add_argument(
        "--events",
        type=int,
        default=2000,
        help="Número de eventos por punto del barrido.",
    )
    scan_parser.add_argument(
        "--seed",
        type=int,
        default=12345,
        help="Semilla fija para la comparación.",
    )
    scan_parser.add_argument(
        "--out",
        default="results/scan",
        help="Carpeta de salida para el reporte y gráfica.",
    )

    dataset_parser = subparsers.add_parser(
        "dataset", help="Generar dataset multiclase etiquetado (16 features) para ML volcánico."
    )
    dataset_parser.add_argument(
        "--config",
        default="configs/volcano_cotopaxi_ml.yaml",
        help="Archivo YAML de configuración volcánica.",
    )
    dataset_parser.add_argument(
        "--events",
        type=int,
        default=45000,
        help="Total de eventos etiquetados (70%% train / 15%% val / 15%% test).",
    )
    dataset_parser.add_argument(
        "--signal-fraction",
        type=float,
        default=0.45,
        help="Fracción de eventos de señal volcánica (por defecto 0.45).",
    )
    dataset_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla maestra reproducible.",
    )
    dataset_parser.add_argument(
        "--out",
        default="datasets/volcano_ml_45k",
        help="Carpeta de salida para dataset.npz, metadata.json y sample_preview.csv.",
    )
    dataset_parser.add_argument(
        "--all-geometries",
        action="store_true",
        help="Generar dataset unificado con las 6 geometrías de centelladores.",
    )
    dataset_parser.add_argument(
        "--events-per-geometry",
        type=int,
        default=10000,
        help="Eventos por geometría cuando se usa --all-geometries (por defecto 10000).",
    )

    train_parser = subparsers.add_parser(
        "train-ml", help="Entrenar MuonResidualDNN (PyTorch) y comparar contra GBDT y cortes clásicos."
    )
    train_parser.add_argument("--dataset", default="datasets/volcano_ml_45k")
    train_parser.add_argument("--out", default="models")
    train_parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    train_parser.add_argument("--epochs", type=int, default=40)
    train_parser.add_argument("--batch-size", type=int, default=256)
    train_parser.add_argument("--lr", type=float, default=1.5e-3)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--cv", action="store_true", help="Ejecutar validación cruzada estratificada (3 folds).")
    train_parser.add_argument("--logo", action="store_true", help="Ejecutar validación Leave-One-Geometry-Out.")

    invert_parser = subparsers.add_parser(
        "invert", help="Ejecutar inversión tomográfica 2D regularizada de densidad volcánica."
    )
    invert_parser.add_argument("--volcano", default="cotopaxi", choices=["cotopaxi", "antisana"])
    invert_parser.add_argument("--months", type=float, default=6.0)
    invert_parser.add_argument("--panels", type=int, default=2)
    invert_parser.add_argument("--altitude-m", type=float, default=4500.0)
    invert_parser.add_argument(
        "--filter-mode",
        default="residual_dnn",
        choices=["residual_dnn", "gbdt", "classical_cuts", "none"],
    )
    invert_parser.add_argument("--smoothing", type=float, default=1.5)
    invert_parser.add_argument("--gravimetry", action="store_true")
    invert_parser.add_argument("--seed", type=int, default=42)
    invert_parser.add_argument("--out", default="results/inversion_demo")

    rob_parser = subparsers.add_parser(
        "robustness", help="Evaluar robustez en campo (domain shift) del modelo PyTorch congelado."
    )
    rob_parser.add_argument("--model", default="models/muon_dnn_volcano.pt")
    rob_parser.add_argument("--config", default="configs/volcano_cotopaxi_ml.yaml")
    rob_parser.add_argument("--events", type=int, default=800)
    rob_parser.add_argument("--seed", type=int, default=123)
    rob_parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    rob_parser.add_argument("--quick", action="store_true", help="Evaluar solo los 4 escenarios principales.")
    rob_parser.add_argument("--out", default="models/ml_robustness_report.json")

    cost_parser = subparsers.add_parser(
        "cost-compare", help="Comparar costo BOM verificable vs. rendimiento de las 6 geometrias."
    )
    cost_parser.add_argument(
        "--profile",
        default="verifiable_only",
        choices=["verifiable_only", "academic_field_estimate", "retail_ej200_direct"],
    )
    cost_parser.add_argument("--events", type=int, default=500)
    cost_parser.add_argument("--seed", type=int, default=12345)
    cost_parser.add_argument("--include-lead", action="store_true")
    cost_parser.add_argument("--daq-usd-per-ch", type=float, default=None)
    cost_parser.add_argument("--out", default="results/cost_comparison.json")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "cost-compare":
        import json

        from .economics import compare_geometries_cost_performance, get_profile_assumptions

        assumptions = get_profile_assumptions(str(args.profile))
        if args.daq_usd_per_ch is not None:
            assumptions.daq_usd_per_ch = max(0.0, float(args.daq_usd_per_ch))
        comp = compare_geometries_cost_performance(
            assumptions=assumptions,
            n_events=int(args.events),
            seed=int(args.seed),
            include_lead=bool(args.include_lead),
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\nComparador Costo vs. Rendimiento ({args.profile}, {args.events} evt/geom) -> {out_path}")
        print("-" * 102)
        print(
            f"{'Geometria':<17} {'SiPM':>5} {'Masa[kg]':>8} {'Verif[$]':>9} "
            f"{'RFQ[$]':>8} {'Total[$]':>9} {'Ef.Glob':>8} {'ResAng':>7} {'DNN AUC':>8} {'Pareto':>7}"
        )
        print("-" * 102)
        for r in comp["rows"]:
            ang = f"{r['mean_angular_resolution_deg']:.2f}d" if r["mean_angular_resolution_deg"] is not None else "n/a"
            auc = f"{r['dnn_roc_auc']:.4f}" if r["dnn_roc_auc"] is not None else "n/a"
            par = "ML" if r["pareto_ml"] else ("Ang" if r["pareto_angular"] else "-")
            print(
                f"{r['geometry']:<17} {r['n_sipm']:>5d} {r['scint_mass_kg']:>8.2f} "
                f"{r['verifiable_cost_usd']:>9.2f} {r['configurable_rfq_cost_usd']:>8.2f} "
                f"{r['total_cost_usd']:>9.2f} {r['overall_efficiency']:>8.3f} {ang:>7} {auc:>8} {par:>7}"
            )
        print("-" * 102)
        return 0

    if args.command == "robustness":
        from .robustness import (
            DEFAULT_FIELD_SCENARIOS,
            QUICK_SCENARIO_KEYS,
            evaluate_model_under_domain_shift,
        )

        scenarios = (
            [s for s in DEFAULT_FIELD_SCENARIOS if s["key"] in QUICK_SCENARIO_KEYS]
            if args.quick
            else DEFAULT_FIELD_SCENARIOS
        )
        base_cfg = load_config(Path(args.config))
        rep = evaluate_model_under_domain_shift(
            model_path=args.model,
            base_config=base_cfg,
            scenarios=scenarios,
            n_events_per_scenario=int(args.events),
            seed=int(args.seed),
            device=args.device,
            output_path=args.out,
        )
        rs = rep["robustness_summary"]
        print(
            f"Robustez en campo completada -> {args.out} ({rep['elapsed_seconds']} s)\n"
            f"  Nominal AUC:    {rs['nominal_auc']:.4f}\n"
            f"  Peor escenario: {rs['worst_scenario_label']} (AUC={rs['worst_auc']:.4f}, caida={rs['max_auc_drop']:.4f})\n"
            f"  Diagnostico:    {rs['status']}"
        )
        return 0

    if args.command == "invert":
        import json
        import numpy as np

        from .tomography import invert_density_2d, simulate_muography_campaign
        from .volcano_model import ParametricVolcano3D

        model = (
            ParametricVolcano3D.antisana_3d()
            if args.volcano == "antisana"
            else ParametricVolcano3D.cotopaxi_3d()
        )
        campaign = simulate_muography_campaign(
            model,
            exposure_months=float(args.months),
            n_panels=int(args.panels),
            altitude_m=float(args.altitude_m),
            filter_mode=str(args.filter_mode),
            seed=int(args.seed),
        )
        inv = invert_density_2d(
            campaign,
            smoothing_lambda=float(args.smoothing),
            use_gravimetry=bool(args.gravimetry),
            seed=int(args.seed),
        )
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "inversion_summary.json").write_text(
            json.dumps(inv["metrics"], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        np.savez_compressed(
            out_dir / "inversion_maps.npz",
            elev_deg=inv["elev_deg"],
            azim_deg=inv["azim_deg"],
            rock_mask=inv["rock_mask"],
            true_density_g_cm3=inv["true_density_g_cm3"],
            raw_density_g_cm3=inv["raw_density_g_cm3"],
            inverted_density_g_cm3=inv["inverted_density_g_cm3"],
            anomaly_g_cm3=inv["anomaly_g_cm3"],
            posterior_sigma_g_cm3=inv["posterior_sigma_g_cm3"],
        )
        m = inv["metrics"]
        print(
            f"Inversión 2D completada -> {out_dir}\n"
            f"  RMSE crudo/invertido: {m['rmse_raw_g_cm3']:.3f} -> {m['rmse_inverted_g_cm3']:.3f} g/cm³\n"
            f"  Correlación r:        {m['pearson_r']:.3f}\n"
            f"  SNR conducto:         {m['conduit_snr_sigma']:.1f} sigma (detectado={m['conduit_detected']})"
        )
        return 0

    if args.command == "train-ml":
        from .ml import train_and_benchmark

        out = train_and_benchmark(
            args.dataset,
            output_dir=args.out,
            device=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            run_cv=bool(args.cv),
            run_logo=bool(args.logo),
        )
        rep = out["report"]
        print(f"Entrenamiento completado en {rep['device_used']} -> {out['checkpoint_path']}")
        for key in ("residual_dnn", "gbdt", "classical_cuts"):
            m = rep["models"][key]
            print(f"  {key:<16} ROC-AUC={m['roc_auc']:.4f}  F1={m['f1']:.4f}  Rech@95%%={m['bkg_rej_at_95_eff']:.2%}")
        return 0

    if args.command == "dataset":
        from .dataset import generate_ml_dataset, generate_multigeometry_dataset

        out_dir = Path(args.out)
        if args.all_geometries:
            print(f"\nGenerando dataset multi-geometría ({args.events_per_geometry} eventos x 6 formas) en {out_dir}...")
            bundle = generate_multigeometry_dataset(
                n_events_per_geometry=args.events_per_geometry,
                signal_fraction=args.signal_fraction,
                seed=args.seed,
                output_dir=out_dir,
                show_progress=True,
            )
        else:
            config = load_config(Path(args.config))
            print(f"\nGenerando dataset ML volcánico ({args.events} eventos) en {out_dir}...")
            bundle = generate_ml_dataset(
                config,
                n_events=args.events,
                signal_fraction=args.signal_fraction,
                seed=args.seed,
                output_dir=out_dir,
                show_progress=True,
            )
        meta = bundle["metadata"]
        print(f"Listo: train={meta['n_train']}, val={meta['n_val']}, test={meta['n_test']}")
        print(f"Subtipos: {meta['subtype_counts']}")
        return 0

    if args.command == "scan":
        config = load_config(Path(args.config))
        raw_vals = [v.strip() for v in args.values.split(",") if v.strip()]
        values = [float(v) for v in raw_vals]
        out_dir = Path(args.out)

        print(f"\nIniciando barrido de '{args.param}' con {len(values)} puntos ({args.events} eventos/punto)...")
        scan_data = run_scan(
            config,
            param_name=args.param,
            values=values,
            n_events=args.events,
            seed=args.seed,
            output_dir=out_dir,
        )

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

    config_path = Path(args.config)
    config = load_config(config_path)
    output_dir = resolve_output_dir(config, args.out)

    # Sobrescrituras opcionales desde la línea de comandos
    if args.noise_enabled is not None:
        config["sipm"]["noise_enabled"] = bool(args.noise_enabled)
    if args.threshold_pe is not None:
        config["trigger"]["threshold_pe"] = float(args.threshold_pe)
    if args.min_layers is not None:
        config["trigger"]["min_layers"] = int(args.min_layers)
    if args.window_ns is not None:
        config["trigger"]["window_ns"] = float(args.window_ns)
    if args.env_noise_enabled is not None:
        config.setdefault("environmental_background", {})["enabled"] = bool(args.env_noise_enabled)
    if args.rock_type is not None:
        config.setdefault("environmental_background", {})["environment"] = str(args.rock_type)
    if args.lead_shield_enabled is not None:
        config.setdefault("lead_shield", {})["enabled"] = bool(args.lead_shield_enabled)
    if args.lead_thickness is not None:
        config.setdefault("lead_shield", {})["thickness_cm"] = float(args.lead_thickness)
    if args.ml_filter_enabled is not None:
        config.setdefault("ml_filter", {})["enabled"] = bool(args.ml_filter_enabled)
    if args.ml_threshold is not None:
        config.setdefault("ml_filter", {})["threshold"] = float(args.ml_threshold)
    if args.volcano_mode_enabled is not None:
        config.setdefault("volcano_mode", {})["enabled"] = bool(args.volcano_mode_enabled)
    if args.tilt_deg is not None:
        config.setdefault("volcano_mode", {})["tilt_deg"] = float(args.tilt_deg)
    if args.rock_path_m is not None:
        config.setdefault("volcano_mode", {})["rock_path_m"] = float(args.rock_path_m)
    if args.tof_filter_enabled is not None:
        config.setdefault("volcano_mode", {})["tof_filter"] = bool(args.tof_filter_enabled)
    if args.fast_output_ps is not None:
        config.setdefault("volcano_mode", {})["fast_output_ps"] = float(args.fast_output_ps)
    if args.energy_loss_model is not None:
        config.setdefault("energy_loss", {})["model"] = str(args.energy_loss_model)
    elif args.use_landau:
        config.setdefault("energy_loss", {})["model"] = "landau"
    if args.altitude_m is not None:
        if not (0.0 <= float(args.altitude_m) <= 6000.0):
            raise ValueError("--altitude-m debe estar entre 0 y 6000 m.")
        config.setdefault("source", {})["altitude_m"] = float(args.altitude_m)

    result = simulate(
        config,
        n_events=args.events,
        seed=args.seed,
        show_progress=True,
    )
    save_run(result, output_dir, make_plots=not args.no_plots)

    summary = result["summary"]
    efficiency = summary["trigger_efficiency"]
    eff_err = summary.get("trigger_efficiency_uncertainty")
    overall_eff = summary.get("overall_efficiency")
    overall_eff_err = summary.get("overall_efficiency_uncertainty")

    if efficiency is not None:
        eff_err_str = f" ± {eff_err:.1%}" if eff_err is not None else ""
        efficiency_text = f"{efficiency:.1%}{eff_err_str}"
    else:
        efficiency_text = "n/a"

    if overall_eff is not None:
        overall_err_str = f" ± {overall_eff_err:.1%}" if overall_eff_err is not None else ""
        overall_text = f"{overall_eff:.1%}{overall_err_str}"
    else:
        overall_text = "n/a"

    rate = summary.get("weighted_rate_hz")
    rate_err = summary.get("rate_uncertainty_hz")
    if rate is not None:
        rate_err_str = f" ± {rate_err:.3f}" if rate_err is not None else ""
        rate_text = f"{rate:.3f}{rate_err_str} Hz"
    else:
        rate_text = "n/a"

    print()
    print("Resumen de la simulación")
    print("------------------------")
    noise_status = "ACTIVADO" if config["sipm"].get("noise_enabled", True) else "DESACTIVADO"
    trig_info = f"{config['trigger']['min_layers']} capas >= {config['trigger']['threshold_pe']} p.e. ({config['trigger']['window_ns']} ns)"
    
    env_cfg = config.get("environmental_background", {})
    env_status = f"ACTIVADO ({env_cfg.get('environment', 'cotopaxi').upper()})" if env_cfg.get("enabled", False) else "DESACTIVADO"
    lead_cfg = config.get("lead_shield", {})
    lead_status = f"ACTIVADA ({lead_cfg.get('thickness_cm', 2.0)} cm Pb @ z={lead_cfg.get('z_cm', 15.0)} cm)" if lead_cfg.get("enabled", False) else "DESACTIVADA"
    ml_cfg = config.get("ml_filter", {})
    ml_status = f"ACTIVADO ({ml_cfg.get('model_type', 'deep_learning')} >= {ml_cfg.get('threshold', 0.5):.2f})" if ml_cfg.get("enabled", False) else "DESACTIVADO"
    volcano_cfg = config.get("volcano_mode", {})
    volcano_status = f"ACTIVADO ({volcano_cfg.get('target', 'cotopaxi').upper()}, Tilt={volcano_cfg.get('tilt_deg', 10.0)}°, Roca={volcano_cfg.get('rock_path_m', 800.0):g}m)" if volcano_cfg.get("enabled", False) else "DESACTIVADO"

    print(f"Ruido del SiPM:                 {noise_status}")
    print(f"Radiación Ambiental:            {env_status}")
    print(f"Placa de Plomo:                 {lead_status}")
    print(f"Filtro Deep Learning:           {ml_status}")
    print(f"Modo Muografía Volcán:          {volcano_status}")
    if volcano_cfg.get("enabled", False):
        tof_status = f"ACTIVADO (Fast Output {volcano_cfg.get('fast_output_ps', 300.0):g} ps)" if volcano_cfg.get("tof_filter", True) else "DESACTIVADO"
        print(f"Filtro Tiempo de Vuelo (ToF):   {tof_status}")
    loss_name = str(config.get("energy_loss", {}).get("model", "constant")).upper()
    print(f"Pérdida de Energía (dE/dx):     {loss_name}")
    alt_m = float(summary.get("altitude_m", 0.0))
    if alt_m > 0.0:
        print(f"Altitud de estación:            {alt_m:,.0f} m s.n.m. (flujo mu x{summary.get('altitude_muon_factor', 1.0):.2f})")
    print(f"Configuración de Trigger:       {trig_info}")
    print(f"Eventos simulados:              {summary['n_events']}")
    print(f"Centelladores / SiPM:           {summary['n_boxes']} / {summary['n_sipm']}")
    print(f"Eventos que cruzan todas:       {summary['n_cross_all_layers']}")
    print(f"Eventos con trigger:            {summary['n_triggered']}")
    if summary.get("n_stopped_in_lead", 0) > 0:
        print(f"Muones absorbidos en plomo:     {summary['n_stopped_in_lead']}")
    if summary.get("n_rejected_by_ml", 0) > 0:
        print(f"Eventos rechazados por ML:      {summary['n_rejected_by_ml']}")
    if summary.get("n_absorbed_in_volcano", 0) > 0:
        print(f"Muones absorbidos en volcán:    {summary['n_absorbed_in_volcano']} (E < {summary.get('volcano_e_min_gev', 0):.1f} GeV)")
    if summary.get("n_rejected_by_tof", 0) > 0:
        print(f"Muones cielo/espalda (ToF rej): {summary['n_rejected_by_tof']}")
    print(f"Eficiencia global:              {overall_text}")
    print(f"Eficiencia de trigger:          {efficiency_text}")
    if rate is not None:
        print(f"Tasa estimada de trigger:       {rate_text}")
    if summary.get("n_tracks_reconstructed", 0) > 0:
        n_tracks = summary["n_tracks_reconstructed"]
        res_deg = summary.get("mean_angular_resolution_deg")
        res_str = f"{res_deg:.2f}°" if res_deg is not None else "n/a"
        print(f"Trazas reconstruidas:           {n_tracks} (resolución angular media: {res_str})")
    print(f"Resultados en:                  {output_dir}")

    return 0
