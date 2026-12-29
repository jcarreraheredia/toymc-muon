"""Evaluación de robustez en campo (domain shift) para el clasificador PyTorch congelado.

Mide cuánto se degrada el modelo `MuonResidualDNN` (`models/muon_dnn_volcano.pt`,
cargado con `weights_only=True` y SIN re-entrenar) ante condiciones realistas de
alta montaña andina: cambios térmicos extremos, degradación de DCR, deriva de PDE/óptica,
emanación fumarólica de radón y aumento de jitter temporal ToF.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import load_config
from .dataset import _generate_split
from .features import FEATURE_NAMES
from .geometry import build_detector
from .materials import get_material
from .ml import (
    DEFAULT_MODEL_PATH,
    MuonResidualDNN,
    _evaluate_predictions,
    _sigmoid_np,
    augment_invariant_features,
    evaluate_classical_cuts,
    resolve_device,
)
from .shield import LeadShield
from .volcano import TimeOfFlightFilter, load_volcano_model

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_FIELD_SCENARIOS: list[dict[str, Any]] = [
    {"key": "nominal_0c", "label": "Nominal (Cotopaxi 0 °C)"},
    {"key": "cold_minus10c", "label": "Frío nocturno (-10 °C)", "temperature_c": -10.0},
    {"key": "warm_15c", "label": "Caja caliente (+15 °C)", "temperature_c": 15.0},
    {"key": "dcr_3x", "label": "Degradación DCR x3", "dcr_scale": 3.0},
    {"key": "dcr_5x", "label": "Degradación DCR x5", "dcr_scale": 5.0},
    {"key": "gain_drop_20pct", "label": "Deriva PDE/óptica -20%", "pde_scale": 0.80, "coupling_scale": 0.90},
    {"key": "gain_drop_35pct", "label": "Deriva severa PDE -35%", "pde_scale": 0.65, "coupling_scale": 0.85},
    {"key": "fumarole_radon", "label": "Fumarola (radón/gamma alto)", "environment": "fumarole_radon"},
    {"key": "timing_jitter_600ps", "label": "Degradación ToF (600 ps)", "fast_output_ps": 600.0},
    {
        "key": "combined_stress",
        "label": "Estrés combinado",
        "temperature_c": 15.0,
        "dcr_scale": 3.0,
        "pde_scale": 0.80,
        "environment": "fumarole_radon",
        "fast_output_ps": 450.0,
    },
]

QUICK_SCENARIO_KEYS: tuple[str, ...] = (
    "nominal_0c",
    "warm_15c",
    "gain_drop_20pct",
    "combined_stress",
)


def apply_field_perturbation(
    base_config: dict[str, Any],
    scenario: dict[str, Any],
) -> dict[str, Any]:
    """Devuelve una copia de `base_config` perturbada según el escenario de campo."""
    cfg = copy.deepcopy(base_config)
    sipm = cfg.setdefault("sipm", {})
    light = cfg.setdefault("light", {})
    env = cfg.setdefault("environmental_background", {})
    volc = cfg.setdefault("volcano_mode", {})

    if "temperature_c" in scenario and scenario["temperature_c"] is not None:
        sipm["temperature_c"] = float(np.clip(float(scenario["temperature_c"]), -40.0, 60.0))
    if "dcr_scale" in scenario and scenario["dcr_scale"] is not None:
        base_dcr = float(sipm.get("dcr_hz", 1_200_000.0))
        sipm["dcr_hz"] = float(max(base_dcr * float(scenario["dcr_scale"]), 0.0))
    if "pde_scale" in scenario and scenario["pde_scale"] is not None:
        base_pde = float(sipm.get("pde", 0.35))
        sipm["pde"] = float(np.clip(base_pde * float(scenario["pde_scale"]), 0.05, 0.95))
    if "coupling_scale" in scenario and scenario["coupling_scale"] is not None:
        base_cpl = float(light.get("coupling_efficiency", 0.12))
        light["coupling_efficiency"] = float(np.clip(base_cpl * float(scenario["coupling_scale"]), 0.01, 0.95))
    if "environment" in scenario and scenario["environment"] is not None:
        env["enabled"] = True
        env["environment"] = str(scenario["environment"])
    if "fast_output_ps" in scenario and scenario["fast_output_ps"] is not None:
        volc["fast_output_ps"] = float(max(float(scenario["fast_output_ps"]), 50.0))
    return cfg


def evaluate_model_under_domain_shift(
    model_path: str | Path | None = None,
    base_config: dict[str, Any] | None = None,
    scenarios: list[dict[str, Any]] | None = None,
    n_events_per_scenario: int = 600,
    signal_fraction: float = 0.45,
    seed: int = 123,
    device: str = "auto",
    output_path: str | Path | None = None,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Evalúa el checkpoint PyTorch congelado bajo escenarios de perturbación en campo."""
    t0 = time.perf_counter()
    ckpt_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No se encontró el checkpoint ML: {ckpt_path}")

    cfg_base = (
        copy.deepcopy(base_config)
        if base_config is not None
        else load_config(ROOT / "configs" / "volcano_cotopaxi_ml.yaml")
    )
    scen_list = list(scenarios) if scenarios is not None else list(DEFAULT_FIELD_SCENARIOS)
    if not scen_list:
        raise ValueError("Debe especificarse al menos un escenario.")

    dev = resolve_device(device)
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    net = MuonResidualDNN(
        input_dim=int(ckpt["input_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        n_blocks=int(ckpt["n_blocks"]),
        dropout=float(ckpt["dropout"]),
    ).to(dev)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
    scaler_std = np.asarray(ckpt["scaler_std"], dtype=np.float32)
    scaler_std = np.where(scaler_std < 1e-6, 1.0, scaler_std).astype(np.float32)
    temperature = float(ckpt.get("temperature", 1.0))
    threshold = float(ckpt.get("threshold", 0.5))
    use_inv = bool(ckpt.get("use_invariant_features", False))

    ss = np.random.SeedSequence(int(seed))
    child_seeds = ss.spawn(len(scen_list))

    results: list[dict[str, Any]] = []
    for scen, cseed in zip(scen_list, child_seeds):
        key = str(scen.get("key", "custom"))
        label = str(scen.get("label", key))
        p_cfg = apply_field_perturbation(cfg_base, scen)

        boxes = build_detector(p_cfg)
        boxes_by_id = {b.id: b for b in boxes}
        boxes_by_layer: dict[int, list[Any]] = {}
        for b in boxes:
            boxes_by_layer.setdefault(b.layer_index, []).append(b)
        material = get_material(p_cfg["detector"]["material"])
        lead_shield = LeadShield(p_cfg.get("lead_shield", {}))
        volc_cfg = p_cfg.get("volcano_mode", {})
        volc_model = load_volcano_model(
            volc_cfg
            if volc_cfg.get("model_type", "scalar") != "scalar"
            else {"model_type": "parametric_3d", "target": "cotopaxi"}
        )
        all_z = [float(b.center[2]) for b in boxes]
        depth_cm = max(max(all_z) - min(all_z), 10.0)
        tof_filter = TimeOfFlightFilter(
            distance_layers_cm=depth_cm,
            sigma_timing_ps=float(volc_cfg.get("fast_output_ps", 300.0)),
        )

        rng = np.random.default_rng(cseed)
        X_ev, y_ev, sub_ev = _generate_split(
            key,
            int(n_events_per_scenario),
            float(signal_fraction),
            p_cfg,
            boxes,
            boxes_by_id,
            boxes_by_layer,
            lead_shield,
            volc_model,
            material,
            tof_filter,
            rng,
            show_progress,
        )

        X_in = augment_invariant_features(X_ev, FEATURE_NAMES) if use_inv else X_ev
        X_n = ((X_in - scaler_mean) / scaler_std).astype(np.float32)
        with torch.no_grad():
            logits = net(torch.from_numpy(X_n).to(dev)).cpu().numpy()
        probs_dnn = _sigmoid_np(logits / temperature)
        preds_dnn = (probs_dnn >= threshold).astype(np.int64)
        dnn_m = _evaluate_predictions(y_ev, sub_ev, probs_dnn, preds_dnn, threshold)

        cls_scores, cls_preds = evaluate_classical_cuts(X_ev, FEATURE_NAMES)
        cls_m = _evaluate_predictions(y_ev, sub_ev, cls_scores, cls_preds, 0.5)

        results.append(
            {
                "key": key,
                "label": label,
                "perturbation": {
                    k: v for k, v in scen.items() if k not in ("key", "label")
                },
                "n_events": int(len(y_ev)),
                "residual_dnn": {
                    "roc_auc": float(dnn_m["roc_auc"]),
                    "pr_auc": float(dnn_m["pr_auc"]),
                    "f1": float(dnn_m["f1"]),
                    "brier": float(dnn_m["brier"]),
                    "ece": float(dnn_m["ece"]),
                    "bkg_rej_at_95_eff": float(dnn_m["bkg_rej_at_95_eff"]),
                },
                "classical_cuts": {
                    "roc_auc": float(cls_m["roc_auc"]),
                    "f1": float(cls_m["f1"]),
                    "bkg_rej_at_95_eff": float(cls_m["bkg_rej_at_95_eff"]),
                },
            }
        )

    nominal = next((r for r in results if r["key"] == "nominal_0c"), results[0])
    nom_auc = float(nominal["residual_dnn"]["roc_auc"])
    nom_f1 = float(nominal["residual_dnn"]["f1"])
    nom_rej = float(nominal["residual_dnn"]["bkg_rej_at_95_eff"])

    for r in results:
        r["delta_auc_vs_nominal"] = float(r["residual_dnn"]["roc_auc"] - nom_auc)
        r["delta_f1_vs_nominal"] = float(r["residual_dnn"]["f1"] - nom_f1)
        r["delta_rej95_vs_nominal"] = float(r["residual_dnn"]["bkg_rej_at_95_eff"] - nom_rej)

    worst = min(results, key=lambda r: r["residual_dnn"]["roc_auc"])
    max_drop = float(nom_auc - worst["residual_dnn"]["roc_auc"])
    shifted = [r for r in results if r["key"] != nominal["key"]] or results
    mean_shift_auc = float(np.mean([r["residual_dnn"]["roc_auc"] for r in shifted]))
    all_above_085 = all(r["residual_dnn"]["roc_auc"] >= 0.85 for r in results)

    if max_drop < 0.05:
        status = "ROBUSTO"
    elif max_drop < 0.12:
        status = "SENSIBLE"
    else:
        status = "DEGRADADO"

    report: dict[str, Any] = {
        "model_path": str(ckpt_path),
        "device_used": str(dev),
        "n_events_per_scenario": int(n_events_per_scenario),
        "signal_fraction": float(signal_fraction),
        "seed": int(seed),
        "elapsed_seconds": round(float(time.perf_counter() - t0), 2),
        "robustness_summary": {
            "nominal_auc": nom_auc,
            "nominal_f1": nom_f1,
            "nominal_rej95": nom_rej,
            "worst_scenario_key": worst["key"],
            "worst_scenario_label": worst["label"],
            "worst_auc": float(worst["residual_dnn"]["roc_auc"]),
            "max_auc_drop": max_drop,
            "mean_auc_across_shifts": mean_shift_auc,
            "all_above_085": bool(all_above_085),
            "status": status,
        },
        "scenarios": results,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report
