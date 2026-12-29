"""Comparador verificable de costo vs. rendimiento para las 6 geometrias de centelladores.

Separa estrictamente:
- Partidas con respaldo en catalogos publicos o literatura cientifica (`verifiable_cost_usd`).
- Partidas dependientes de cotizacion / RFQ o logistica local (`configurable_rfq_cost_usd`).

No inventa precios cerrados para DAQ comerciales (CAEN FERS / Weeroc Citiroc), mecanizado
CNC de piezas no extruibles ni logistica andina de campo.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .geometry import Box, build_detector, detector_bounds
from .materials import get_material
from .simulate import simulate

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GEOMETRY_CONFIG_MAP: dict[str, Path] = {
    "bars": PROJECT_ROOT / "configs" / "default.yaml",
    "triangular_bars": PROJECT_ROOT / "configs" / "triangular_bars.yaml",
    "tubes": PROJECT_ROOT / "configs" / "tubes.yaml",
    "pyramids": PROJECT_ROOT / "configs" / "pyramids.yaml",
    "hexagons": PROJECT_ROOT / "configs" / "hexagons.yaml",
    "tiles": PROJECT_ROOT / "configs" / "tiles.yaml",
}

EXTRUDABLE_SHAPES: set[str] = {"bars", "triangular_bars"}
WLS_COMPATIBLE_SHAPES: set[str] = {"bars", "triangular_bars", "tubes"}
LEAD_DENSITY_G_CM3: float = 11.34


@dataclass
class CostAssumptions:
    """Supuestos unitarios de costo en USD (editables y auditables)."""

    profile_key: str = "verifiable_only"
    sipm_usd_per_ch: float = 27.78
    scint_extruded_usd_per_kg: float = 10.0
    scint_cast_usd_per_kg: float = 60.0
    use_extruded_when_possible: bool = True
    use_wls_for_bars: bool = False
    wls_fiber_usd_per_m: float = 6.0
    lead_usd_per_kg: float = 5.5
    daq_usd_per_ch: float = 0.0
    custom_machining_usd_per_piece: float = 0.0
    fixed_field_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


COST_PROFILES: dict[str, dict[str, Any]] = {
    "verifiable_only": {
        "label": "Solo hardware verificable (Catalogo / Literatura, RFQ = $0)",
        "description": (
            "Incluye unicamente SiPM MicroFC-60035 (DigiKey/Mouser), centellador plastico "
            "(Pla-Dalmau et al. 2001), fibra WLS opcional y plomo comercial (si esta activo). "
            "Mantiene DAQ, mecanizado CNC y logistica de campo en $0 para no mezclar supuestos."
        ),
        "assumptions": CostAssumptions(
            profile_key="verifiable_only",
            sipm_usd_per_ch=27.78,
            scint_extruded_usd_per_kg=10.0,
            scint_cast_usd_per_kg=60.0,
            use_extruded_when_possible=True,
            use_wls_for_bars=False,
            wls_fiber_usd_per_m=6.0,
            lead_usd_per_kg=5.5,
            daq_usd_per_ch=0.0,
            custom_machining_usd_per_piece=0.0,
            fixed_field_usd=0.0,
        ),
    },
    "academic_field_estimate": {
        "label": "Escenario academico completo (con supuestos RFQ editables)",
        "description": (
            "Suma al hardware verificable una referencia de fibra WLS Kuraray Y-11 en barras/tubos, "
            "electronica discreta tipo CosmicWatch (~$25/canal) y mecanizado basico de piezas no extruibles "
            "($8/pieza). Ajuste los valores segun la cotizacion real de su laboratorio."
        ),
        "assumptions": CostAssumptions(
            profile_key="academic_field_estimate",
            sipm_usd_per_ch=27.78,
            scint_extruded_usd_per_kg=10.0,
            scint_cast_usd_per_kg=60.0,
            use_extruded_when_possible=True,
            use_wls_for_bars=True,
            wls_fiber_usd_per_m=6.0,
            lead_usd_per_kg=5.5,
            daq_usd_per_ch=25.0,
            custom_machining_usd_per_piece=8.0,
            fixed_field_usd=0.0,
        ),
    },
    "retail_ej200_direct": {
        "label": "Prototipo laboratorio (EJ-200 colado minorista + MicroFC-60035)",
        "description": (
            "Usa centellador colado a escala minorista (~$220/kg, consistente con bloques pequenos "
            "de ~$75-$130 por ~0.42 kg reportados en literatura/notas de laboratorio) sin fibra WLS."
        ),
        "assumptions": CostAssumptions(
            profile_key="retail_ej200_direct",
            sipm_usd_per_ch=27.78,
            scint_extruded_usd_per_kg=10.0,
            scint_cast_usd_per_kg=220.0,
            use_extruded_when_possible=False,
            use_wls_for_bars=False,
            wls_fiber_usd_per_m=6.0,
            lead_usd_per_kg=5.5,
            daq_usd_per_ch=25.0,
            custom_machining_usd_per_piece=8.0,
            fixed_field_usd=0.0,
        ),
    },
}

COST_SOURCES_METADATA: list[dict[str, str]] = [
    {
        "item": "SiPM onsemi MicroFC-60035-SMT-TR (6x6 mm2, 35 um)",
        "classification": "Catalogo",
        "reference_value": "$27.78 USD/u (1 u, cut tape)",
        "source": "DigiKey / Mouser (catalogo publico autorizado); datasheet MICROC-SERIES/D [onsemi_microc]",
    },
    {
        "item": "SiPM alternativo MicroFC-30035-SMT-TR (3x3 mm2, 35 um)",
        "classification": "Catalogo",
        "reference_value": "$20.72-$22.17 USD (1 u) / $13.93-$18.68 USD (100 u)",
        "source": "DigiKey / Mouser (referencia para acople con fibra WLS)",
    },
    {
        "item": "Centellador plastico extruido (PS + PPO/POPOP)",
        "classification": "Literatura",
        "reference_value": "$3.50-$8.00 USD/kg (R&D); ~$10 USD/kg (MINOS)",
        "source": "Pla-Dalmau, Bross & Mellott (2001), NIM A 466, 482-491 [pladalmau2001]",
    },
    {
        "item": "Centellador plastico colado (EJ-200 / BC-408)",
        "classification": "Literatura",
        "reference_value": "$40-$60 USD/kg (referencia HEP); ~$75-$130 por bloque ~0.42 kg al menudeo",
        "source": "Pla-Dalmau et al. (2001) [pladalmau2001]; Axani et al. (2018/2025) [axani2018cosmicwatch]",
    },
    {
        "item": "Fibra WLS Kuraray Y-11 (1.0-1.2 mm)",
        "classification": "Literatura",
        "reference_value": "EUR 5.50/m (~$5.50-$9.00 USD/m)",
        "source": "van Amelrooij et al. (2022), HardwareX [vanamelrooij2022blosm]",
    },
    {
        "item": "Plomo blindaje pasivo (99.9% Pb)",
        "classification": "Catalogo / USGS",
        "reference_value": "$2.36-$2.40 USD/kg (commodity USGS); $5.0-$6.0 USD/kg (ladrillo 2x4x8 in)",
        "source": "USGS Mineral Commodity Summaries 2024-2025; distribuidores de ladrillo 99.9% Pb",
    },
    {
        "item": "Electronica DAQ / ASIC (CAEN DT5202, Citiroc, EASIROC)",
        "classification": "Configurable / RFQ",
        "reference_value": "Sin precio publico (RFQ); ref. discreta CosmicWatch ~$20-$25/ch; LBNO-DEMO ~EUR 6.1/ch",
        "source": "Axani et al. (2018/2025) [axani2018cosmicwatch, axani2025v3x]; MuTe [penarodriguez2020mute]",
    },
    {
        "item": "Mecanizado CNC / pulido (piramides, hexagonos, tubos huecos)",
        "classification": "Configurable / RFQ",
        "reference_value": "Sin precio universal (depende del taller/proveedor)",
        "source": "Editable por el usuario segun cotizacion local",
    },
    {
        "item": "Logistica de campo andino (gabinete IP65, energia solar, flete)",
        "classification": "Configurable / RFQ",
        "reference_value": "Sin precio universal (depende del sitio y pais)",
        "source": "Editable por el usuario segun presupuesto de campana",
    },
]


def get_profile_assumptions(profile_key: str) -> CostAssumptions:
    """Devuelve una copia editable de los supuestos de un perfil."""
    if profile_key not in COST_PROFILES:
        valid = ", ".join(sorted(COST_PROFILES))
        raise ValueError(f"Perfil de costo desconocido: {profile_key!r}. Opciones: {valid}")
    return copy.deepcopy(COST_PROFILES[profile_key]["assumptions"])


def box_volume_cm3(box: Box) -> float:
    """Calcula el volumen exacto [cm^3] del solido centellador representado por `box`."""
    shape = str(box.shape).lower()
    p = box.params or {}
    sx, sy, sz = (float(box.size[0]), float(box.size[1]), float(box.size[2]))

    if shape == "box":
        return max(0.0, sx * sy * sz)

    if shape == "triangular_bar":
        width_cm = float(p.get("width_cm", sy))
        thickness_cm = float(p.get("thickness_cm", sz))
        length_cm = float(p.get("length_cm", sx))
        return max(0.0, 0.5 * width_cm * thickness_cm * length_cm)

    if shape == "tube":
        r_out = max(0.0, float(p.get("radius_cm", 0.5 * min(sx, sy))))
        r_in = max(0.0, min(float(p.get("inner_radius_cm", 0.0)), r_out))
        length_cm = max(0.0, float(p.get("length_cm", sz)))
        return math.pi * (r_out**2 - r_in**2) * length_cm

    if shape == "pyramid":
        base_cm = max(0.0, float(p.get("base_cm", sx)))
        top_cm = max(0.0, float(p.get("top_cm", 0.0)))
        height_cm = max(0.0, float(p.get("height_cm", sz)))
        return (height_cm / 3.0) * (base_cm**2 + base_cm * top_cm + top_cm**2)

    if shape == "hexagon":
        radius_cm = max(0.0, float(p.get("radius_cm", 0.5 * sx)))
        thickness_cm = max(0.0, float(p.get("thickness_cm", sz)))
        return (3.0 * math.sqrt(3.0) / 2.0) * (radius_cm**2) * thickness_cm

    return max(0.0, sx * sy * sz)


def _total_lead_thickness_cm(lead_cfg: dict[str, Any]) -> float:
    if not lead_cfg or not bool(lead_cfg.get("enabled", False)):
        return 0.0
    plates = lead_cfg.get("plates")
    if isinstance(plates, list) and plates:
        total = 0.0
        for pl in plates:
            if isinstance(pl, dict):
                total += max(0.0, float(pl.get("thickness_cm", 0.0)))
        return total
    return max(0.0, float(lead_cfg.get("thickness_cm", 0.0)))


def _infer_primary_kind(boxes: list[Box], config: dict[str, Any]) -> str:
    layers = config.get("detector", {}).get("layers", [])
    if layers:
        return str(layers[0].get("kind", "bars")).lower()
    if boxes:
        return str((boxes[0].params or {}).get("kind", boxes[0].shape)).lower()
    return "bars"


def compute_detector_quantities(config: dict[str, Any]) -> dict[str, Any]:
    """Calcula cantidades fisicas exactas de hardware a partir de la geometria."""
    boxes = build_detector(config)
    mat_name = str(config.get("detector", {}).get("material", "EJ200"))
    mat = get_material(mat_name)
    bounds = detector_bounds(boxes)

    n_elements = len(boxes)
    n_sipm = sum(len(b.sipm_positions) for b in boxes)
    scint_volume_cm3 = float(sum(box_volume_cm3(b) for b in boxes))
    scint_mass_kg = scint_volume_cm3 * mat.density_g_cm3 / 1000.0

    wls_length_m = 0.0
    non_extrudable_pieces = 0
    for b in boxes:
        kind = str((b.params or {}).get("kind", b.shape)).lower()
        if kind in WLS_COMPATIBLE_SHAPES:
            axis = str((b.params or {}).get("axis", "x")).lower()
            axis_idx = {"x": 0, "y": 1, "z": 2}.get(axis, 0)
            length_cm = float((b.params or {}).get("length_cm", b.size[axis_idx]))
            wls_length_m += max(0.0, length_cm) / 100.0
        if kind not in EXTRUDABLE_SHAPES:
            non_extrudable_pieces += 1

    footprint_cm2 = max(0.0, (bounds["xmax"] - bounds["xmin"]) * (bounds["ymax"] - bounds["ymin"]))
    lead_thick_cm = _total_lead_thickness_cm(config.get("lead_shield", {}))
    lead_mass_kg = footprint_cm2 * lead_thick_cm * LEAD_DENSITY_G_CM3 / 1000.0

    primary_kind = _infer_primary_kind(boxes, config)
    is_extrudable = primary_kind in EXTRUDABLE_SHAPES

    return {
        "material": mat.name,
        "primary_kind": primary_kind,
        "n_elements": int(n_elements),
        "n_sipm": int(n_sipm),
        "scint_volume_cm3": round(scint_volume_cm3, 2),
        "scint_mass_kg": round(scint_mass_kg, 4),
        "wls_length_m": round(wls_length_m, 3),
        "lead_thickness_total_cm": round(lead_thick_cm, 2),
        "lead_mass_kg": round(lead_mass_kg, 4),
        "footprint_cm2": round(footprint_cm2, 1),
        "is_extrudable": bool(is_extrudable),
        "non_extrudable_pieces": int(non_extrudable_pieces),
    }


def estimate_detector_bom(
    config: dict[str, Any],
    assumptions: CostAssumptions | None = None,
) -> dict[str, Any]:
    """Estima el BOM desglosado en USD separando partidas verificables vs RFQ."""
    if assumptions is None:
        assumptions = get_profile_assumptions("verifiable_only")

    qty = compute_detector_quantities(config)
    use_extruded = bool(assumptions.use_extruded_when_possible and qty["is_extrudable"])
    scint_unit_usd_kg = (
        float(assumptions.scint_extruded_usd_per_kg)
        if use_extruded
        else float(assumptions.scint_cast_usd_per_kg)
    )

    sipm_usd = qty["n_sipm"] * max(0.0, float(assumptions.sipm_usd_per_ch))
    scint_usd = qty["scint_mass_kg"] * max(0.0, scint_unit_usd_kg)
    wls_usd = (
        qty["wls_length_m"] * max(0.0, float(assumptions.wls_fiber_usd_per_m))
        if assumptions.use_wls_for_bars
        else 0.0
    )
    lead_usd = qty["lead_mass_kg"] * max(0.0, float(assumptions.lead_usd_per_kg))

    daq_usd = qty["n_sipm"] * max(0.0, float(assumptions.daq_usd_per_ch))
    machining_usd = qty["non_extrudable_pieces"] * max(0.0, float(assumptions.custom_machining_usd_per_piece))
    fixed_field_usd = max(0.0, float(assumptions.fixed_field_usd))

    verifiable_usd = sipm_usd + scint_usd + wls_usd + lead_usd
    rfq_usd = daq_usd + machining_usd + fixed_field_usd
    total_usd = verifiable_usd + rfq_usd
    cost_per_ch = total_usd / max(qty["n_sipm"], 1)

    return {
        "quantities": qty,
        "scint_process": "extruded" if use_extruded else "cast",
        "scint_usd_per_kg_applied": round(scint_unit_usd_kg, 2),
        "breakdown": {
            "sipm_usd": round(sipm_usd, 2),
            "scintillator_usd": round(scint_usd, 2),
            "wls_fiber_usd": round(wls_usd, 2),
            "lead_usd": round(lead_usd, 2),
            "daq_usd": round(daq_usd, 2),
            "custom_machining_usd": round(machining_usd, 2),
            "fixed_field_usd": round(fixed_field_usd, 2),
        },
        "verifiable_cost_usd": round(verifiable_usd, 2),
        "configurable_rfq_cost_usd": round(rfq_usd, 2),
        "total_cost_usd": round(total_usd, 2),
        "cost_per_channel_usd": round(cost_per_ch, 2),
        "assumptions": assumptions.to_dict(),
    }


def compute_pareto_frontier(
    rows: list[dict[str, Any]],
    cost_key: str = "total_cost_usd",
    perf_key: str = "dnn_roc_auc",
    maximize_perf: bool = True,
) -> list[bool]:
    """Devuelve una mascara booleana de puntos no dominados (frontera de Pareto)."""
    n = len(rows)
    flags = [False] * n
    for i in range(n):
        ci = rows[i].get(cost_key)
        pi = rows[i].get(perf_key)
        if ci is None or pi is None or not math.isfinite(float(ci)) or not math.isfinite(float(pi)):
            continue
        ci_f, pi_f = float(ci), float(pi)
        dominated = False
        for j in range(n):
            if i == j:
                continue
            cj = rows[j].get(cost_key)
            pj = rows[j].get(perf_key)
            if cj is None or pj is None or not math.isfinite(float(cj)) or not math.isfinite(float(pj)):
                continue
            cj_f, pj_f = float(cj), float(pj)
            if maximize_perf:
                better_or_eq = (cj_f <= ci_f) and (pj_f >= pi_f)
                strictly = (cj_f < ci_f) or (pj_f > pi_f)
            else:
                better_or_eq = (cj_f <= ci_f) and (pj_f <= pi_f)
                strictly = (cj_f < ci_f) or (pj_f < pi_f)
            if better_or_eq and strictly:
                dominated = True
                break
        flags[i] = not dominated
    return flags


def _load_ml_report_safe(ml_report_path: Path | None = None) -> dict[str, Any]:
    path = ml_report_path or (PROJECT_ROOT / "models" / "ml_evaluation_report.json")
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _standardize_comparison_config(
    raw_cfg: dict[str, Any],
    include_lead: bool = False,
) -> dict[str, Any]:
    """Estandariza la fuente cosmica y fisica para comparar las 6 geometrias en igualdad."""
    cfg = copy.deepcopy(raw_cfg)
    src = cfg.setdefault("source", {})
    src["kind"] = "cosmic"
    src["flux_vertical"] = 70.0
    src["cos_power"] = 2.0
    src["energy_model"] = "power_law"
    src["e_min_gev"] = 1.0
    src["e_max_gev"] = 100.0
    src["energy_alpha"] = 2.7
    src["area_cm"] = [50.0, 50.0]
    src["distance_cm"] = 60.0

    cfg.setdefault("energy_loss", {})["model"] = "landau"
    sipm_cfg = cfg.setdefault("sipm", {})
    sipm_cfg["noise_enabled"] = True
    sipm_cfg.setdefault("model", "MicroFC-60035")
    sipm_cfg.setdefault("temperature_c", 21.0)
    sipm_cfg.setdefault("pde", 0.35)
    sipm_cfg.setdefault("gain", 3000000.0)
    sipm_cfg.setdefault("microcells", 18980)
    sipm_cfg.setdefault("dcr_hz", 1200000.0)
    sipm_cfg.setdefault("crosstalk", 0.12)
    sipm_cfg.setdefault("afterpulsing", 0.02)
    sipm_cfg.setdefault("integration_window_ns", 100.0)
    sipm_cfg.setdefault("sigma_time_ns", 0.10)
    sipm_cfg.setdefault("simulate_unhit_noise", False)

    cfg.setdefault("environmental_background", {})["enabled"] = False
    cfg.setdefault("ml_filter", {})["enabled"] = False
    cfg.setdefault("volcano_mode", {})["enabled"] = False

    lead_cfg = cfg.setdefault("lead_shield", {})
    lead_cfg["enabled"] = bool(include_lead)
    if include_lead:
        lead_cfg.setdefault("thickness_cm", 2.0)
        lead_cfg.setdefault("z_cm", 15.0)
    return cfg


def compare_geometries_cost_performance(
    assumptions: CostAssumptions | None = None,
    n_events: int = 500,
    seed: int = 12345,
    include_lead: bool = False,
    ml_report_path: Path | None = None,
) -> dict[str, Any]:
    """Ejecuta comparacion estandarizada de las 6 geometrias: costo BOM vs rendimiento."""
    if assumptions is None:
        assumptions = get_profile_assumptions("verifiable_only")

    ml_report = _load_ml_report_safe(ml_report_path)
    per_geom_ml = ml_report.get("per_geometry_metrics", {})
    logo_ml = ml_report.get("logo_generalization", {})

    rows: list[dict[str, Any]] = []
    for geom_key, yaml_path in GEOMETRY_CONFIG_MAP.items():
        base_cfg = load_config(yaml_path)
        cfg = _standardize_comparison_config(base_cfg, include_lead=include_lead)
        bom = estimate_detector_bom(cfg, assumptions=assumptions)
        sim_res = simulate(cfg, n_events=int(n_events), seed=int(seed), show_progress=False)
        summ = sim_res["summary"]

        overall_eff = float(summ.get("overall_efficiency") or 0.0)
        trig_eff = float(summ.get("trigger_efficiency") or 0.0)
        ang_res = summ.get("mean_angular_resolution_deg")
        ang_res_f = float(ang_res) if ang_res is not None else None
        rate_hz = float(summ.get("weighted_rate_hz") or 0.0)

        ml_entry = per_geom_ml.get(geom_key, {})
        dnn_entry = ml_entry.get("residual_dnn", {})
        logo_entry = logo_ml.get(geom_key, {})

        dnn_auc = float(dnn_entry["roc_auc"]) if "roc_auc" in dnn_entry else None
        dnn_rej95 = float(dnn_entry["bkg_rej_at_95_eff"]) if "bkg_rej_at_95_eff" in dnn_entry else None
        logo_dnn_auc = float(logo_entry["roc_auc"]) if "roc_auc" in logo_entry else None
        logo_ens_auc = float(logo_entry["ensemble_roc_auc"]) if "ensemble_roc_auc" in logo_entry else None

        total_cost = float(bom["total_cost_usd"])
        ml_auc_per_kusd = (dnn_auc / (total_cost / 1000.0)) if (dnn_auc is not None and total_cost > 0) else None
        cost_per_hz = (total_cost / rate_hz) if rate_hz > 1e-6 else None

        rows.append(
            {
                "geometry": geom_key,
                "config_file": yaml_path.name,
                "scint_process": bom["scint_process"],
                "n_elements": bom["quantities"]["n_elements"],
                "n_sipm": bom["quantities"]["n_sipm"],
                "scint_volume_cm3": bom["quantities"]["scint_volume_cm3"],
                "scint_mass_kg": bom["quantities"]["scint_mass_kg"],
                "wls_length_m": bom["quantities"]["wls_length_m"],
                "lead_mass_kg": bom["quantities"]["lead_mass_kg"],
                "footprint_cm2": bom["quantities"]["footprint_cm2"],
                "verifiable_cost_usd": bom["verifiable_cost_usd"],
                "configurable_rfq_cost_usd": bom["configurable_rfq_cost_usd"],
                "total_cost_usd": bom["total_cost_usd"],
                "cost_per_channel_usd": bom["cost_per_channel_usd"],
                "breakdown": bom["breakdown"],
                "n_events": int(n_events),
                "n_triggered": int(summ.get("n_triggered", 0)),
                "overall_efficiency": round(overall_eff, 4),
                "trigger_efficiency": round(trig_eff, 4),
                "weighted_rate_hz": round(rate_hz, 4),
                "mean_angular_resolution_deg": round(ang_res_f, 3) if ang_res_f is not None else None,
                "dnn_roc_auc": round(dnn_auc, 4) if dnn_auc is not None else None,
                "dnn_bkg_rej_95": round(dnn_rej95, 4) if dnn_rej95 is not None else None,
                "logo_dnn_auc": round(logo_dnn_auc, 4) if logo_dnn_auc is not None else None,
                "logo_ens_auc": round(logo_ens_auc, 4) if logo_ens_auc is not None else None,
                "ml_auc_per_kusd": round(ml_auc_per_kusd, 3) if ml_auc_per_kusd is not None else None,
                "cost_per_trigger_hz_usd": round(cost_per_hz, 2) if cost_per_hz is not None else None,
            }
        )

    ml_metric_key = "dnn_roc_auc" if any(r["dnn_roc_auc"] is not None for r in rows) else "overall_efficiency"
    pareto_ml = compute_pareto_frontier(rows, cost_key="total_cost_usd", perf_key=ml_metric_key, maximize_perf=True)
    pareto_ang = compute_pareto_frontier(rows, cost_key="total_cost_usd", perf_key="mean_angular_resolution_deg", maximize_perf=False)
    pareto_eff = compute_pareto_frontier(rows, cost_key="total_cost_usd", perf_key="overall_efficiency", maximize_perf=True)

    for i, r in enumerate(rows):
        r["pareto_ml"] = bool(pareto_ml[i])
        r["pareto_angular"] = bool(pareto_ang[i])
        r["pareto_efficiency"] = bool(pareto_eff[i])

    rows.sort(key=lambda item: float(item["total_cost_usd"]))

    return {
        "profile_key": assumptions.profile_key,
        "assumptions": assumptions.to_dict(),
        "include_lead": bool(include_lead),
        "n_events_per_geometry": int(n_events),
        "seed": int(seed),
        "ml_report_loaded": bool(ml_report),
        "rows": rows,
        "sources": COST_SOURCES_METADATA,
    }
