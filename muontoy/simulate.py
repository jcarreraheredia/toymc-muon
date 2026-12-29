"""Bucle principal de simulación (versión geometría simple, sin PyTorch).

Para cada muón:
1. Se genera una trayectoria (cósmica o haz).
2. Se intersecta con los centelladores (barras, baldosas, triángulos, tubos,
   pirámides o hexágonos) y opcionalmente una placa de plomo con propagación
   exacta hasta `z = lead_shield.z_cm` (sin pivote geométrico).
3. Se calcula la energía depositada (Landau / Gauss / constante).
4. Se generan fotones de centelleo y se reparten entre los SiPM.
5. Se aplica el trigger por coincidencia temporal y se reconstruye la traza 3D.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from tqdm import tqdm

from . import __version__
from .energy_loss import deposit_energy
from .geometry import build_detector, element_volume_cm3, ray_element_path
from .light import collect_photons, collection_efficiency, photons_produced
from .materials import get_material
from .shield import LeadShield
from .sipm import detect
from .source import generate_muons
from .tracking import opening_angle_deg, reconstruct_track
from .trigger import evaluate_trigger


@dataclass
class Event:
    """Información de verdad de un muón y resultado de trigger/tracking."""

    event_id: int
    energy_gev: float
    theta_deg: float
    phi_deg: float
    x_cm: float
    y_cm: float
    z_cm: float
    dx: float
    dy: float
    dz: float
    weight: float
    n_hits: int
    crosses_all_layers: bool
    triggered: bool
    total_edep_mev: float
    total_n_fired: int
    theta_reco_deg: float = float("nan")
    phi_reco_deg: float = float("nan")
    angular_error_deg: float = float("nan")
    track_chi2: float = float("nan")
    stopped_in_lead: bool = False


@dataclass
class Hit:
    """Señal dejada por un muón en un centellador y en un SiPM."""

    event_id: int
    box_id: int
    layer: str
    layer_index: int
    bar_index: int
    sipm_index: int
    path_cm: float
    edep_mev: float
    n_photons: int
    n_collected: int
    n_pe: int
    n_dark: int
    n_xt: int
    n_fired: int
    charge_pc: float
    time_ns: float
    x_cm: float
    y_cm: float
    z_cm: float
    n_ap: int = 0


def _mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _binomial_uncertainty(k: int, n: int) -> float | None:
    """Calcula el error estándar binomial: sqrt(p * (1 - p) / n)."""
    if n <= 0 or k < 0 or k > n:
        return None
    p = k / n
    return float(np.sqrt(p * (1.0 - p) / n))


def simulate(
    config: dict[str, Any],
    n_events: int | None = None,
    seed: int | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Ejecuta la simulación completa y devuelve eventos, hits, cajas y resumen."""

    n_events = int(config["run"]["n_events"] if n_events is None else n_events)
    if n_events <= 0:
        raise ValueError("n_events debe ser mayor que cero.")

    seed = int(config["run"]["seed"] if seed is None else seed)
    rng = np.random.default_rng(seed)

    boxes = build_detector(config)
    boxes_by_id = {box.id: box for box in boxes}
    material = get_material(config["detector"]["material"])
    muons = generate_muons(config, boxes, n_events, rng)

    layer_names = [str(layer["name"]) for layer in config["detector"]["layers"]]
    n_layers = len(layer_names)
    sipm_config = config["sipm"]
    trigger_config = config["trigger"]
    coupling = float(config["light"]["coupling_efficiency"])
    straggling = float(config["energy_loss"]["straggling_fraction"])
    loss_model = str(config.get("energy_loss", {}).get("model", "landau")).lower()
    sigma_time_ns = float(sipm_config["sigma_time_ns"])

    c_cm_ns = 29.9792458
    v_group_cm_ns = c_cm_ns / material.refractive_index

    lead_shield = LeadShield(config.get("lead_shield", {"enabled": False}))
    sorted_boxes = sorted(boxes, key=lambda b: -float(b.center[2]))

    events: list[Event] = []
    hits: list[Hit] = []
    box_edep_values: list[float] = []
    n_stopped_in_lead = 0

    iterator = tqdm(range(n_events), desc="Simulando", unit="evt", disable=not show_progress)

    for event_id in iterator:
        origin = np.array(
            [
                muons["x_cm"][event_id],
                muons["y_cm"][event_id],
                muons["z_cm"][event_id],
            ],
            dtype=float,
        )
        direction = np.array(
            [
                muons["dx"][event_id],
                muons["dy"][event_id],
                muons["dz"][event_id],
            ],
            dtype=float,
        )
        # Mantener `ray_origin` y `ray_dir` actualizados al cruzar el plomo (sin pivote irreal)
        ray_origin = origin.copy()
        ray_dir = direction.copy()
        elapsed_flight_ns = 0.0

        remaining_mev = float(muons["energy_gev"][event_id]) * 1000.0
        layer_paths = np.zeros(n_layers, dtype=float)
        layer_nfired = np.zeros(n_layers, dtype=int)
        layer_times = np.full(n_layers, np.inf, dtype=float)
        total_edep_mev = 0.0
        total_n_fired = 0
        n_hits_event = 0
        event_hits: list[Hit] = []

        stopped_in_lead = False
        crossed_lead = False

        for box in sorted_boxes:
            if remaining_mev <= 0.0:
                break

            # Propagación exacta hasta la cota Z de la placa de plomo antes de dispersar
            if lead_shield.enabled and not crossed_lead and float(box.center[2]) < lead_shield.z_cm:
                if abs(float(ray_dir[2])) > 1e-9:
                    t_pb = (lead_shield.z_cm - float(ray_origin[2])) / float(ray_dir[2])
                    if t_pb > 0.0:
                        ray_origin = ray_origin + t_pb * ray_dir
                        elapsed_flight_ns += float(t_pb) / c_cm_ns
                remaining_mev, ray_dir, stopped_in_lead = lead_shield.interact_muon(
                    remaining_mev, ray_dir, rng
                )
                crossed_lead = True
                if stopped_in_lead:
                    remaining_mev = 0.0
                    n_stopped_in_lead += 1
                    break

            intersection = ray_element_path(ray_origin, ray_dir, box)
            if intersection is None:
                continue

            t_enter, t_exit, path_cm = intersection
            if path_cm <= 1e-9:
                continue

            edep_mev = deposit_energy(
                path_cm, remaining_mev, material, rng, straggling, model=loss_model
            )
            if edep_mev <= 0.0:
                continue

            remaining_mev = max(remaining_mev - edep_mev, 0.0)
            layer_paths[box.layer_index] += path_cm
            total_edep_mev += edep_mev
            n_hits_event += 1
            box_edep_values.append(edep_mev)

            mid_t = 0.5 * (t_enter + t_exit)
            hit_point = ray_origin + ray_dir * mid_t
            flight_time_ns = elapsed_flight_ns + float(mid_t) / c_cm_ns
            n_photons = photons_produced(edep_mev, material, rng)

            efficiencies = [
                collection_efficiency(box, hit_point, sipm_position, material, coupling)
                for sipm_position in box.sipm_positions
            ]
            collected = collect_photons(n_photons, efficiencies, rng)

            if len(box.sipm_positions) == 0:
                hit_item = Hit(
                    event_id=event_id,
                    box_id=box.id,
                    layer=box.layer,
                    layer_index=box.layer_index,
                    bar_index=box.bar_index,
                    sipm_index=-1,
                    path_cm=float(path_cm),
                    edep_mev=float(edep_mev),
                    n_photons=int(n_photons),
                    n_collected=0,
                    n_pe=0,
                    n_dark=0,
                    n_xt=0,
                    n_fired=0,
                    charge_pc=0.0,
                    time_ns=0.0,
                    x_cm=float(hit_point[0]),
                    y_cm=float(hit_point[1]),
                    z_cm=float(hit_point[2]),
                )
                hits.append(hit_item)
                event_hits.append(hit_item)
                continue

            for sipm_index, (sipm_position, n_collected) in enumerate(
                zip(box.sipm_positions, collected)
            ):
                sipm_res = detect(int(n_collected), sipm_config, rng)
                distance_cm = float(np.linalg.norm(hit_point - sipm_position))
                time_ns = (
                    flight_time_ns
                    + distance_cm / v_group_cm_ns
                    + float(rng.exponential(material.decay_time_ns))
                    + float(rng.normal(0.0, sigma_time_ns))
                )

                hit_item = Hit(
                    event_id=event_id,
                    box_id=box.id,
                    layer=box.layer,
                    layer_index=box.layer_index,
                    bar_index=box.bar_index,
                    sipm_index=sipm_index,
                    path_cm=float(path_cm),
                    edep_mev=float(edep_mev),
                    n_photons=int(n_photons),
                    n_collected=int(n_collected),
                    n_pe=int(sipm_res["n_pe"]),
                    n_dark=int(sipm_res["n_dark"]),
                    n_xt=int(sipm_res["n_xt"]),
                    n_fired=int(sipm_res["n_fired"]),
                    charge_pc=float(sipm_res["charge_pc"]),
                    time_ns=float(time_ns),
                    x_cm=float(hit_point[0]),
                    y_cm=float(hit_point[1]),
                    z_cm=float(hit_point[2]),
                    n_ap=int(sipm_res.get("n_ap", 0)),
                )
                hits.append(hit_item)
                event_hits.append(hit_item)

                total_n_fired += int(sipm_res["n_fired"])
                if int(sipm_res["n_fired"]) > layer_nfired[box.layer_index]:
                    layer_nfired[box.layer_index] = int(sipm_res["n_fired"])
                    layer_times[box.layer_index] = time_ns

        # Ruido térmico DCR en canales no impactados durante la ventana de coincidencia
        if sipm_config.get("noise_enabled", True) and sipm_config.get("simulate_unhit_noise", True):
            hit_box_ids = {h.box_id for h in event_hits}
            trig_win_ns = float(trigger_config.get("window_ns", 20.0))
            for box in boxes:
                if box.id in hit_box_ids or len(box.sipm_positions) == 0:
                    continue
                for sipm_index, sipm_position in enumerate(box.sipm_positions):
                    res_dark = detect(0, sipm_config, rng, window_ns=trig_win_ns)
                    if int(res_dark["n_fired"]) > 0:
                        t_dark = float(rng.uniform(0.0, trig_win_ns))
                        dark_hit = Hit(
                            event_id=event_id,
                            box_id=box.id,
                            layer=box.layer,
                            layer_index=box.layer_index,
                            bar_index=box.bar_index,
                            sipm_index=sipm_index,
                            path_cm=0.0,
                            edep_mev=0.0,
                            n_photons=0,
                            n_collected=0,
                            n_pe=int(res_dark["n_pe"]),
                            n_dark=int(res_dark["n_dark"]),
                            n_xt=int(res_dark["n_xt"]),
                            n_fired=int(res_dark["n_fired"]),
                            charge_pc=float(res_dark["charge_pc"]),
                            time_ns=t_dark,
                            x_cm=float(sipm_position[0]),
                            y_cm=float(sipm_position[1]),
                            z_cm=float(sipm_position[2]),
                            n_ap=int(res_dark.get("n_ap", 0)),
                        )
                        hits.append(dark_hit)
                        event_hits.append(dark_hit)
                        total_n_fired += int(res_dark["n_fired"])
                        if int(res_dark["n_fired"]) > layer_nfired[box.layer_index]:
                            layer_nfired[box.layer_index] = int(res_dark["n_fired"])
                            layer_times[box.layer_index] = t_dark

        crosses_all_layers = bool(np.all(layer_paths > 0.0))
        triggered = evaluate_trigger(layer_nfired, layer_times, trigger_config)

        track = reconstruct_track(event_hits, boxes_by_id)
        if track is not None:
            theta_reco = float(track.theta_deg)
            phi_reco = float(track.phi_deg)
            chi2_reco = float(track.chi2)
            ang_err = opening_angle_deg(
                float(muons["dx"][event_id]),
                float(muons["dy"][event_id]),
                float(muons["dz"][event_id]),
                -track.mx,
                -track.my,
                -1.0,
            )
        else:
            theta_reco = float("nan")
            phi_reco = float("nan")
            chi2_reco = float("nan")
            ang_err = float("nan")

        events.append(
            Event(
                event_id=event_id,
                energy_gev=float(muons["energy_gev"][event_id]),
                theta_deg=float(muons["theta_deg"][event_id]),
                phi_deg=float(muons["phi_deg"][event_id]),
                x_cm=float(muons["x_cm"][event_id]),
                y_cm=float(muons["y_cm"][event_id]),
                z_cm=float(muons["z_cm"][event_id]),
                dx=float(muons["dx"][event_id]),
                dy=float(muons["dy"][event_id]),
                dz=float(muons["dz"][event_id]),
                weight=float(muons["weight"][event_id]),
                n_hits=n_hits_event,
                crosses_all_layers=crosses_all_layers,
                triggered=triggered,
                total_edep_mev=float(total_edep_mev),
                total_n_fired=int(total_n_fired),
                theta_reco_deg=theta_reco,
                phi_reco_deg=phi_reco,
                angular_error_deg=ang_err,
                track_chi2=chi2_reco,
                stopped_in_lead=stopped_in_lead,
            )
        )

    n_triggered = sum(1 for event in events if event.triggered)
    n_cross_all = sum(1 for event in events if event.crosses_all_layers)
    n_trigger_cross = sum(1 for event in events if event.triggered and event.crosses_all_layers)

    overall_eff = float(n_triggered / n_events) if n_events > 0 else None
    overall_eff_err = _binomial_uncertainty(n_triggered, n_events)
    trigger_eff = float(n_trigger_cross / n_cross_all) if n_cross_all > 0 else None
    trigger_eff_err = _binomial_uncertainty(n_trigger_cross, n_cross_all)

    source_kind = str(config["source"]["kind"]).lower()
    weighted_rate_hz = (
        float(sum(event.weight for event in events if event.triggered))
        if source_kind == "cosmic"
        else None
    )
    expected_rate = muons.get("expected_rate_hz")
    rate_err_hz = (
        float(expected_rate * overall_eff_err)
        if (source_kind == "cosmic" and expected_rate is not None and overall_eff_err is not None)
        else None
    )

    total_volume_cm3 = float(sum(element_volume_cm3(box) for box in boxes))
    n_sipm = int(sum(len(box.sipm_positions) for box in boxes))
    hit_n_pe = [float(hit.n_pe) for hit in hits]
    hit_n_fired = [float(hit.n_fired) for hit in hits]
    event_total_edep = [event.total_edep_mev for event in events if event.n_hits > 0]
    reco_errors = [e.angular_error_deg for e in events if not np.isnan(e.angular_error_deg)]
    first_kind = str(config["detector"]["layers"][0].get("kind", "bars")).lower()

    summary: dict[str, Any] = {
        "version": __version__,
        "geometry_kind": first_kind,
        "n_events": int(n_events),
        "n_boxes": len(boxes),
        "n_sipm": n_sipm,
        "scintillator_volume_cm3": total_volume_cm3,
        "n_hits": len(box_edep_values),
        "n_channel_hits": len(hits),
        "n_cross_all_layers": int(n_cross_all),
        "n_triggered": int(n_triggered),
        "n_trigger_cross_all": int(n_trigger_cross),
        "n_tracks_reconstructed": len(reco_errors),
        "n_stopped_in_lead": int(n_stopped_in_lead),
        "lead_shield_enabled": bool(lead_shield.enabled),
        "lead_thickness_cm": float(lead_shield.thickness_cm) if lead_shield.enabled else 0.0,
        "tracking_efficiency": (
            float(len(reco_errors) / n_triggered) if n_triggered > 0 else None
        ),
        "mean_angular_resolution_deg": (
            float(np.mean(reco_errors)) if reco_errors else None
        ),
        "trigger_efficiency": trigger_eff,
        "trigger_efficiency_uncertainty": trigger_eff_err,
        "overall_efficiency": overall_eff,
        "overall_efficiency_uncertainty": overall_eff_err,
        "weighted_rate_hz": weighted_rate_hz,
        "rate_uncertainty_hz": rate_err_hz,
        "source_rate_hz": expected_rate,
        "mean_edep_mev_per_box_hit": _mean_or_none(box_edep_values),
        "mean_n_pe_per_channel": _mean_or_none(hit_n_pe),
        "mean_n_fired_per_channel": _mean_or_none(hit_n_fired),
        "mean_total_edep_mev": _mean_or_none(event_total_edep),
        "seed": seed,
        "source_kind": source_kind,
        "material": material.name,
        "layers": [
            {
                "name": str(layer["name"]),
                "kind": str(layer["kind"]),
                "z_cm": float(layer["z_cm"]),
            }
            for layer in config["detector"]["layers"]
        ],
        "trigger": {
            "min_layers": int(trigger_config["min_layers"]),
            "threshold_pe": float(trigger_config["threshold_pe"]),
            "window_ns": float(trigger_config["window_ns"]),
        },
        "sipm": {
            "pde": float(sipm_config["pde"]),
            "microcells": int(sipm_config["microcells"]),
            "crosstalk": float(sipm_config["crosstalk"]),
            "dcr_hz": float(sipm_config["dcr_hz"]),
        },
        "light": {
            "coupling_efficiency": coupling,
        },
        "energy_loss": {
            "model": loss_model,
            "straggling_fraction": straggling,
        },
    }

    return {
        "events": events,
        "hits": hits,
        "boxes": boxes,
        "config": config,
        "summary": summary,
    }
