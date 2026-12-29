"""Bucle principal de simulación para la rama volcano-ml.

Soporta las 6 geometrías de centelladores, placas de plomo múltiples (con avance
exacto hasta z = z_Pb sin artefacto de pivote), fondo ambiental volcánico,
muografía volcánica (escalar o 3D heterogénea), ToF y filtrado PyTorch ML.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from tqdm import tqdm

from . import __version__
from .background import generate_environmental_noise
from .energy_loss import deposit_energy
from .geometry import build_detector, element_volume_cm3, ray_element_path
from .light import collect_photons, collection_efficiency, photons_produced
from .materials import get_material
from .ml import MLMuonFilter
from .shield import LeadPlate, LeadShield
from .sipm import detect
from .source import generate_muons, telescope_frame_basis
from .tracking import opening_angle_deg, reconstruct_track
from .trigger import evaluate_trigger
from .volcano import (
    TimeOfFlightFilter,
    calculate_rock_opacity,
    load_volcano_model,
    propagate_muon_through_rock,
)


@dataclass
class Event:
    """Información de verdad de un muón y resultado del trigger."""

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
    ml_passed: bool = True
    ml_muon_prob: float = 1.0
    stopped_in_lead: bool = False
    tof_direction: str = "FORWARD"
    delta_t_tof_ns: float = float("nan")
    absorbed_in_volcano: bool = False
    rock_path_m: float = 0.0
    rock_opacity_mwe: float = 0.0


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


def _advance_to_plate(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    plate: LeadPlate,
    c_cm_ns: float,
) -> tuple[np.ndarray, float]:
    """Avanza el origen del rayo hasta la intersección exacta con `z = plate.z_cm`."""
    dz = float(ray_dir[2])
    if abs(dz) < 1e-12:
        return ray_origin, 0.0
    t_hit = (plate.z_cm - float(ray_origin[2])) / dz
    if t_hit <= 0.0:
        return ray_origin, 0.0
    return ray_origin + ray_dir * t_hit, float(t_hit / c_cm_ns)


def simulate(
    config: dict[str, Any],
    n_events: int | None = None,
    seed: int | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Ejecuta la simulación completa y devuelve eventos, hits y resumen."""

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
    layer_kinds = sorted({str(layer.get("kind", "bars")).lower() for layer in config["detector"]["layers"]})
    geometry_kind = layer_kinds[0] if len(layer_kinds) == 1 else "mixed"
    n_layers = len(layer_names)
    sipm_config = config["sipm"]
    trigger_config = config["trigger"]
    coupling = float(config["light"]["coupling_efficiency"])
    straggling = float(config["energy_loss"]["straggling_fraction"])
    loss_model = str(config.get("energy_loss", {}).get("model", "constant")).lower()
    sigma_time_ns = float(sipm_config["sigma_time_ns"])

    c_cm_ns = 29.9792458
    v_group_cm_ns = c_cm_ns / material.refractive_index

    events: list[Event] = []
    hits: list[Hit] = []
    box_edep_values: list[float] = []

    lead_shield = LeadShield(config.get("lead_shield", {}))
    ml_filter = MLMuonFilter(config.get("ml_filter", {}))
    env_config = config.get("environmental_background", {})
    altitude_m = float(muons.get("altitude_m", config.get("source", {}).get("altitude_m", 0.0)))

    volcano_cfg = config.get("volcano_mode", {})
    volcano_enabled = bool(volcano_cfg.get("enabled", False))
    rock_path_m = float(volcano_cfg.get("rock_path_m", 800.0))
    rock_density = float(volcano_cfg.get("rock_density_g_cm3", 2.65))
    volcano_model_type = str(volcano_cfg.get("model_type", "scalar")).lower()
    stochastic_rock = bool(volcano_cfg.get("stochastic_rock_loss", True))
    volcano_tilt_deg = float(volcano_cfg.get("tilt_deg", 12.0))
    volcano_tilt_rad = float(np.radians(volcano_tilt_deg))
    detector_pos_m = np.asarray(volcano_cfg.get("detector_position_m", [-2300.0, 0.0, 1050.0]), dtype=float)
    volcano_model_3d = None
    tel_basis = None
    opacity_result = None
    if volcano_enabled:
        if volcano_model_type != "scalar":
            volcano_model_3d = load_volcano_model(volcano_cfg)
            tel_basis = telescope_frame_basis(volcano_tilt_deg)
            ref_dir = np.array([np.cos(volcano_tilt_rad), 0.0, np.sin(volcano_tilt_rad)], dtype=float)
            ref_op = volcano_model_3d.ray_opacity(detector_pos_m, ref_dir)
            opacity_result = calculate_rock_opacity(
                max(ref_op["path_length_m"], 0.0),
                density_g_cm3=ref_op["mean_density_g_cm3"] if ref_op["mean_density_g_cm3"] > 0 else rock_density,
            )
        else:
            opacity_result = calculate_rock_opacity(rock_path_m, density_g_cm3=rock_density)

    all_z = [float(b.center[2]) for b in boxes]
    detector_depth_cm = float(max(all_z) - min(all_z)) if all_z else 60.0
    split_z_cm = 0.5 * (max(all_z) + min(all_z)) if all_z else 0.0
    tof_filter_enabled = bool(volcano_cfg.get("tof_filter", True)) if volcano_enabled else False
    fast_output_ps = float(volcano_cfg.get("fast_output_ps", 300.0))
    tof_filter = TimeOfFlightFilter(distance_layers_cm=max(detector_depth_cm, 10.0), sigma_timing_ps=fast_output_ps)

    n_stopped_in_lead = 0
    n_rejected_by_ml = 0
    n_absorbed_in_volcano = 0
    n_rejected_by_tof = 0
    boxes_down = sorted(boxes, key=lambda b: -float(b.center[2]))
    boxes_up = sorted(boxes, key=lambda b: float(b.center[2]))
    plates_down = sorted(lead_shield.plates, key=lambda p: -p.z_cm)
    plates_up = sorted(lead_shield.plates, key=lambda p: p.z_cm)

    iterator = tqdm(range(n_events), desc="Simulando", unit="evt", disable=not show_progress)

    for event_id in iterator:
        ray_origin = np.array(
            [
                muons["x_cm"][event_id],
                muons["y_cm"][event_id],
                muons["z_cm"][event_id],
            ],
            dtype=float,
        )
        ray_dir = np.array(
            [
                muons["dx"][event_id],
                muons["dy"][event_id],
                muons["dz"][event_id],
            ],
            dtype=float,
        )
        dir_norm = float(np.linalg.norm(ray_dir))
        if dir_norm > 0:
            ray_dir = ray_dir / dir_norm

        going_down = float(ray_dir[2]) <= 0.0
        ordered_boxes = boxes_down if going_down else boxes_up
        ordered_plates = plates_down if going_down else plates_up
        next_plate_idx = 0

        remaining_mev = float(muons["energy_gev"][event_id]) * 1000.0
        absorbed_in_volcano = False
        event_rock_path_m = rock_path_m if volcano_enabled else 0.0
        event_rock_opacity_mwe = opacity_result.opacity_mwe if opacity_result else 0.0

        if volcano_enabled:
            if volcano_model_3d is not None:
                if "los_dx" in muons:
                    los_dir = np.array(
                        [
                            muons["los_dx"][event_id],
                            muons["los_dy"][event_id],
                            muons["los_dz"][event_id],
                        ],
                        dtype=float,
                    )
                elif tel_basis is not None:
                    e_x, e_y, e_z = tel_basis
                    los_dir = -(ray_dir[0] * e_x + ray_dir[1] * e_y + ray_dir[2] * e_z)
                else:
                    los_dir = np.array([np.cos(volcano_tilt_rad), 0.0, np.sin(volcano_tilt_rad)], dtype=float)
                op = volcano_model_3d.ray_opacity(detector_pos_m, los_dir)
                event_rock_path_m = op["path_length_m"]
                event_rock_opacity_mwe = op["opacity_mwe"]
                e_out_gev, absorbed_in_volcano, _sigma_rock = propagate_muon_through_rock(
                    float(muons["energy_gev"][event_id]),
                    op["opacity_g_cm2"],
                    rng,
                    stochastic=stochastic_rock,
                )
                if absorbed_in_volcano:
                    n_absorbed_in_volcano += 1
                    remaining_mev = 0.0
                else:
                    remaining_mev = e_out_gev * 1000.0
            elif opacity_result is not None:
                if float(muons["energy_gev"][event_id]) < opacity_result.min_energy_gev:
                    absorbed_in_volcano = True
                    n_absorbed_in_volcano += 1
                    remaining_mev = 0.0

        layer_paths = np.zeros(n_layers, dtype=float)
        layer_nfired = np.zeros(n_layers, dtype=int)
        layer_times = np.full(n_layers, np.inf, dtype=float)
        total_edep_mev = 0.0
        total_n_fired = 0
        n_hits_event = 0
        event_hits: list[Hit] = []

        stopped_in_lead = False
        elapsed_flight_ns = 0.0

        for box in ordered_boxes:
            if remaining_mev <= 0.0:
                break

            # Avanzar exactamente hasta cada placa de plomo ubicada antes de este elemento
            while lead_shield.enabled and next_plate_idx < len(ordered_plates):
                plate = ordered_plates[next_plate_idx]
                box_z = float(box.center[2])
                crossed = (box_z < plate.z_cm) if going_down else (box_z > plate.z_cm)
                if not crossed:
                    break
                ray_origin, dt_ns = _advance_to_plate(ray_origin, ray_dir, plate, c_cm_ns)
                elapsed_flight_ns += dt_ns
                remaining_mev, ray_dir, stopped_in_lead = lead_shield.interact_plate(
                    plate, remaining_mev, ray_dir, rng
                )
                next_plate_idx += 1
                if stopped_in_lead:
                    remaining_mev = 0.0
                    n_stopped_in_lead += 1
                    break

            if stopped_in_lead or remaining_mev <= 0.0:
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

            hit_point = ray_origin + ray_dir * (0.5 * (t_enter + t_exit))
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
                result = detect(int(n_collected), sipm_config, rng)
                distance_cm = float(np.linalg.norm(hit_point - sipm_position))
                flight_time_ns = elapsed_flight_ns + float(np.linalg.norm(hit_point - ray_origin)) / c_cm_ns
                time_jitter = (fast_output_ps * 1e-3) if (volcano_enabled and tof_filter_enabled) else sigma_time_ns
                time_ns = (
                    flight_time_ns
                    + distance_cm / v_group_cm_ns
                    + float(rng.exponential(material.decay_time_ns))
                    + float(rng.normal(0.0, time_jitter))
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
                    n_pe=int(result["n_pe"]),
                    n_dark=int(result["n_dark"]),
                    n_xt=int(result["n_xt"]),
                    n_fired=int(result["n_fired"]),
                    charge_pc=float(result["charge_pc"]),
                    time_ns=float(time_ns),
                    x_cm=float(hit_point[0]),
                    y_cm=float(hit_point[1]),
                    z_cm=float(hit_point[2]),
                    n_ap=int(result.get("n_ap", 0)),
                )
                hits.append(hit_item)
                event_hits.append(hit_item)

                total_n_fired += int(result["n_fired"])
                if int(result["n_fired"]) > layer_nfired[box.layer_index]:
                    layer_nfired[box.layer_index] = int(result["n_fired"])
                    layer_times[box.layer_index] = time_ns

        # Ruido accidental en canales no impactados durante la ventana de coincidencia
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

        # Radiación ambiental natural (gammas volcánicos Compton con atenuación por z)
        if env_config.get("enabled", False):
            trig_win_ns = float(trigger_config.get("window_ns", 20.0))
            gamma_impacts = generate_environmental_noise(
                boxes,
                window_ns=trig_win_ns,
                config=env_config,
                rng=rng,
                lead_shield_attenuation=lead_shield,
                altitude_m=altitude_m,
            )
            for g in gamma_impacts:
                g_box = g["box"]
                g_edep = float(g["edep_mev"])
                g_time = float(g["time_ns"])
                n_ph_g = photons_produced(g_edep, material, rng)
                hit_p = g_box.center
                effs_g = [
                    collection_efficiency(g_box, hit_p, pos, material, coupling)
                    for pos in g_box.sipm_positions
                ]
                collected_g = collect_photons(n_ph_g, effs_g, rng)
                for sipm_i, (pos_s, n_col_g) in enumerate(zip(g_box.sipm_positions, collected_g)):
                    res_g = detect(int(n_col_g), sipm_config, rng, window_ns=trig_win_ns)
                    if int(res_g["n_fired"]) > 0:
                        g_hit = Hit(
                            event_id=event_id,
                            box_id=g_box.id,
                            layer=g_box.layer,
                            layer_index=g_box.layer_index,
                            bar_index=g_box.bar_index,
                            sipm_index=sipm_i,
                            path_cm=0.5,
                            edep_mev=g_edep,
                            n_photons=int(n_ph_g),
                            n_collected=int(n_col_g),
                            n_pe=int(res_g["n_pe"]),
                            n_dark=int(res_g["n_dark"]),
                            n_xt=int(res_g["n_xt"]),
                            n_fired=int(res_g["n_fired"]),
                            charge_pc=float(res_g["charge_pc"]),
                            time_ns=g_time,
                            x_cm=float(pos_s[0]),
                            y_cm=float(pos_s[1]),
                            z_cm=float(pos_s[2]),
                            n_ap=int(res_g.get("n_ap", 0)),
                        )
                        hits.append(g_hit)
                        event_hits.append(g_hit)
                        total_n_fired += int(res_g["n_fired"])
                        total_edep_mev += g_edep
                        n_hits_event += 1
                        if int(res_g["n_fired"]) > layer_nfired[g_box.layer_index]:
                            layer_nfired[g_box.layer_index] = int(res_g["n_fired"])
                            layer_times[g_box.layer_index] = g_time

        crosses_all_layers = bool(np.all(layer_paths > 0.0))
        triggered = evaluate_trigger(layer_nfired, layer_times, trigger_config)

        tof_direction = "FORWARD"
        delta_t_tof = float("nan")
        if layer_times[0] < np.inf and layer_times[n_layers - 1] < np.inf:
            delta_t_tof = float(layer_times[n_layers - 1] - layer_times[0])
            tof_dir = tof_filter.classify_direction(layer_times[0], layer_times[n_layers - 1])
            tof_direction = (
                "FORWARD"
                if tof_dir == "FORWARD_VOLCANO"
                else ("BACKWARD" if tof_dir == "BACKWARD_SKY" else "AMBIGUOUS")
            )
            if volcano_enabled and tof_filter_enabled and tof_dir == "BACKWARD_SKY":
                if triggered:
                    triggered = False
                    n_rejected_by_tof += 1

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

        event_item = Event(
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
            tof_direction=tof_direction,
            delta_t_tof_ns=delta_t_tof,
            absorbed_in_volcano=absorbed_in_volcano,
            rock_path_m=event_rock_path_m,
            rock_opacity_mwe=event_rock_opacity_mwe,
        )

        try:
            ml_passed, ml_prob = ml_filter.evaluate_event(
                event_item,
                event_hits,
                track,
                boxes_by_id=boxes_by_id,
                expected_tof_ns=tof_filter.expected_tof_ns,
                sigma_tof_ns=tof_filter.sigma_tof_ns,
                split_z_cm=split_z_cm,
            )
        except TypeError:
            ml_passed, ml_prob = ml_filter.evaluate_event(event_item, event_hits, track)
        event_item.ml_passed = ml_passed
        event_item.ml_muon_prob = ml_prob

        if ml_filter.enabled and triggered and not ml_passed:
            n_rejected_by_ml += 1

        events.append(event_item)

    n_triggered = sum(1 for event in events if event.triggered)
    n_cross_all = sum(1 for event in events if event.crosses_all_layers)
    n_trigger_cross = sum(
        1 for event in events if event.triggered and event.crosses_all_layers
    )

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

    summary: dict[str, Any] = {
        "version": __version__,
        "geometry_kind": geometry_kind,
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
        "n_rejected_by_ml": int(n_rejected_by_ml),
        "n_absorbed_in_volcano": int(n_absorbed_in_volcano),
        "n_rejected_by_tof": int(n_rejected_by_tof),
        "volcano_mode_enabled": bool(volcano_enabled),
        "volcano_model_type": volcano_model_type if volcano_enabled else "none",
        "volcano_rock_path_m": float(rock_path_m) if volcano_enabled else 0.0,
        "volcano_e_min_gev": float(opacity_result.min_energy_gev) if opacity_result else 0.0,
        "tof_filter_enabled": bool(tof_filter_enabled),
        "tof_fast_output_ps": float(fast_output_ps),
        "tof_rejection_factor": float(tof_filter.backward_rejection_factor()) if volcano_enabled else 0.0,
        "lead_shield_enabled": bool(lead_shield.enabled),
        "lead_thickness_cm": float(lead_shield.thickness_cm) if lead_shield.enabled else 0.0,
        "lead_n_plates": int(lead_shield.n_plates),
        "ml_filter_enabled": bool(ml_filter.enabled),
        "ml_model_loaded": str(getattr(ml_filter, "loaded_model_kind", "legacy")),
        "environmental_background_enabled": bool(env_config.get("enabled", False)),
        "volcanic_environment": str(env_config.get("environment", "cotopaxi")),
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
        "source_rate_hz": muons["expected_rate_hz"],
        "mean_edep_mev_per_box_hit": _mean_or_none(box_edep_values),
        "mean_n_pe_per_channel": _mean_or_none(hit_n_pe),
        "mean_n_fired_per_channel": _mean_or_none(hit_n_fired),
        "mean_total_edep_mev": _mean_or_none(event_total_edep),
        "seed": seed,
        "source_kind": source_kind,
        "flux_model": str(config["source"].get("flux_model", "cos_power")).lower(),
        "altitude_m": float(altitude_m),
        "altitude_muon_factor": float(muons.get("altitude_muon_factor", 1.0)),
        "altitude_em_factor": float(muons.get("altitude_em_factor", 1.0)),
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
