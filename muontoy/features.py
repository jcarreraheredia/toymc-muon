"""Extractor de 16 observables físicos para supresión de fondo en muografía volcánica.

Inspirado en Galgóczi et al. (2024, ML: Science and Technology 5, 035032):
combina información geométrica/tracking, ángulo de quiebre (kink) a través de
las placas de plomo, topología/multiplicidad por capa, calorimetría/fotoelectrones
y Tiempo de Vuelo (ToF) con signo.
"""

from __future__ import annotations

from typing import Any

import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "chi2_3d",
    "chi2_xz",
    "chi2_yz",
    "kink_angle_deg",
    "n_fired_layers",
    "layer_span",
    "mean_layer_multiplicity",
    "max_layer_multiplicity",
    "total_edep_mev",
    "edep_asymmetry",
    "edep_std_mev",
    "pe_total",
    "pe_ratio_max_min",
    "tof_signed_ns",
    "tof_significance",
    "theta_reco_deg",
)

SUBTYPE_NAMES: dict[int, str] = {
    0: "signal_volcano_muon",
    1: "soft_scattered_muon",
    2: "backward_sky_muon",
    3: "gamma_compton_em",
    4: "accidental_sipm_noise",
}

SUBTYPE_LABELS_ES: dict[str, str] = {
    "signal_volcano_muon": "Señal: muón volcánico",
    "soft_scattered_muon": "Muón blando / dispersado",
    "backward_sky_muon": "Muón cielo / espalda",
    "gamma_compton_em": "Gamma Compton / EM blando",
    "accidental_sipm_noise": "Coincidencia accidental SiPM",
}


def _weighted_layer_centroids(
    hits: list[Any],
    boxes_by_id: dict[int, Any] | None,
) -> list[tuple[float, float, float, float]]:
    """Devuelve lista de `(z_cm, x_cm, y_cm, peso_w)` ponderada por `n_fired` por capa."""
    per_layer: dict[int, dict[str, float]] = {}
    for h in hits:
        nf = float(getattr(h, "n_fired", 0))
        if nf <= 0.0:
            continue
        li = int(h.layer_index)
        x = float(h.x_cm)
        y = float(h.y_cm)
        z = float(h.z_cm)
        if boxes_by_id and int(h.box_id) in boxes_by_id:
            b = boxes_by_id[int(h.box_id)]
            c = b.center
            z = float(c[2])
        rec = per_layer.setdefault(li, {"w": 0.0, "xw": 0.0, "yw": 0.0, "zw": 0.0})
        rec["w"] += nf
        rec["xw"] += nf * x
        rec["yw"] += nf * y
        rec["zw"] += nf * z

    centroids: list[tuple[float, float, float, float]] = []
    for li in sorted(per_layer.keys()):
        rec = per_layer[li]
        w = max(rec["w"], 1e-6)
        centroids.append((rec["zw"] / w, rec["xw"] / w, rec["yw"] / w, w))
    return centroids


def _fit_segment_dir(points: list[tuple[float, float, float, float]]) -> np.ndarray | None:
    """Ajusta vector director 3D (x(z), y(z)) desde >=2 centroides de capa."""
    if len(points) < 2:
        return None
    zs = np.array([p[0] for p in points], dtype=float)
    xs = np.array([p[1] for p in points], dtype=float)
    ys = np.array([p[2] for p in points], dtype=float)
    if float(np.ptp(zs)) < 1e-3:
        return None
    z_mean = float(np.mean(zs))
    dz = zs - z_mean
    denom = float(np.sum(dz * dz))
    if denom <= 1e-9:
        return None
    mx = float(np.sum(dz * (xs - np.mean(xs))) / denom)
    my = float(np.sum(dz * (ys - np.mean(ys))) / denom)
    vec = np.array([mx, my, -1.0], dtype=float)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else None


def compute_front_rear_kink_deg(
    hits: list[Any],
    boxes_by_id: dict[int, Any] | None = None,
    split_z_cm: float | None = None,
) -> float:
    """Calcula el ángulo de quiebre (kink) en grados entre mitad frontal y trasera."""
    pts = _weighted_layer_centroids(hits, boxes_by_id)
    if len(pts) < 3:
        return 35.0
    if split_z_cm is None:
        zs = [p[0] for p in pts]
        split_z_cm = 0.5 * (min(zs) + max(zs))

    front = [p for p in pts if p[0] > split_z_cm]
    rear = [p for p in pts if p[0] <= split_z_cm]
    # Con exactamente 3 capas, usar el par superior vs. el par inferior compartiendo la central
    if len(front) < 2 or len(rear) < 2:
        pts_sorted = sorted(pts, key=lambda p: -p[0])
        mid = len(pts_sorted) // 2
        front = pts_sorted[: max(mid, 2)]
        rear = pts_sorted[max(len(pts_sorted) - 2, 1) :]

    d_front = _fit_segment_dir(front)
    d_rear = _fit_segment_dir(rear)
    if d_front is None or d_rear is None:
        return 35.0

    cos_ang = float(np.clip(np.dot(d_front, d_rear), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_ang)))


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
    except Exception:
        return default
    return out if np.isfinite(out) else default


def extract_event_features(
    event: Any,
    hits: list[Any],
    track: Any | None,
    boxes_by_id: dict[int, Any] | None = None,
    expected_tof_ns: float = 1.5,
    sigma_tof_ns: float = 0.424,
    split_z_cm: float | None = None,
) -> np.ndarray:
    """Devuelve vector `float32` de 16 features físicas finitas para un evento."""

    if track is not None:
        chi2_3d = min(max(_safe_float(getattr(track, "chi2", 50.0), 50.0), 0.0), 200.0)
        chi2_xz = min(max(_safe_float(getattr(track, "chi2_x", chi2_3d * 0.5), chi2_3d * 0.5), 0.0), 200.0)
        chi2_yz = min(max(_safe_float(getattr(track, "chi2_y", chi2_3d * 0.5), chi2_3d * 0.5), 0.0), 200.0)
        theta_reco = _safe_float(getattr(track, "theta_deg", getattr(event, "theta_deg", 0.0)), 0.0)
    else:
        chi2_3d = 60.0
        chi2_xz = 30.0
        chi2_yz = 30.0
        theta_reco = _safe_float(getattr(event, "theta_reco_deg", getattr(event, "theta_deg", 0.0)), 0.0)

    kink_deg = compute_front_rear_kink_deg(hits, boxes_by_id=boxes_by_id, split_z_cm=split_z_cm)

    layer_edeps: dict[int, float] = {}
    layer_boxes: dict[int, set[int]] = {}
    layer_pes: dict[int, float] = {}
    layer_times: dict[int, float] = {}

    for h in hits:
        li = int(h.layer_index)
        nf = float(getattr(h, "n_fired", 0.0))
        ed = max(_safe_float(getattr(h, "edep_mev", 0.0), 0.0), 0.0)
        layer_edeps[li] = layer_edeps.get(li, 0.0) + ed
        if nf > 0.0:
            layer_boxes.setdefault(li, set()).add(int(h.box_id))
            if nf > layer_pes.get(li, 0.0):
                layer_pes[li] = nf
                layer_times[li] = _safe_float(getattr(h, "time_ns", 0.0), 0.0)

    fired_layers = sorted(layer_pes.keys())
    n_fired_layers = float(len(fired_layers))
    layer_span = float(max(fired_layers) - min(fired_layers)) if len(fired_layers) >= 2 else 0.0

    mults = [float(len(layer_boxes[li])) for li in fired_layers]
    mean_mult = float(np.mean(mults)) if mults else 0.0
    max_mult = float(np.max(mults)) if mults else 0.0

    # Energías por capa (mitad frontal vs trasera)
    if boxes_by_id:
        all_z = [float(b.center[2]) for b in boxes_by_id.values()]
        mid_idx = 2.0
        if all_z and split_z_cm is None:
            split_z_cm = 0.5 * (min(all_z) + max(all_z))
    else:
        mid_idx = 2.0

    e_front = 0.0
    e_back = 0.0
    for li, ed in layer_edeps.items():
        if li < mid_idx:
            e_front += ed
        else:
            e_back += ed

    total_edep = max(_safe_float(getattr(event, "total_edep_mev", e_front + e_back), e_front + e_back), 0.0)
    edep_asym = float((e_front - e_back) / (e_front + e_back + 1e-6))
    edep_vals = [layer_edeps[li] for li in fired_layers] if fired_layers else [0.0]
    edep_std = float(np.std(edep_vals)) if len(edep_vals) >= 2 else 0.0

    pe_vals = list(layer_pes.values())
    pe_total = float(sum(pe_vals))
    pe_ratio = float(max(pe_vals) / (min(pe_vals) + 1.0)) if pe_vals else 1.0
    pe_ratio = float(min(pe_ratio, 100.0))

    # ToF con signo entre la primera y última capa activa
    tof_signed = _safe_float(getattr(event, "delta_t_tof_ns", float("nan")), float("nan"))
    if not np.isfinite(tof_signed):
        if len(fired_layers) >= 2:
            li_min = fired_layers[0]
            li_max = fired_layers[-1]
            tof_signed = float(layer_times[li_max] - layer_times[li_min])
        else:
            tof_signed = 0.0
    tof_signed = float(np.clip(tof_signed, -40.0, 40.0))
    sig_denom = max(float(sigma_tof_ns), 1e-3)
    tof_sig = float(np.clip((tof_signed - float(expected_tof_ns)) / sig_denom, -40.0, 40.0))

    return np.array(
        [
            chi2_3d,
            chi2_xz,
            chi2_yz,
            kink_deg,
            n_fired_layers,
            layer_span,
            mean_mult,
            max_mult,
            total_edep,
            edep_asym,
            edep_std,
            pe_total,
            pe_ratio,
            tof_signed,
            tof_sig,
            theta_reco,
        ],
        dtype=np.float32,
    )
