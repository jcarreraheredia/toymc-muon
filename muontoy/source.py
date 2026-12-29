"""Generación de muones: flujo cósmico (cos^n o Guan-2015 continuo) o haz.

Modos disponibles para `source.kind = "cosmic"`:
1. `flux_model = "cos_power"` (clásico):
       I(theta) ∝ cos^n(theta),   E ~ power_law(e_min, e_max, alpha)
   con muestreo por CDF inversa independiente en theta y E.
2. `flux_model = "guan2015"` (continuo acoplado E–theta):
   Parametrización de Gaisser modificada por Guan et al. (2015, arXiv:1509.06176),
   válida para ángulos casi horizontales (curvatura terrestre vía cos(theta*))
   y bajas energías (decaimiento de muones en vuelo).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import detector_bounds

# Parámetros de Guan et al. (2015), arXiv:1509.06176
GUAN_P1 = 0.102573
GUAN_P2 = -0.068287
GUAN_P3 = 0.958633
GUAN_P4 = 0.0407253
GUAN_P5 = 0.817285


def telescope_frame_basis(tilt_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Base ortonormal `(e_x, e_y, e_z)` del telescopio inclinado hacia el volcán.

    `e_z` apunta desde el detector hacia el volcán a una elevación `tilt_deg` sobre la
    horizontal (acimut 0° = +X), `e_y` apunta hacia +Y y `e_x` completa la terna derecha.
    """
    t = float(np.radians(tilt_deg))
    e_z = np.array([np.cos(t), 0.0, np.sin(t)], dtype=float)
    e_y = np.array([0.0, 1.0, 0.0], dtype=float)
    e_x = np.array([np.sin(t), 0.0, -np.cos(t)], dtype=float)
    return e_x, e_y, e_z


def modified_cos_theta_star(cos_theta: np.ndarray | float) -> np.ndarray:
    """Calcula cos(theta*) corregido por curvatura terrestre (Guan et al., 2015)."""
    ct = np.clip(np.asarray(cos_theta, dtype=float), 0.0, 1.0)
    num = (
        ct * ct
        + GUAN_P1**2
        + GUAN_P2 * np.power(ct, GUAN_P3)
        + GUAN_P4 * np.power(ct, GUAN_P5)
    )
    den = 1.0 + GUAN_P1**2 + GUAN_P2 + GUAN_P4
    return np.sqrt(np.clip(num / den, 1e-8, 1.0))


def altitude_overburden_g_cm2(altitude_m: float) -> float:
    """Profundidad atmosférica barométrica aproximada [g/cm^2] según la altitud [m s.n.m.]."""
    h = float(np.clip(float(altitude_m), 0.0, 6000.0))
    return float(1033.0 * np.exp(-h / 8400.0))


def altitude_muon_flux_factor(
    altitude_m: float,
    energy_gev: np.ndarray | float = 3.0,
) -> np.ndarray | float:
    """Factor de escalamiento del flujo de muones con la altitud [m s.n.m.].

    Sigue la parametrización dependiente de la energía de Hebbeker & Timmermans (2002):
        L_mu(E) = 4900 + 750 * E [m],    I(h, E) / I(0, E) = exp(h / L_mu(E)).
    A nivel del mar (`altitude_m <= 0`) devuelve exactamente `1.0`.
    """
    h = float(np.clip(float(altitude_m), 0.0, 6000.0))
    is_scalar = np.ndim(energy_gev) == 0
    if h <= 0.0:
        return 1.0 if is_scalar else np.ones_like(np.asarray(energy_gev, dtype=float), dtype=float)
    e = np.maximum(np.asarray(energy_gev, dtype=float), 0.1)
    l_m = 4900.0 + 750.0 * e
    factor = np.exp(h / l_m)
    return float(factor) if is_scalar else factor


def altitude_em_background_factor(altitude_m: float) -> float:
    """Factor de crecimiento de la componente electromagnética blanda atmosférica.

    Con escala de atenuación atmosférica típica H_EM ~ 1900 m; vale exactamente `1.0`
    a nivel del mar.
    """
    h = float(np.clip(float(altitude_m), 0.0, 6000.0))
    if h <= 0.0:
        return 1.0
    return float(np.exp(h / 1900.0))


def guan2015_differential_flux(
    energy_gev: np.ndarray | float,
    cos_theta: np.ndarray | float,
    altitude_m: float = 0.0,
) -> np.ndarray:
    """Flujo diferencial dI/(dE dOmega) en cm^-2 s^-1 sr^-1 GeV^-1 (Guan et al., 2015)."""
    e = np.asarray(energy_gev, dtype=float)
    ct_star = modified_cos_theta_star(cos_theta)

    # Término de pérdida atmosférica / decaimiento de muones a baja energía
    e_safe = np.maximum(e, 1e-3)
    e_mod = e_safe * (1.0 + 3.64 / (e_safe * np.power(ct_star, 1.29)))

    term_pi = 1.0 / (1.0 + (1.1 * e_safe * ct_star) / 115.0)
    term_k = 0.054 / (1.0 + (1.1 * e_safe * ct_star) / 850.0)
    flux = 0.14 * np.power(e_mod, -2.7) * (term_pi + term_k)
    alt_factor = altitude_muon_flux_factor(altitude_m, e_safe)
    return np.where(e > 0.0, np.maximum(flux * alt_factor, 0.0), 0.0)


def sample_guan2015_muons(
    n_events: int,
    e_min_gev: float,
    e_max_gev: float,
    theta_min_deg: float,
    theta_max_deg: float,
    rng: np.random.Generator,
    azimuth_min_deg: float = 0.0,
    azimuth_max_deg: float = 360.0,
    n_e_bins: int = 250,
    n_ct_bins: int = 120,
    altitude_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Muestrea pares acoplados (E_GeV, theta_rad) mediante CDF 2D vectorizada.

    Integra en d(log E) y d(cos theta) usando:
        dI * dE * dOmega = dI * E * ln(10) * d(log10 E) * d(cos theta) * dphi.

    Devuelve:
        energy_gev: array (n_events,)
        theta_rad: array (n_events,)
        integrated_flux_cm2_s: flujo integral en cm^-2 s^-1 en el rango (E, theta, phi).
    """
    if n_events <= 0:
        raise ValueError("n_events debe ser positivo.")
    if e_min_gev <= 0 or e_max_gev <= e_min_gev:
        raise ValueError("Se requiere 0 < e_min_gev < e_max_gev.")

    th_min = np.radians(np.clip(theta_min_deg, 0.0, 89.99))
    th_max = np.radians(np.clip(theta_max_deg, 0.0, 90.0))
    if th_max <= th_min:
        raise ValueError("Se requiere theta_min_deg < theta_max_deg.")

    ct_low = float(np.cos(th_max))
    ct_high = float(np.cos(th_min))
    log_e_low = float(np.log10(e_min_gev))
    log_e_high = float(np.log10(e_max_gev))

    log_e_edges = np.linspace(log_e_low, log_e_high, n_e_bins + 1)
    ct_edges = np.linspace(ct_low, ct_high, n_ct_bins + 1)
    d_log_e = float(log_e_edges[1] - log_e_edges[0])
    d_ct = float(ct_edges[1] - ct_edges[0])

    log_e_centers = 0.5 * (log_e_edges[:-1] + log_e_edges[1:])
    ct_centers = 0.5 * (ct_edges[:-1] + ct_edges[1:])
    e_grid, ct_grid = np.meshgrid(np.power(10.0, log_e_centers), ct_centers, indexing="ij")

    d_phi = float(np.radians(max(azimuth_max_deg - azimuth_min_deg, 0.0)))
    # Jacobiano E * ln(10) para integrar sobre log10(E)
    cell_flux = guan2015_differential_flux(e_grid, ct_grid, altitude_m=altitude_m) * e_grid * np.log(10.0) * d_log_e * d_ct
    total_flux_per_rad = float(np.sum(cell_flux))
    integrated_flux_cm2_s = total_flux_per_rad * d_phi

    flat_prob = cell_flux.ravel()
    total = float(np.sum(flat_prob))
    if total <= 0.0:
        raise RuntimeError("La integral del flujo Guan-2015 es cero en el rango indicado.")
    cdf = np.cumsum(flat_prob / total)
    cdf[-1] = 1.0

    u = rng.random(n_events)
    idx = np.searchsorted(cdf, u, side="right")
    idx = np.clip(idx, 0, n_e_bins * n_ct_bins - 1)
    ie = idx // n_ct_bins
    ict = idx % n_ct_bins

    # Jitter uniforme continuo dentro de cada celda (sin artefactos discretos)
    log_e_samples = log_e_edges[ie] + rng.random(n_events) * d_log_e
    ct_samples = ct_edges[ict] + rng.random(n_events) * d_ct
    energy_gev = np.power(10.0, log_e_samples)
    theta_rad = np.arccos(np.clip(ct_samples, 0.0, 1.0))

    return energy_gev, theta_rad, float(integrated_flux_cm2_s)


def sample_cos_power_theta(
    cos_power: float,
    size: int | tuple[int, ...],
    rng: np.random.Generator,
) -> np.ndarray:
    """Muestrea theta (radianes) desde una distribución cos^n(theta)."""

    if cos_power < 0:
        raise ValueError("cos_power no puede ser negativo.")
    u = rng.random(size)
    cos_theta = u ** (1.0 / (cos_power + 1.0))
    return np.arccos(np.clip(cos_theta, 0.0, 1.0))


def sample_energy(
    source_config: dict[str, Any],
    size: int | tuple[int, ...],
    rng: np.random.Generator,
) -> np.ndarray:
    """Muestrea la energía del muón en GeV."""

    model = str(source_config["energy_model"]).lower()

    if model == "fixed":
        return np.full(size, float(source_config["beam_energy_gev"]), dtype=float)

    if model == "gaussian":
        mean = float(source_config["beam_energy_gev"])
        sigma = float(source_config["beam_sigma_energy_gev"])
        if sigma <= 0:
            return np.full(size, mean, dtype=float)
        values = rng.normal(mean, sigma, size)
        return np.clip(values, 0.05, None)

    if model == "power_law":
        alpha = float(source_config["energy_alpha"])
        e_min = float(source_config["e_min_gev"])
        e_max = float(source_config["e_max_gev"])
        u = rng.random(size)

        if abs(alpha - 1.0) < 1e-12:
            return e_min * (e_max / e_min) ** u

        exponent = 1.0 - alpha
        e_min_power = e_min**exponent
        e_max_power = e_max**exponent
        return (e_min_power + u * (e_max_power - e_min_power)) ** (1.0 / exponent)

    raise ValueError(f"Modelo de energía desconocido: {model!r}")


def generate_muons(
    config: dict[str, Any],
    boxes: list,
    n_events: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Genera las trayectorias iniciales de los muones.

    Devuelve un diccionario con posición inicial, dirección unitaria,
    energía y peso estadístico de cada evento.
    """

    source = config["source"]
    kind = str(source["kind"]).lower()
    flux_model = str(source.get("flux_model", "cos_power")).lower()
    bounds = detector_bounds(boxes)

    center_x = 0.5 * (bounds["xmin"] + bounds["xmax"])
    center_y = 0.5 * (bounds["ymin"] + bounds["ymax"])
    z_top = bounds["zmax"] + float(source["distance_cm"])

    los_dx: np.ndarray | None = None
    los_dy: np.ndarray | None = None
    los_dz: np.ndarray | None = None
    volcano_cfg = config.get("volcano_mode", {})
    volcano_enabled = bool(volcano_cfg.get("enabled", False))
    altitude_m = float(source.get("altitude_m", 0.0))
    alt_muon_factor = 1.0
    alt_em_factor = altitude_em_background_factor(altitude_m)

    if kind == "cosmic":
        area_x, area_y = (float(value) for value in source["area_cm"])
        amin = float(source.get("azimuth_min_deg", 0.0))
        amax = float(source.get("azimuth_max_deg", 360.0))

        if flux_model == "guan2015":
            zmin = float(source.get("zenith_min_deg", 0.0))
            zmax = float(source.get("zenith_max_deg", 89.5))
            energy_gev, theta, integrated_flux_cm2_s = sample_guan2015_muons(
                n_events=n_events,
                e_min_gev=float(source["e_min_gev"]),
                e_max_gev=float(source["e_max_gev"]),
                theta_min_deg=zmin,
                theta_max_deg=zmax,
                rng=rng,
                azimuth_min_deg=amin,
                azimuth_max_deg=amax,
                altitude_m=altitude_m,
            )
            e_ref = float(np.median(energy_gev))
            alt_muon_factor = float(altitude_muon_flux_factor(altitude_m, e_ref))
            phi = rng.uniform(np.radians(amin), np.radians(amax), n_events)
            expected_rate_hz = float(integrated_flux_cm2_s * area_x * area_y)
            weights = np.full(n_events, expected_rate_hz / n_events, dtype=float)

            # Vector línea de visión del detector hacia el cielo (coordenadas volcán)
            los_dx = np.sin(theta) * np.cos(phi)
            los_dy = np.sin(theta) * np.sin(phi)
            los_dz = np.cos(theta)

            if volcano_enabled:
                # Rotar -u_los al marco local del telescopio inclinado hacia el volcán
                e_x, e_y, e_z = telescope_frame_basis(float(volcano_cfg.get("tilt_deg", 12.0)))
                dx = -(los_dx * e_x[0] + los_dy * e_x[1] + los_dz * e_x[2])
                dy = -(los_dx * e_y[0] + los_dy * e_y[1] + los_dz * e_y[2])
                dz = -(los_dx * e_z[0] + los_dy * e_z[1] + los_dz * e_z[2])
                theta = np.arccos(np.clip(-dz, -1.0, 1.0))
                phi = np.arctan2(dy, dx)
            else:
                dx = los_dx
                dy = los_dy
                dz = -los_dz
        else:
            energy_gev = sample_energy(source, n_events, rng)
            theta = sample_cos_power_theta(float(source["cos_power"]), n_events, rng)
            phi = rng.uniform(0.0, 2.0 * np.pi, n_events)

            energy_model = str(source.get("energy_model", "power_law")).lower()
            if energy_model == "power_law":
                alpha = float(source.get("energy_alpha", 2.7))
                e_min = float(source.get("e_min_gev", 1.0))
                if alpha > 1.0:
                    e_ref = float(np.clip(e_min * (2.0 ** (1.0 / (alpha - 1.0))), 1.0, 100.0))
                else:
                    e_ref = float(np.clip(np.median(energy_gev), 1.0, 100.0))
            else:
                e_ref = float(source.get("beam_energy_gev", 4.0))
            alt_muon_factor = float(altitude_muon_flux_factor(altitude_m, e_ref))

            # Flujo vertical en m^-2 sr^-1 s^-1 -> cm^-2 sr^-1 s^-1, escalado por altitud.
            flux_cm2_sr_s = float(source["flux_vertical"]) * 1e-4
            solid_angle_integral = 2.0 * np.pi / (float(source["cos_power"]) + 1.0)
            expected_rate_hz = flux_cm2_sr_s * solid_angle_integral * area_x * area_y * alt_muon_factor
            weights = np.full(n_events, expected_rate_hz / n_events, dtype=float)

            dx = np.sin(theta) * np.cos(phi)
            dy = np.sin(theta) * np.sin(phi)
            dz = -np.cos(theta)

        x_cm = center_x + (rng.random(n_events) - 0.5) * area_x
        y_cm = center_y + (rng.random(n_events) - 0.5) * area_y
        z_cm = np.full(n_events, z_top, dtype=float)

    elif kind == "beam":
        energy_gev = sample_energy(source, n_events, rng)
        direction = np.asarray(source["beam_direction"], dtype=float)
        direction = direction / np.linalg.norm(direction)
        sigma_xy = float(source["beam_sigma_xy_cm"])

        if sigma_xy > 0:
            x_cm = center_x + rng.normal(0.0, sigma_xy, n_events)
            y_cm = center_y + rng.normal(0.0, sigma_xy, n_events)
        else:
            x_cm = np.full(n_events, center_x, dtype=float)
            y_cm = np.full(n_events, center_y, dtype=float)
        z_cm = np.full(n_events, z_top, dtype=float)

        dx = np.full(n_events, direction[0], dtype=float)
        dy = np.full(n_events, direction[1], dtype=float)
        dz = np.full(n_events, direction[2], dtype=float)
        theta = np.arccos(np.clip(-dz, -1.0, 1.0))
        phi = np.arctan2(dy, dx)
        expected_rate_hz = None
        weights = np.ones(n_events, dtype=float)

    else:
        raise ValueError(f"Tipo de fuente desconocido: {kind!r}")

    out: dict[str, Any] = {
        "x_cm": x_cm,
        "y_cm": y_cm,
        "z_cm": z_cm,
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "energy_gev": energy_gev,
        "theta_deg": np.degrees(theta),
        "phi_deg": np.degrees(phi),
        "weight": weights,
        "expected_rate_hz": expected_rate_hz,
        "kind": kind,
        "flux_model": flux_model if kind == "cosmic" else "beam",
        "altitude_m": altitude_m if kind == "cosmic" else 0.0,
        "altitude_muon_factor": alt_muon_factor if kind == "cosmic" else 1.0,
        "altitude_em_factor": alt_em_factor if kind == "cosmic" else 1.0,
    }
    if los_dx is not None and los_dy is not None and los_dz is not None:
        out["los_dx"] = los_dx
        out["los_dy"] = los_dy
        out["los_dz"] = los_dz
    return out
