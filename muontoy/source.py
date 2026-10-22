"""Generación de muones: flujo cósmico o haz monoenergético.

El caso base es un muón cósmico que llega desde arriba. Usamos una
distribución angular aproximada

    I(theta) ∝ cos^n(theta),     n configurable (2 por defecto),

y un espectro de energía en ley de potencias. Para el modo haz podemos
fijar energía y dirección.

Nota sobre el muestreo de cos^n(theta):
    f(theta) ∝ cos^n(theta) sin(theta),   0 <= theta < pi/2.
    F(theta) = 1 - cos^(n+1)(theta).
    Si u es uniforme en [0,1], entonces cos(theta) = u^(1/(n+1)).
Esa última línea es la que usa `sample_cos_power_theta`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import detector_bounds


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
    bounds = detector_bounds(boxes)

    center_x = 0.5 * (bounds["xmin"] + bounds["xmax"])
    center_y = 0.5 * (bounds["ymin"] + bounds["ymax"])
    z_top = bounds["zmax"] + float(source["distance_cm"])

    energy_gev = sample_energy(source, n_events, rng)

    if kind == "cosmic":
        area_x, area_y = (float(value) for value in source["area_cm"])
        theta = sample_cos_power_theta(float(source["cos_power"]), n_events, rng)
        phi = rng.uniform(0.0, 2.0 * np.pi, n_events)

        dx = np.sin(theta) * np.cos(phi)
        dy = np.sin(theta) * np.sin(phi)
        dz = -np.cos(theta)

        x_cm = center_x + (rng.random(n_events) - 0.5) * area_x
        y_cm = center_y + (rng.random(n_events) - 0.5) * area_y
        z_cm = np.full(n_events, z_top, dtype=float)

        # Flujo vertical en m^-2 sr^-1 s^-1 -> cm^-2 sr^-1 s^-1.
        flux_cm2_sr_s = float(source["flux_vertical"]) * 1e-4
        solid_angle_integral = 2.0 * np.pi / (float(source["cos_power"]) + 1.0)
        expected_rate_hz = flux_cm2_sr_s * solid_angle_integral * area_x * area_y
        weights = np.full(n_events, expected_rate_hz / n_events, dtype=float)

    elif kind == "beam":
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
        expected_rate_hz = None  # en modo haz el peso no representa una tasa física
        weights = np.ones(n_events, dtype=float)

    else:  # ya lo valida config.py
        raise ValueError(f"Tipo de fuente desconocido: {kind!r}")

    return {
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
    }
