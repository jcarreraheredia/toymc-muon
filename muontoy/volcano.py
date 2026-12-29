"""Módulo de muografía volcánica para ángulos casi horizontales (theta ~ 80°-90°).

Modela la física extrema en la base de volcanes ecuatorianos (Cotopaxi, Antisana):
1. Opacidad de roca y umbral de energía extrema (E > 1.5 - 3 TeV para 2-3 km).
2. Tiempo de Vuelo (ToF) con salida rápida de SiPM (Fast Output, sigma ~ 300 ps)
   para rechazar muones que entran por la espalda del detector.
3. Posicionamiento topográfico e inclinación del telescopio (+5° a +15°).
4. Estimación de exposición para paneles modulares de 1x1 m² (6 a 12 meses).
5. Acoplamiento gravimétrico (inversión conjunta) para anclar la masa profunda.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

# Velocidad de la luz en cm/ns
C_LIGHT_CM_NS = 29.9792458

# Parámetros estándar de pérdida de energía en roca (Groom et al. / PDG)
# -dE/dX = a + b*E, con X en g/cm²
A_IONIZATION_GEV_PER_G_CM2 = 2.1e-3  # 2.1 MeV / (g/cm²)
B_RADIATIVE_CM2_PER_G = 4.0e-6       # 4.0e-6 cm²/g (bremsstrahlung + pares + foto-nuclear)
G_GRAVITATIONAL_SI = 6.67430e-11     # m³ kg⁻¹ s⁻²


@dataclass
class RockOpacityResult:
    """Resultado del cálculo de transmisión y absorción en roca."""

    path_length_m: float
    density_g_cm3: float
    opacity_mwe: float              # Metros de agua equivalente (m.w.e.)
    opacity_hg_cm2: float           # Hectogramos por cm² (1 m.w.e. = 10 hg/cm²)
    min_energy_gev: float           # Energía mínima requerida para atravesar
    transmitted_fraction: float     # Fracción de muones atmosféricos que sobreviven
    asymmetry_vs_sky: float         # Ratio flujo transmitido / flujo de cielo abierto (espalda)


def calculate_rock_opacity(
    path_length_m: float,
    density_g_cm3: float = 2.65,
    a_gev: float = A_IONIZATION_GEV_PER_G_CM2,
    b_cm2_g: float = B_RADIATIVE_CM2_PER_G,
) -> RockOpacityResult:
    """Calcula la opacidad de roca y la energía umbral E_min para atravesarla.

    Fórmula analítica de rango-energía (PDG):
        E_min(X) = (a / b) * [exp(b * X) - 1]
    donde X = rho * L está en g/cm².
    """
    if path_length_m < 0:
        raise ValueError("La longitud de roca no puede ser negativa.")

    # 1 m de roca con densidad rho [g/cm³] = 100 cm * rho = 100*rho g/cm²
    opacity_g_cm2 = path_length_m * 100.0 * density_g_cm3
    opacity_mwe = opacity_g_cm2 / 100.0  # 1 m.w.e. = 100 g/cm² de H2O
    opacity_hg_cm2 = opacity_g_cm2 / 100.0

    if opacity_g_cm2 == 0.0:
        e_min_gev = 0.0
        transmitted_fraction = 1.0
        asymmetry = 1.0
    else:
        bx = b_cm2_g * opacity_g_cm2
        # Para valores muy grandes de bx, evitamos overflow
        if bx > 25.0:
            e_min_gev = float("inf")
            transmitted_fraction = 0.0
            asymmetry = 0.0
        else:
            e_min_gev = (a_gev / b_cm2_g) * float(np.expm1(bx))
            # Integral del flujo diferencial I(E) ~ E^-2.7 por encima de E_min
            # Fracción relativa respecto a un umbral estándar de 1 GeV: (1 / E_min)^1.7
            if e_min_gev > 1.0:
                transmitted_fraction = float((1.0 / e_min_gev) ** 1.7)
            else:
                transmitted_fraction = 1.0
            asymmetry = transmitted_fraction  # el cielo abierto de espaldas ve E_min ~ 1 GeV

    return RockOpacityResult(
        path_length_m=float(path_length_m),
        density_g_cm3=float(density_g_cm3),
        opacity_mwe=float(opacity_mwe),
        opacity_hg_cm2=float(opacity_hg_cm2),
        min_energy_gev=float(e_min_gev),
        transmitted_fraction=float(transmitted_fraction),
        asymmetry_vs_sky=float(asymmetry),
    )


class TimeOfFlightFilter:
    """Filtro de Tiempo de Vuelo (ToF) con salida rápida (Fast Output) de SiPM.

    Discrimina la dirección del muón evaluando Delta_t entre la capa frontal
    (lado volcán) y la capa trasera (lado cielo abierto).

    Parámetros:
        distance_layers_cm: Separación entre capas delantera y trasera.
        sigma_timing_ps: Resolución temporal (jitter) del canal SiPM (típico 300 ps con Fast Output).
    """

    def __init__(
        self,
        distance_layers_cm: float = 60.0,
        sigma_timing_ps: float = 300.0,
    ) -> None:
        self.distance_layers_cm = float(distance_layers_cm)
        self.sigma_timing_ns = float(sigma_timing_ps) * 1e-3
        # Tiempo esperado para atravesar el telescopio a la velocidad de la luz
        self.expected_tof_ns = self.distance_layers_cm / C_LIGHT_CM_NS
        # Incertidumbre combinada de 2 capas: sqrt(sigma1² + sigma2²)
        self.sigma_tof_ns = float(np.sqrt(2.0) * self.sigma_timing_ns)

    def classify_direction(
        self,
        t_front_ns: float,
        t_back_ns: float,
        nsigma: float = 3.0,
    ) -> Literal["FORWARD_VOLCANO", "BACKWARD_SKY", "AMBIGUOUS"]:
        """Clasifica el muón según el signo y valor de Delta_t = t_back - t_front.

        - FORWARD_VOLCANO: Muón viene del volcán (+expected_tof_ns).
        - BACKWARD_SKY: Muón viene de la espalda del detector (-expected_tof_ns).
        - AMBIGUOUS: Ruido o coincidencia accidental inconsistente.
        """
        delta_t = t_back_ns - t_front_ns
        margin = nsigma * self.sigma_tof_ns

        if abs(delta_t - self.expected_tof_ns) <= margin:
            return "FORWARD_VOLCANO"
        if abs(delta_t - (-self.expected_tof_ns)) <= margin:
            return "BACKWARD_SKY"
        return "AMBIGUOUS"

    def backward_rejection_factor(self) -> float:
        """Calcula el poder analítico de rechazo contra muones por la espalda.

        La separación entre forward (+tof) y backward (-tof) es 2 * expected_tof_ns.
        El número de sigmas de separación es (2 * expected_tof) / sigma_tof.
        """
        n_sigmas = (2.0 * self.expected_tof_ns) / self.sigma_tof_ns
        # Integral de cola de la distribución normal (1 - cdf(n_sigmas))
        from scipy.special import erfc  # type: ignore
        try:
            p_leak = 0.5 * erfc(n_sigmas / np.sqrt(2.0))
            if p_leak <= 1e-30:
                return 1e30
            return float(1.0 / p_leak)
        except Exception:
            return float(1.0 / (np.exp(-0.5 * n_sigmas**2) / (n_sigmas * np.sqrt(2.0 * np.pi))))


class TopographicSurvey:
    """Modelo topográfico del volcán y orientación del telescopio.

    Permite calcular el espesor de roca atravesado en función de la inclinación
    del telescopio (tilt angle, ej. +5° a +15° sobre la horizontal).
    """

    def __init__(
        self,
        volcano_name: str = "cotopaxi",
        crater_height_m: float = 2000.0,
        base_radius_m: float = 4000.0,
        crater_radius_m: float = 400.0,
    ) -> None:
        self.volcano_name = volcano_name
        self.crater_height_m = crater_height_m
        self.base_radius_m = base_radius_m
        self.crater_radius_m = crater_radius_m

    def rock_path_m(self, tilt_elevation_deg: float) -> float:
        """Estima la longitud de roca atravesada a una elevación dada (grados sobre horizonte).

        A 0° (base plana horizontal), atraviesa el diámetro de la base (~2 * base_radius = 2.5 - 3 km).
        A +10° a +15° (apuntando al conducto/cráter superior), el espesor se reduce a 300 - 800 m.
        """
        tilt = np.clip(tilt_elevation_deg, 0.0, 45.0)
        tilt_rad = np.radians(tilt)

        # Interpolación geométrica de cono truncado
        # Fracción de altura alcanzada por la línea de visión en el eje central
        # x_dist ~ 3500 m hasta el conducto
        distance_to_axis = self.base_radius_m * 0.85
        z_intercept = distance_to_axis * np.tan(tilt_rad)

        if z_intercept >= self.crater_height_m:
            # Línea de visión pasa por encima del volcán (cielo abierto)
            return 0.0

        # Radio del cono a esa altura
        height_frac = z_intercept / self.crater_height_m
        radius_at_z = self.base_radius_m * (1.0 - height_frac) + self.crater_radius_m * height_frac

        # Espesor efectivo atravesado a través del cono
        path_length = 2.0 * radius_at_z / np.cos(tilt_rad)
        return float(np.clip(path_length, 50.0, 2.0 * self.base_radius_m))


class ModularExposureEstimator:
    """Estimador de tiempo de exposición para paneles modulares de 1x1 m²."""

    def __init__(
        self,
        panel_area_m2: float = 1.0,
        n_panels: int = 1,
        detection_efficiency: float = 0.85,
    ) -> None:
        self.total_area_m2 = panel_area_m2 * n_panels
        self.detection_efficiency = detection_efficiency

    def estimate_counts(
        self,
        path_length_m: float,
        exposure_days: float,
        solid_angle_sr: float = 0.15,
        density_g_cm3: float = 2.65,
        altitude_m: float = 0.0,
    ) -> dict[str, float]:
        """Calcula el número de muones transmitidos detectados y la precisión de densidad alcanzada."""
        from .source import altitude_muon_flux_factor

        opacity = calculate_rock_opacity(path_length_m, density_g_cm3=density_g_cm3)

        # Flujo base casi horizontal de cielo abierto ~ 20-30 muones / (m² sr s), escalado por altitud
        e_eff = opacity.min_energy_gev if np.isfinite(opacity.min_energy_gev) else 1000.0
        alt_factor = float(altitude_muon_flux_factor(altitude_m, max(e_eff, 3.0)))
        base_open_sky_flux_per_s_sr_m2 = 25.0 * alt_factor
        transmitted_flux_per_s_sr_m2 = base_open_sky_flux_per_s_sr_m2 * opacity.transmitted_fraction

        exposure_seconds = exposure_days * 86400.0
        expected_counts = (
            transmitted_flux_per_s_sr_m2
            * self.total_area_m2
            * solid_angle_sr
            * self.detection_efficiency
            * exposure_seconds
        )

        # Incertidumbre estadística en el número de cuentas (Poisson: sqrt(N)/N)
        counts = max(float(expected_counts), 0.0)
        rel_uncertainty = 1.0 / np.sqrt(counts) if counts >= 1.0 else 1.0
        # Incertidumbre inducida en la densidad promedio: delta_rho / rho ≈ (1 / gamma) * (delta_N / N)
        density_precision_pct = rel_uncertainty * 100.0 / 1.7

        return {
            "exposure_days": float(exposure_days),
            "exposure_months": float(exposure_days / 30.4375),
            "path_length_m": float(path_length_m),
            "altitude_m": float(altitude_m),
            "min_energy_gev": float(opacity.min_energy_gev),
            "expected_muon_counts": float(counts),
            "poisson_rel_error_pct": float(rel_uncertainty * 100.0),
            "density_precision_pct": float(density_precision_pct),
        }


class GravimetryCoupling:
    """Modelo de acoplamiento gravimétrico para resolución conjunta."""

    @staticmethod
    def bouguer_slab_mgal(density_contrast_g_cm3: float, thickness_m: float) -> float:
        """Anomalía de placa de Bouguer: Delta_g = 2 * pi * G * Delta_rho * h [mGal]."""
        # Convertir g/cm³ a kg/m³ (*1000)
        d_rho_si = density_contrast_g_cm3 * 1000.0
        # g_si en m/s²
        delta_g_si = 2.0 * np.pi * G_GRAVITATIONAL_SI * d_rho_si * thickness_m
        # 1 mGal = 1e-5 m/s²
        return float(delta_g_si * 1e5)

    @staticmethod
    def sphere_anomaly_mgal(
        density_contrast_g_cm3: float,
        radius_m: float,
        depth_m: float,
        offset_m: float = 0.0,
    ) -> float:
        """Anomalía gravimétrica sobre una cámara magmática esférica profunda."""
        d_rho_si = density_contrast_g_cm3 * 1000.0
        volume_m3 = (4.0 / 3.0) * np.pi * (radius_m**3)
        delta_m_kg = d_rho_si * volume_m3

        r = np.sqrt(offset_m**2 + depth_m**2)
        delta_g_si = G_GRAVITATIONAL_SI * delta_m_kg * depth_m / (r**3)
        return float(delta_g_si * 1e5)


def propagate_muon_through_rock(
    energy_gev: float,
    opacity_g_cm2: float,
    rng: np.random.Generator,
    stochastic: bool = True,
    a_gev: float = A_IONIZATION_GEV_PER_G_CM2,
    b_cm2_g: float = B_RADIATIVE_CM2_PER_G,
) -> tuple[float, bool, float]:
    """Propaga un muón de energía `energy_gev` a través de una opacidad `X` [g/cm²].

    Usa la solución analítica de Groom et al. (2001):
        E_out = (E_in + a/b) * exp(-b * X) - a/b
    con fluctuación estocástica opcional en la pérdida radiativa (para E > 100 GeV)
    y ángulo cuadrático medio de dispersión múltiple (MCS) al emerger de la roca.

    Devuelve:
        (energy_out_gev, absorbed, sigma_rock_rad)
    """
    if opacity_g_cm2 <= 0.0:
        return float(energy_gev), False, 0.0
    if energy_gev <= 0.0:
        return 0.0, True, 0.0

    bx = b_cm2_g * opacity_g_cm2
    if bx > 25.0:
        return 0.0, True, 0.0

    ratio = a_gev / b_cm2_g
    e_det = (energy_gev + ratio) * float(np.exp(-bx)) - ratio
    if e_det <= 0.0:
        return 0.0, True, 0.0

    loss_mean = energy_gev - e_det
    if stochastic and energy_gev > 100.0 and loss_mean > 0.0:
        # Aproximación de straggling radiativo (~15% relativo en pérdidas altas)
        loss_rad_frac = float(np.clip((energy_gev * b_cm2_g) / (a_gev + energy_gev * b_cm2_g), 0.0, 0.9))
        sigma_loss = 0.15 * loss_rad_frac * loss_mean
        loss_eff = float(max(loss_mean + rng.normal(0.0, sigma_loss), 0.0))
        e_out = energy_gev - loss_eff
    else:
        e_out = e_det

    if e_out <= 0.05:
        return 0.0, True, 0.0

    # Longitud de radiación de roca estándar ~ 26.5 g/cm²
    x0_rock_g_cm2 = 26.5
    x_over_x0 = max(opacity_g_cm2 / x0_rock_g_cm2, 1e-3)
    p_mev = max(0.5 * (energy_gev + e_out) * 1000.0, 100.0)
    sigma_rock_rad = float((13.6 / p_mev) * np.sqrt(x_over_x0) * (1.0 + 0.038 * np.log(x_over_x0)))
    return float(e_out), False, sigma_rock_rad


from .volcano_model import (  # noqa: E402, F401
    SUPPORTED_VOLCANO_FORMATS,
    DEMVolcanoModel,
    MeshVolcanoModel,
    ParametricVolcano3D,
    VolcanoModel,
    VoxelVolcanoModel,
    load_volcano_model,
)
