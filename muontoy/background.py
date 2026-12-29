"""Modelo de radiación ambiental natural para entornos volcánicos.

Simula el fondo gamma natural proveniente de la roca volcánica y radón en volcanes
ecuatorianos (Cotopaxi, Antisana, Chimborazo, etc.) y su interacción por dispersión
Compton en los centelladores plásticos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass(frozen=True)
class VolcanicEnvironment:
    """Propiedades radiológicas del entorno volcánico."""

    name: str
    description: str
    gamma_flux_cm2_s: float     # Flujo total de gammas en superficie [gammas / (cm^2 * s)]
    mean_gamma_energy_mev: float # Energía típica de fotones gamma [MeV]
    max_gamma_energy_mev: float  # Borde superior (ej. 2.61 MeV de Tl-208)
    radon_fraction: float        # Fracción debida a emanación gaseosa de Radón-222


# Catálogo geológico de entornos volcánicos (foco en Ecuador y rocas ígneas)
ENVIRONMENTS: dict[str, VolcanicEnvironment] = {
    "cotopaxi": VolcanicEnvironment(
        name="Cotopaxi (Andesita/Dacita)",
        description="Estratovolcán andino: andesitas ricas en sílice, series U-238, Th-232, K-40 y frentes de desgasificación.",
        gamma_flux_cm2_s=2.2,
        mean_gamma_energy_mev=1.46,  # Promedio dominado por K-40 y Bi-214
        max_gamma_energy_mev=2.61,   # Tl-208 (cadena Th-232)
        radon_fraction=0.15,
    ),
    "antisana": VolcanicEnvironment(
        name="Antisana (Dacita de Alta Cordillera)",
        description="Complejo dacítico de gran altitud: mayor concentración de K-40 y trazas de uranio en lavas dacíticas.",
        gamma_flux_cm2_s=2.8,
        mean_gamma_energy_mev=1.55,
        max_gamma_energy_mev=2.61,
        radon_fraction=0.12,
    ),
    "basalt": VolcanicEnvironment(
        name="Basalto Estándar / Suelo Bajo en Radioactividad",
        description="Rocas máficas con bajo contenido de potasio y uranio (ej. lavas basálticas jóvenes).",
        gamma_flux_cm2_s=0.8,
        mean_gamma_energy_mev=1.20,
        max_gamma_energy_mev=2.61,
        radon_fraction=0.05,
    ),
    "fumarole_radon": VolcanicEnvironment(
        name="Zona Fumarólica / Campo Hidrotermal",
        description="Fallas activas y emanaciones con alta concentración de gas Radón-222.",
        gamma_flux_cm2_s=6.5,
        mean_gamma_energy_mev=1.10,
        max_gamma_energy_mev=2.45,
        radon_fraction=0.50,
    ),
    "laboratory": VolcanicEnvironment(
        name="Laboratorio Interior (Control)",
        description="Fondo de hormigón/paredes de laboratorio estándar sin intemperie volcánica.",
        gamma_flux_cm2_s=1.2,
        mean_gamma_energy_mev=1.30,
        max_gamma_energy_mev=2.61,
        radon_fraction=0.08,
    ),
}


def get_volcanic_environment(name: str) -> VolcanicEnvironment:
    """Devuelve las propiedades radiológicas del volcán o entorno pedido."""

    key = name.lower().strip()
    if key in ENVIRONMENTS:
        return ENVIRONMENTS[key]
    
    # Búsqueda parcial (ej. 'cotopaxi' en 'volcan_cotopaxi')
    for env_key, env in ENVIRONMENTS.items():
        if env_key in key or key in env_key:
            return env

    valid = ", ".join(sorted(ENVIRONMENTS.keys()))
    raise ValueError(f"Entorno volcánico desconocido: {name!r}. Opciones válidas: {valid}")


def sample_compton_edep_mev(gamma_energy_mev: float, rng: np.random.Generator) -> float:
    """Muestrea el depósito de energía de un electrón Compton en plástico.

    El borde Compton (energía máxima transferida al electrón) es:
        E_c = E_gamma * (2 * E_gamma / (m_e + 2 * E_gamma))
    donde m_e = 0.511 MeV.
    """
    m_e = 0.51099895
    e_c = gamma_energy_mev * (2.0 * gamma_energy_mev / (m_e + 2.0 * gamma_energy_mev))
    # Aproximación espectral de Klein-Nishina: distribución sesgada hacia el borde Compton
    u = rng.random()
    # Distribución cúbica empírica que imita el continuum y pico Compton
    edep = e_c * (u ** (1.0 / 2.5))
    return float(max(min(edep, e_c), 0.05))


def generate_environmental_noise(
    boxes: list[Any],
    window_ns: float,
    config: dict[str, Any],
    rng: np.random.Generator,
    lead_shield_attenuation: Any = 1.0,
    altitude_m: float = 0.0,
) -> list[dict[str, Any]]:
    """Genera impactos accidentales por radiación ambiental natural durante la ventana temporal.

    `lead_shield_attenuation` puede ser:
    - un float (atenuación constante para capas inferiores `layer_index >= 2`, retrocompatible), o
    - un objeto `LeadShield` con método `gamma_transmission_for_z(z_cm)`, o
    - un callable `(z_cm: float) -> float`.

    Devuelve una lista de diccionarios con la información de los centelladores impactados por gammas:
    [{"box": box, "edep_mev": float, "time_ns": float}]
    """
    if not config.get("enabled", True):
        return []

    env_name = str(config.get("environment", "cotopaxi"))
    env = get_volcanic_environment(env_name)
    alt_val = float(altitude_m) if float(altitude_m) > 0.0 else float(config.get("altitude_m", 0.0))
    from .source import altitude_em_background_factor

    soft_em_sea_level_cm2_s = 0.05
    extra_soft_em_flux = soft_em_sea_level_cm2_s * max(altitude_em_background_factor(alt_val) - 1.0, 0.0)
    total_gamma_flux_cm2_s = env.gamma_flux_cm2_s + extra_soft_em_flux

    # Probabilidad de interacción gamma en 1 cm de plástico centellador (PVT / Poliestireno):
    # mu / rho ~ 0.06 cm^2/g, rho ~ 1.03 g/cm^3 -> P_int ~ 6% por cm de plástico
    p_int_per_cm = float(config.get("interaction_prob_per_cm", 0.06))
    time_s = window_ns * 1e-9

    has_z_fn = hasattr(lead_shield_attenuation, "gamma_transmission_for_z")
    is_callable = callable(lead_shield_attenuation)

    hits_gamma: list[dict[str, Any]] = []

    for box in boxes:
        area_cm2 = float(box.size[0] * box.size[1])
        thickness_cm = float(box.size[2])

        layer_idx = int(box.layer_index)
        if has_z_fn:
            attenuation = float(lead_shield_attenuation.gamma_transmission_for_z(float(box.center[2])))
        elif is_callable:
            attenuation = float(lead_shield_attenuation(float(box.center[2])))
        else:
            attenuation = float(lead_shield_attenuation) if layer_idx >= 2 else 1.0

        # Tasa esperada de interacciones gamma en esta barra durante la ventana
        gamma_rate_hz = total_gamma_flux_cm2_s * area_cm2 * (p_int_per_cm * thickness_cm) * attenuation
        mean_gammas = gamma_rate_hz * time_s

        n_gammas = int(rng.poisson(mean_gammas)) if mean_gammas > 0 else 0

        for _ in range(n_gammas):
            # Muestreamos la energía del gamma
            gamma_e = float(rng.uniform(0.5, env.max_gamma_energy_mev))
            edep = sample_compton_edep_mev(gamma_e, rng)
            t_gamma = float(rng.uniform(0.0, window_ns))

            hits_gamma.append({
                "box": box,
                "edep_mev": edep,
                "time_ns": t_gamma,
                "gamma_energy_mev": gamma_e,
                "source": "environmental_gamma",
            })

    return hits_gamma
