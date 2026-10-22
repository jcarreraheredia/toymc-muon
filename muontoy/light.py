"""Producción y transporte simplificado de luz en el centellador.

Un centellador produce, en promedio, `light_yield_ph_mev` fotones por MeV
depositado. El número real fluctúa; usamos una distribución de Poisson.

Después, cada fotón tiene una probabilidad de llegar a un SiPM. Esa
probabilidad depende del acoplamiento y de la distancia recorrida:

    eficiencia = acoplamiento * exp(-distancia / longitud_atenuacion)

Con varios SiPM en la misma barra usamos una distribución multinomial
para repartir los fotones entre ellos sin "crear" fotones de la nada.
"""

from __future__ import annotations

import numpy as np

from .geometry import Box
from .materials import Material


def photons_produced(
    edep_mev: float,
    material: Material,
    rng: np.random.Generator,
) -> int:
    """Número de fotones de centelleo producidos."""

    mean = material.light_yield_ph_mev * max(edep_mev, 0.0)
    if mean <= 0.0:
        return 0
    return int(rng.poisson(mean))


def collection_efficiency(
    box: Box,
    hit_point: np.ndarray,
    sipm_position: np.ndarray,
    material: Material,
    coupling_efficiency: float,
) -> float:
    """Probabilidad de que un fotón llegue a un SiPM concreto."""

    _ = box  # reservado para modelos ópticos más detallados
    distance_cm = float(np.linalg.norm(hit_point - sipm_position))
    attenuation = np.exp(-distance_cm / material.attenuation_length_cm)
    return float(np.clip(coupling_efficiency * attenuation, 0.0, 1.0))


def collect_photons(
    n_photons: int,
    efficiencies: list[float] | np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Reparte `n_photons` entre varios SiPM.

    Devuelve un arreglo con la cantidad de fotones que llegan a cada SiPM.
    La suma nunca supera `n_photons`.
    """

    eff = np.asarray(efficiencies, dtype=float)
    if eff.size == 0:
        return np.zeros(0, dtype=int)

    eff = np.clip(eff, 0.0, 1.0)
    total = float(eff.sum())

    # Si el usuario pide eficiencias que suman más de 1, las normalizamos.
    # En la práctica, con acoplamientos razonables, esto no debería pasar.
    if total > 0.99:
        eff = eff / total * 0.99
        total = 0.99

    probabilities = np.concatenate([eff, [1.0 - total]])
    counts = rng.multinomial(int(n_photons), probabilities)
    return counts[:-1].astype(int)
