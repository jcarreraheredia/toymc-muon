"""Pérdida de energía de un muón en el centellador.

Modelos soportados:
- 'constant' o 'gaussian': aproximación MIP con media dE/dx y fluctuación gaussiana.
- 'landau': fluctuación asimétrica de Landau para absorbedores delgados mediante
  el método de Chambers-Mallows-Stuck para variables alfa-estables con alfa=1, beta=1.
"""

from __future__ import annotations

import numpy as np

from .materials import Material

# Moda (Most Probable Value) de la distribución estándar de Landau lambda
STANDARD_LANDAU_MPV = -0.22278298


def sample_standard_landau(rng: np.random.Generator, size: int | tuple[int, ...] = 1) -> np.ndarray:
    """Muestrea una variable estándar de Landau lambda usando el algoritmo de Chambers-Mallows-Stuck.

    La distribución de Landau es una distribución alfa-estable con alfa=1, beta=1.
    """
    V = rng.uniform(-np.pi / 2.0, np.pi / 2.0, size=size)
    W = rng.exponential(1.0, size=size)
    half_pi_plus_V = np.pi / 2.0 + V
    # Evitamos división por cero o logaritmos de valores inválidos cerca de los bordes
    half_pi_plus_V = np.maximum(half_pi_plus_V, 1e-12)
    cos_V = np.maximum(np.cos(V), 1e-12)

    term1 = half_pi_plus_V * np.tan(V)
    term2 = np.log((W * cos_V) / half_pi_plus_V)
    return (2.0 / np.pi) * (term1 - term2)


def stopping_power_mev_cm(energy_gev: float, material: Material) -> float:
    """Energía media perdida por cm (MeV/cm)."""
    _ = energy_gev
    return material.dEdx_mev_cm


def deposit_energy(
    path_cm: float,
    energy_mev: float,
    material: Material,
    rng: np.random.Generator,
    straggling_fraction: float = 0.10,
    model: str = "constant",
) -> float:
    """Energía depositada en un tramo de longitud `path_cm`.

    Parameters
    ----------
    path_cm : float
        Longitud recorrida en el centellador [cm].
    energy_mev : float
        Energía cinética residual del muón [MeV].
    material : Material
        Propiedades del centellador.
    rng : np.random.Generator
        Generador pseudoaleatorio de NumPy.
    straggling_fraction : float
        Fracción de dispersión / ancho de fluctuación.
    model : str
        'constant' o 'gaussian': fluctuación gaussiana en torno a la media.
        'landau': distribución asimétrica de Landau con cola de electrones delta.
    """
    if path_cm <= 0.0 or energy_mev <= 0.0:
        return 0.0

    mean_edep = path_cm * stopping_power_mev_cm(0.0, material)
    norm_model = str(model).lower().strip()

    if norm_model == "landau":
        # En Landau para un espesor delgado:
        # El parámetro de escala xi es proporcional al espesor y a straggling_fraction.
        # El MPV (Most Probable Value) es menor que la media debido a la cola larga.
        xi = max(straggling_fraction * mean_edep, 1e-6)
        # La media teórica truncada de Landau se sitúa por encima del MPV en ~2.5 - 3.5 xi.
        # Ajustamos mpv para que la energía media conserve consistencia física.
        mpv = max(mean_edep - 2.5 * xi, 0.5 * mean_edep)
        lam = float(sample_standard_landau(rng, size=1)[0])
        # Desplazamos la variable estándar para que el pico coincida exactamente con mpv
        value = mpv + xi * (lam - STANDARD_LANDAU_MPV)
        # Los electrones delta muy energéticos escapan físicamente del espesor delgado (1 cm),
        # por lo que la energía depositada en la barra queda acotada por el corte de rango.
        max_physical = min(energy_mev, 4.5 * mean_edep)
        return float(np.clip(value, 0.0, max_physical))
    else:
        # Modelo gaussiano tradicional
        sigma = straggling_fraction * mean_edep
        if sigma > 0.0:
            value = float(rng.normal(mean_edep, sigma))
        else:
            value = float(mean_edep)

        return float(np.clip(value, 0.0, energy_mev))
