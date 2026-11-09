"""Lógica de trigger: coincidencia entre capas y cálculo de coincidencias accidentales.

Un evento se guarda si al menos `min_layers` capas tienen señal por
encima del umbral y si sus tiempos caen dentro de una ventana temporal.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np


def evaluate_trigger(
    layer_nfired: np.ndarray,
    layer_times: np.ndarray,
    config: dict[str, Any],
) -> bool:
    """Devuelve True si el evento cumple la condición de trigger."""

    threshold = float(config["threshold_pe"])
    min_layers = int(config["min_layers"])
    window_ns = float(config["window_ns"])

    times: list[float] = []
    for n_fired, time_ns in zip(layer_nfired, layer_times):
        if n_fired >= threshold and np.isfinite(time_ns):
            times.append(float(time_ns))

    if len(times) < min_layers:
        return False
    if not times:
        return False

    # Verificamos si existe algún subconjunto de al menos min_layers capas
    # cuya dispersión temporal sea menor o igual a window_ns
    times.sort()
    for i in range(len(times) - min_layers + 1):
        if (times[i + min_layers - 1] - times[i]) <= window_ns:
            return True

    return False


def accidental_coincidence_rate_hz(
    layer_singles_rates_hz: list[float],
    window_ns: float,
    min_layers: int = 3,
) -> float:
    """Calcula la tasa teórica de coincidencias accidentales debida a tasas individuales.

    Para una ventana de coincidencia temporal tau = window_ns * 1e-9 s:
    Para 2 capas: R_acc = 2 * tau * R1 * R2
    Para M capas entre N disponibles: R_acc = sum_{comb} M * tau^(M-1) * prod(R_i)
    """
    if len(layer_singles_rates_hz) < min_layers or min_layers <= 1:
        return 0.0

    tau_s = window_ns * 1e-9
    total_accidental_rate = 0.0

    # Sumamos sobre todas las combinaciones de tamaño min_layers
    for combo in itertools.combinations(layer_singles_rates_hz, min_layers):
        m = float(min_layers)
        prod_rates = float(np.prod(combo))
        total_accidental_rate += m * (tau_s ** (m - 1.0)) * prod_rates

    return float(total_accidental_rate)
