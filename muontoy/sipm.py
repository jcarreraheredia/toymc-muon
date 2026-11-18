"""Respuesta del SiPM: fotoelectrones, saturación, carga y modelo estocástico de ruido.

Implementa el modelo estocástico de ruido (estilo SimSiPM) para fotomultiplicadores
de silicio, parametrizado para el sensor onsemi C-Series (ej. MicroFC-60035-SMT-TA):
- Eficiencia de Detección de Fotones (PDE) y conversión binomial.
- Tasa de Cuentas Oscuras (DCR) con escalamiento térmico.
- Diafonía Óptica prompt (Optical Crosstalk - OCT).
- Post-pulsos retardados (Afterpulsing - AP).
- Saturación estadística de microceldas y carga en picocoulombs.
"""

from __future__ import annotations

from typing import Any
import numpy as np

# 1.602176634e-19 C = 1.602176634e-7 pC
ELEMENTARY_CHARGE_PC = 1.602176634e-7


def expected_fired_cells(n_pe: float, n_cells: int) -> float:
    """Valor medio de microceldas disparadas para `n_pe` fotoelectrones."""

    if n_cells <= 0:
        raise ValueError("n_cells debe ser positivo.")
    if n_pe <= 0:
        return 0.0
    return n_cells * (1.0 - np.exp(-n_pe / n_cells))


def effective_dcr_hz(config: dict[str, Any]) -> float:
    """Calcula la tasa DCR ajustada por temperatura: se duplica aprox. cada 10 °C."""

    base_dcr = float(config.get("dcr_hz", 1_200_000.0))
    temp_c = float(config.get("temperature_c", 21.0))
    # DCR(T) = DCR_ref * 2^((T - 21) / 10)
    scale = 2.0 ** ((temp_c - 21.0) / 10.0)
    return max(float(base_dcr * scale), 0.0)


def detect(
    collected_photons: int,
    config: dict[str, Any],
    rng: np.random.Generator,
    window_ns: float | None = None,
) -> dict[str, float | int]:
    """Convierte fotones que llegan al SiPM en una señal eléctrica estocástica.

    Permite activar o desactivar las fuentes de ruido térmico, crosstalk y afterpulsing
    mediante config['noise_enabled'].
    """

    noise_enabled = bool(config.get("noise_enabled", True))
    pde = float(config.get("pde", 0.35))
    collected_photons = max(int(collected_photons), 0)

    if collected_photons > 0 and pde > 0:
        n_pe = int(rng.binomial(collected_photons, pde))
    else:
        n_pe = 0

    if not noise_enabled:
        # Modo sin ruido: respuesta pura de fotones reales
        n_dark = 0
        n_xt = 0
        n_ap = 0
        n_total = n_pe
    else:
        # Modo con ruido estocástico (DCR + Crosstalk + Afterpulsing)
        dcr_hz = effective_dcr_hz(config)
        win_ns = float(window_ns) if window_ns is not None else float(config.get("integration_window_ns", 100.0))
        mean_dark = dcr_hz * win_ns * 1e-9
        n_dark = int(rng.poisson(mean_dark)) if mean_dark > 0 else 0

        n_primaries = n_pe + n_dark

        # Optical Crosstalk (OCT)
        crosstalk = float(config.get("crosstalk", 0.12))
        if n_primaries > 0 and crosstalk > 0:
            n_xt = int(rng.binomial(n_primaries, crosstalk))
        else:
            n_xt = 0

        # Afterpulsing (AP)
        afterpulsing = float(config.get("afterpulsing", 0.02))
        carriers = n_primaries + n_xt
        if carriers > 0 and afterpulsing > 0:
            n_ap = int(rng.binomial(carriers, afterpulsing))
        else:
            n_ap = 0

        n_total = carriers + n_ap

    n_cells = int(config.get("microcells", 18_980))
    if n_total > 0:
        p_fired = 1.0 - np.exp(-n_total / n_cells)
        n_fired = int(rng.binomial(n_cells, p_fired))
    else:
        n_fired = 0

    gain = float(config.get("gain", 3_000_000.0))
    charge_pc = n_fired * gain * ELEMENTARY_CHARGE_PC

    return {
        "n_pe": n_pe,
        "n_dark": n_dark,
        "n_xt": n_xt,
        "n_ap": n_ap,
        "n_fired": n_fired,
        "charge_pc": charge_pc,
    }
