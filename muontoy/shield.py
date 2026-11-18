"""Simulación de la placa de plomo (Lead Shield / Absorber) para supresión de fondo.

Modela el paso de partículas por un bloque de plomo intercalado en el telescopio:
- Atenuación exponencial de rayos gamma ambientales y electrones suaves.
- Pérdida de energía de muones cósmicos (aprox. 12.7 MeV/cm en plomo).
- Dispersión múltiple de Coulomb (Multiple Coulomb Scattering - fórmula de Highland).
- Absorción completa de muones lentos (E < delta_E_plomo).
"""

from __future__ import annotations

from typing import Any
import numpy as np


class LeadShield:
    """Placa de plomo intercalada entre las capas del detector."""

    def __init__(self, config: dict[str, Any]):
        self.enabled = bool(config.get("enabled", True))
        self.thickness_cm = float(config.get("thickness_cm", 2.0))
        self.z_cm = float(config.get("z_cm", 15.0))
        
        # Propiedades del Plomo (Pb)
        self.density_g_cm3 = 11.34
        self.radiation_length_x0_cm = 0.56  # Longitud de radiación X0 en Pb
        self.dEdx_mev_cm = 12.7            # Pérdida de ionización MIP en Pb (~1.12 MeV cm^2/g * 11.34)
        self.mu_gamma_cm = 0.60            # Coeficiente de atenuación para gammas de 1.5 MeV en Pb

    def gamma_transmission_factor(self) -> float:
        """Fracción de gammas ambientales que logran atravesar el plomo: T = exp(-mu * t)."""
        if not self.enabled or self.thickness_cm <= 0:
            return 1.0
        return float(np.exp(-self.mu_gamma_cm * self.thickness_cm))

    def interact_muon(
        self,
        energy_mev: float,
        direction: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[float, np.ndarray, bool]:
        """Calcula la pérdida de energía y dispersión angular del muón en el plomo.

        Devuelve:
            remaining_mev: energía restante del muón en MeV
            new_direction: vector unitario de dirección tras dispersión
            is_stopped: True si el muón fue absorbido/frenado en el plomo
        """
        if not self.enabled or self.thickness_cm <= 0:
            return energy_mev, direction, False

        cos_theta = abs(float(direction[2]))
        if cos_theta < 1e-4:
            cos_theta = 1e-4

        path_in_lead = self.thickness_cm / cos_theta
        edep = float(self.dEdx_mev_cm * path_in_lead)

        if energy_mev <= edep:
            # El muón no tiene suficiente energía y se detiene en el plomo
            return 0.0, direction, True

        remaining_mev = energy_mev - edep

        # Dispersión múltiple de Coulomb (Fórmula de Highland de PDG)
        # theta_0 = (13.6 MeV / (beta * p)) * sqrt(x / X0) * [1 + 0.038 * ln(x / X0)]
        x_over_x0 = path_in_lead / self.radiation_length_x0_cm
        p_mev = energy_mev  # para muones relativistas p ~ E
        theta_0 = (13.6 / p_mev) * np.sqrt(x_over_x0) * (1.0 + 0.038 * np.log(max(x_over_x0, 1e-3)))

        # Desviación estocástica Gaussiana en el plano transversal
        d_theta_x = float(rng.normal(0.0, theta_0))
        d_theta_y = float(rng.normal(0.0, theta_0))

        new_dir = direction.copy()
        new_dir[0] += d_theta_x
        new_dir[1] += d_theta_y
        norm = np.linalg.norm(new_dir)
        if norm > 0:
            new_dir /= norm

        return remaining_mev, new_dir, False
