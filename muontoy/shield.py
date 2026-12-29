"""Simulación de placas de plomo (Lead Shield / Absorber) para supresión de fondo.

Soporta una o múltiples placas de plomo intercaladas entre los planos del telescopio
(esquema MURAVES / Galgóczi et al. 2024):
- Atenuación exponencial de rayos gamma ambientales y electrones suaves.
- Pérdida de energía de muones (ionización MIP 12.7 MeV/cm + término radiativo en alta energía).
- Dispersión múltiple de Coulomb (Multiple Coulomb Scattering - fórmula de Highland / Lynch-Dahl).
- Absorción completa de muones lentos (E <= delta_E_plomo).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LeadPlate:
    """Geometría de una placa individual de plomo perpendicular al eje Z."""

    z_cm: float
    thickness_cm: float


class LeadShield:
    """Sistema de una o varias placas de plomo intercaladas entre las capas del detector."""

    def __init__(self, config: dict[str, Any]):
        self.enabled = bool(config.get("enabled", True))
        self.thickness_cm = float(config.get("thickness_cm", 2.0))
        self.z_cm = float(config.get("z_cm", 15.0))

        # Propiedades del Plomo (Pb)
        self.density_g_cm3 = 11.34
        self.radiation_length_x0_cm = 0.56  # Longitud de radiación X0 en Pb
        self.dEdx_mev_cm = 12.7             # Ionización MIP en Pb (~1.12 MeV cm^2/g * 11.34)
        self.b_rad_cm2_g = 5.6e-6           # Coeficiente radiativo aproximado en Pb [cm^2/g]
        self.mu_gamma_cm = 0.60             # Atenuación para gammas ~1.5 MeV en Pb

        raw_plates = config.get("plates") or []
        self.plates: list[LeadPlate] = []
        if self.enabled:
            if raw_plates:
                for p in raw_plates:
                    thick = float(p.get("thickness_cm", self.thickness_cm))
                    if thick > 0.0:
                        self.plates.append(LeadPlate(z_cm=float(p["z_cm"]), thickness_cm=thick))
                # Mantenemos thickness_cm como el grosor total equivalente
                if self.plates:
                    self.thickness_cm = float(sum(p.thickness_cm for p in self.plates))
                    self.z_cm = float(np.mean([p.z_cm for p in self.plates]))
            elif self.thickness_cm > 0.0:
                self.plates.append(LeadPlate(z_cm=self.z_cm, thickness_cm=self.thickness_cm))

    @property
    def n_plates(self) -> int:
        return len(self.plates) if self.enabled else 0

    def gamma_transmission_factor(self) -> float:
        """Fracción total de gammas ambientales que logran atravesar todas las placas."""
        if not self.enabled or not self.plates:
            return 1.0
        total_t = sum(p.thickness_cm for p in self.plates)
        return float(np.exp(-self.mu_gamma_cm * total_t))

    def gamma_transmission_for_z(self, z_cm: float) -> float:
        """Atenuación gamma acumulada por todas las placas ubicadas por encima de `z_cm`."""
        if not self.enabled or not self.plates:
            return 1.0
        thick_above = sum(p.thickness_cm for p in self.plates if p.z_cm > z_cm)
        if thick_above <= 0.0:
            return 1.0
        return float(np.exp(-self.mu_gamma_cm * thick_above))

    def interact_plate(
        self,
        plate: LeadPlate,
        energy_mev: float,
        direction: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[float, np.ndarray, bool]:
        """Calcula la pérdida de energía y dispersión angular al cruzar una placa específica."""
        if not self.enabled or plate.thickness_cm <= 0.0:
            return float(energy_mev), direction.copy(), False

        cos_theta = abs(float(direction[2]))
        if cos_theta < 1e-4:
            cos_theta = 1e-4

        path_in_lead = plate.thickness_cm / cos_theta
        # Pérdida por ionización + término radiativo relevante a E >> 100 GeV
        edep_ion = float(self.dEdx_mev_cm * path_in_lead)
        mass_thickness_g_cm2 = self.density_g_cm3 * path_in_lead
        edep_rad = float(self.b_rad_cm2_g * mass_thickness_g_cm2 * max(energy_mev, 0.0))
        edep = edep_ion + edep_rad

        if energy_mev <= edep:
            return 0.0, direction.copy(), True

        remaining_mev = float(energy_mev - edep)

        # Dispersión múltiple de Coulomb (Highland / Lynch-Dahl, PDG)
        # theta_0 = (13.6 MeV / (beta * p)) * sqrt(x / X0) * [1 + 0.038 * ln(x / X0)]
        x_over_x0 = path_in_lead / self.radiation_length_x0_cm
        p_mev = max(energy_mev, 1.0)
        m_mu = 105.6583755
        beta = float(np.sqrt(max(1.0 - (m_mu / (p_mev + m_mu)) ** 2, 1e-4)))
        log_term = 1.0 + 0.038 * np.log(max(x_over_x0, 1e-3))
        theta_0 = (13.6 / (beta * p_mev)) * np.sqrt(x_over_x0) * max(log_term, 0.1)

        d_theta_x = float(rng.normal(0.0, theta_0))
        d_theta_y = float(rng.normal(0.0, theta_0))

        # Rotación ortogonal pequeña en el marco transversal del rayo
        d = np.asarray(direction, dtype=float)
        d_norm = np.linalg.norm(d)
        if d_norm > 0:
            d = d / d_norm
        if abs(d[2]) < 0.99:
            ref = np.array([0.0, 0.0, 1.0])
        else:
            ref = np.array([1.0, 0.0, 0.0])
        u = np.cross(d, ref)
        u /= np.linalg.norm(u)
        v = np.cross(d, u)

        new_dir = d + d_theta_x * u + d_theta_y * v
        norm = np.linalg.norm(new_dir)
        if norm > 0:
            new_dir /= norm

        return remaining_mev, new_dir, False

    def interact_muon(
        self,
        energy_mev: float,
        direction: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[float, np.ndarray, bool]:
        """Aplica la interacción del muón con todas las placas configuradas en orden."""
        if not self.enabled or not self.plates:
            return float(energy_mev), direction.copy(), False

        ordered = sorted(
            self.plates,
            key=lambda p: -p.z_cm if float(direction[2]) <= 0.0 else p.z_cm,
        )
        e_curr = float(energy_mev)
        d_curr = np.asarray(direction, dtype=float).copy()
        for plate in ordered:
            e_curr, d_curr, stopped = self.interact_plate(plate, e_curr, d_curr, rng)
            if stopped:
                return 0.0, d_curr, True
        return e_curr, d_curr, False
