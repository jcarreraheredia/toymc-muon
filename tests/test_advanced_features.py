"""Tests de los modelos avanzados: radiación volcánica, placa de plomo y filtro Deep Learning."""

from __future__ import annotations

import numpy as np
import pytest

from muontoy.background import get_volcanic_environment, sample_compton_edep_mev, generate_environmental_noise
from muontoy.shield import LeadShield
from muontoy.ml import MLMuonFilter, MuonDeepClassifier
from muontoy.geometry import build_detector
from muontoy.config import DEFAULTS, load_config
from muontoy.simulate import Event, Hit


def test_volcanic_environments() -> None:
    coto = get_volcanic_environment("cotopaxi")
    assert "Cotopaxi" in coto.name
    assert coto.gamma_flux_cm2_s > 0
    assert coto.max_gamma_energy_mev >= 2.6

    anti = get_volcanic_environment("antisana")
    assert "Antisana" in anti.name
    assert anti.gamma_flux_cm2_s > coto.gamma_flux_cm2_s  # Dacitas más radiactivas

    with pytest.raises(ValueError):
        get_volcanic_environment("volcan_desconocido_xyz")


def test_compton_sampling() -> None:
    rng = np.random.default_rng(123)
    # Gamma de 1.46 MeV (K-40) -> Borde Compton ~ 1.24 MeV
    edeps = [sample_compton_edep_mev(1.46, rng) for _ in range(500)]
    assert min(edeps) >= 0.05
    assert max(edeps) <= 1.25


def test_lead_shield() -> None:
    rng = np.random.default_rng(456)
    shield = LeadShield({"enabled": True, "thickness_cm": 2.0, "z_cm": 15.0})

    # Transmisión de gammas: para 2 cm de plomo debe ser ~ 30% (atenuación > 65%)
    trans = shield.gamma_transmission_factor()
    assert 0.25 <= trans <= 0.35

    # Muón de 4 GeV atraviesa perdiendo ~25 MeV
    rem_mev, new_dir, is_stopped = shield.interact_muon(
        energy_mev=4000.0,
        direction=np.array([0.0, 0.0, -1.0]),
        rng=rng,
    )
    assert not is_stopped
    assert 3950.0 <= rem_mev <= 3985.0
    assert np.allclose(np.linalg.norm(new_dir), 1.0)

    # Muón lento de 10 MeV es absorbido completamente
    rem_slow, _, is_stopped_slow = shield.interact_muon(
        energy_mev=10.0,
        direction=np.array([0.0, 0.0, -1.0]),
        rng=rng,
    )
    assert is_stopped_slow
    assert rem_slow == 0.0


def test_ml_filter() -> None:
    ml = MLMuonFilter({"enabled": True, "threshold": 0.50})
    
    # Traza perfecta (4 capas, chi2 bajo)
    good_features = np.array([0.5, 4.0, 8.2, 0.0, 1.8, 10.0, 1.2], dtype=np.float32)
    p_good = ml.predict_muon_probability(good_features)
    assert p_good >= 0.70

    # Evento de fondo espurio (solo 1-2 capas, chi2 alto / desalineado)
    bad_features = np.array([45.0, 2.0, 1.2, 0.9, 15.0, 30.0, 8.0], dtype=np.float32)
    p_bad = ml.predict_muon_probability(bad_features)
    assert p_bad < 0.50
