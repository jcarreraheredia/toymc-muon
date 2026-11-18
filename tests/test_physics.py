"""Tests de la física básica: muestreo, energía, luz y SiPM."""

from __future__ import annotations

import numpy as np
import pytest

from muontoy.energy_loss import deposit_energy
from muontoy.light import collect_photons, collection_efficiency, photons_produced
from muontoy.materials import get_material
from muontoy.sipm import detect, expected_fired_cells
from muontoy.simulate import _binomial_uncertainty
from muontoy.source import sample_cos_power_theta
from muontoy.trigger import accidental_coincidence_rate_hz, evaluate_trigger


def test_cos2_sampling_mean() -> None:
    rng = np.random.default_rng(1)
    theta = sample_cos_power_theta(2.0, 200_000, rng)
    # Para cos^2(theta), E[cos(theta)] = 3/4.
    assert np.mean(np.cos(theta)) == pytest.approx(0.75, abs=0.005)


def test_uniform_cos_sampling_mean() -> None:
    rng = np.random.default_rng(2)
    theta = sample_cos_power_theta(0.0, 200_000, rng)
    # Para n=0, cos(theta) es uniforme en [0,1]; su media es 1/2.
    assert np.mean(np.cos(theta)) == pytest.approx(0.5, abs=0.005)


def test_cos4_sampling_mean() -> None:
    rng = np.random.default_rng(3)
    theta = sample_cos_power_theta(4.0, 200_000, rng)
    # En general E[cos(theta)] = (n+1)/(n+2); para n=4 es 5/6.
    assert np.mean(np.cos(theta)) == pytest.approx(5.0 / 6.0, abs=0.005)


def test_energy_deposit_mean() -> None:
    rng = np.random.default_rng(4)
    material = get_material("EJ200")
    values = [
        deposit_energy(2.0, 1000.0, material, rng, straggling_fraction=0.10)
        for _ in range(20_000)
    ]
    # 2 cm * 2 MeV/cm = 4 MeV.
    assert np.mean(values) == pytest.approx(4.0, abs=0.05)
    assert min(values) >= 0.0
    assert max(values) <= 1000.0


def test_energy_never_exceeds_available() -> None:
    rng = np.random.default_rng(5)
    material = get_material("EJ200")
    for _ in range(1000):
        value = deposit_energy(100.0, 1.0, material, rng, straggling_fraction=0.10)
        assert 0.0 <= value <= 1.0


def test_landau_distribution_physics() -> None:
    rng = np.random.default_rng(42)
    material = get_material("EJ200")
    # Para 1 cm de espesor y muón de 1000 MeV
    values = np.array([
        deposit_energy(1.0, 1000.0, material, rng, straggling_fraction=0.10, model="landau")
        for _ in range(10_000)
    ])
    assert np.all(values >= 0.0)
    assert np.all(values <= 1000.0)

    # 1. En Landau la distribución es asimétrica a la derecha (sesgo positivo): media > mediana
    mean_val = float(np.mean(values))
    median_val = float(np.median(values))
    assert mean_val > median_val, "Landau debe presentar sesgo positivo hacia altas energías"

    # 2. El Most Probable Value (moda empírica) debe estar alrededor de 1.5 - 1.95 MeV para 1 cm
    hist, edges = np.histogram(values, bins=60, range=(0.5, 4.0))
    mpv = float(0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]))
    assert 1.5 <= mpv <= 1.95, f"MPV empírico fuera de rango esperado: {mpv}"


def test_photon_count_order_of_magnitude() -> None:
    rng = np.random.default_rng(6)
    material = get_material("EJ200")
    n_photons = photons_produced(2.0, material, rng)
    # 2 MeV * 10000 fotones/MeV = 20000; toleramos 4 sigma.
    assert abs(n_photons - 20_000) < 4 * np.sqrt(20_000)


def test_collection_efficiency() -> None:
    rng = np.random.default_rng(7)
    material = get_material("EJ200")
    counts = collect_photons(10_000, [0.1, 0.2], rng)

    assert counts.shape == (2,)
    assert counts.sum() <= 10_000
    assert np.mean(counts) > 0


def test_collect_photons_without_sipm() -> None:
    rng = np.random.default_rng(8)
    counts = collect_photons(100, [], rng)
    assert counts.size == 0


def test_sipm_saturation() -> None:
    # A baja luz, la respuesta es casi lineal.
    assert expected_fired_cells(10.0, 22_000) == pytest.approx(10.0, rel=1e-3)
    # A luz enorme, el número de celdas disparadas se acerca a microcells.
    assert expected_fired_cells(1e9, 22_000) <= 22_000
    assert expected_fired_cells(1e9, 22_000) > 21_999


def test_sipm_detect() -> None:
    rng = np.random.default_rng(9)
    config = {
        "pde": 1.0,
        "gain": 1_000_000.0,
        "microcells": 1_000_000,
        "dcr_hz": 0.0,
        "crosstalk": 0.0,
        "integration_window_ns": 100.0,
    }
    result = detect(100, config, rng)
    assert 50 <= result["n_fired"] <= 150
    assert result["charge_pc"] > 0.0


def test_sipm_noise_toggle_and_stochastic() -> None:
    from muontoy.sipm import effective_dcr_hz
    rng = np.random.default_rng(42)

    config = {
        "pde": 0.35,
        "gain": 3_000_000.0,
        "microcells": 18_980,
        "dcr_hz": 1_200_000.0,
        "crosstalk": 0.12,
        "afterpulsing": 0.02,
        "integration_window_ns": 100.0,
        "temperature_c": 21.0,
        "noise_enabled": True,
    }

    # Test DCR por temperatura
    assert effective_dcr_hz(config) == pytest.approx(1_200_000.0)
    config_warm = {**config, "temperature_c": 31.0}
    assert effective_dcr_hz(config_warm) == pytest.approx(2_400_000.0)
    config_cold = {**config, "temperature_c": 11.0}
    assert effective_dcr_hz(config_cold) == pytest.approx(600_000.0)

    # Con ruido activado pero 0 fotones: puede haber cuentas oscuras
    dark_counts = [detect(0, config, rng)["n_fired"] for _ in range(1000)]
    assert sum(dark_counts) > 0

    # Con ruido desactivado y 0 fotones: 0 disparos garantizados
    config_no_noise = {**config, "noise_enabled": False}
    zero_counts = [detect(0, config_no_noise, rng)["n_fired"] for _ in range(100)]
    assert sum(zero_counts) == 0


# TODO (tarea B): agrega aquí un test parametrizado para n = 1, 3, 5.
# El valor esperado es E[cos(theta)] = (n + 1) / (n + 2).
@pytest.mark.parametrize("n",[1,3,5])
def test_cos_power_mean(n):
    rng=np.random.default_rng(100+n)
    theta= sample_cos_power_theta(n,200_000,rng)
    assert np.mean(np.cos(theta))==pytest.approx((n+1)/(n+2),abs=0.005)


def test_trigger_logic() -> None:
    config = {"min_layers": 2, "threshold_pe": 10.0, "window_ns": 5.0}

    assert evaluate_trigger(
        np.array([20, 20, 0, 0]),
        np.array([0.0, 1.0, np.inf, np.inf]),
        config,
    )
    assert not evaluate_trigger(
        np.array([20, 20, 0, 0]),
        np.array([0.0, 100.0, np.inf, np.inf]),
        config,
    )
    assert not evaluate_trigger(
        np.array([20, 0, 0, 0]),
        np.array([0.0, np.inf, np.inf, np.inf]),
        config,
    )


def test_binomial_uncertainty() -> None:
    # 50 de 100 -> p = 0.5, sigma = sqrt(0.5 * 0.5 / 100) = 0.05
    err = _binomial_uncertainty(50, 100)
    assert err == pytest.approx(0.05)

    # 100 de 100 -> p = 1.0, sigma = 0.0
    assert _binomial_uncertainty(100, 100) == pytest.approx(0.0)

    # 0 de 100 -> p = 0.0, sigma = 0.0
    assert _binomial_uncertainty(0, 100) == pytest.approx(0.0)

    # Casos no definidos
    assert _binomial_uncertainty(0, 0) is None
    assert _binomial_uncertainty(10, 5) is None
    assert _binomial_uncertainty(-1, 10) is None


def test_accidental_coincidence_rates() -> None:
    # 2 capas con R1 = 1000 Hz, R2 = 1000 Hz y ventana de 20 ns
    # R_acc = 2 * tau * R1 * R2 = 2 * 20e-9 * 1e3 * 1e3 = 0.04 Hz
    r_acc_2 = accidental_coincidence_rate_hz([1000.0, 1000.0], window_ns=20.0, min_layers=2)
    assert r_acc_2 == pytest.approx(0.04, rel=1e-3)

    # 3 capas con R = 1000 Hz y ventana de 20 ns
    # R_acc = 3 * tau^2 * R^3 = 3 * (2e-8)^2 * 1e9 = 1.2e-6 Hz
    r_acc_3 = accidental_coincidence_rate_hz([1000.0, 1000.0, 1000.0], window_ns=20.0, min_layers=3)
    assert r_acc_3 == pytest.approx(1.2e-6, rel=1e-3)

    # Caso con menos capas que min_layers
    assert accidental_coincidence_rate_hz([1000.0], window_ns=20.0, min_layers=2) == 0.0
