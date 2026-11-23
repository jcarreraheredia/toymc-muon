"""Carga y validación de la configuración YAML.

La idea es que puedas cambiar la simulación sin tocar el código de física.
Los valores que no pongas en el YAML se completan con los valores por
defecto de este archivo.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


DEFAULTS: dict[str, Any] = {
    "run": {
        "seed": 12345,
        "n_events": 5000,
        "output_dir": "results/default",
    },
    "source": {
        "kind": "cosmic",
        "flux_vertical": 70.0,
        "cos_power": 2.0,
        "energy_model": "power_law",
        "e_min_gev": 1.0,
        "e_max_gev": 100.0,
        "energy_alpha": 2.7,
        "area_cm": [40.0, 40.0],
        "distance_cm": 60.0,
        "beam_energy_gev": 4.0,
        "beam_sigma_energy_gev": 0.0,
        "beam_direction": [0.0, 0.0, -1.0],
        "beam_sigma_xy_cm": 0.0,
    },
    "detector": {
        "material": "EJ200",
        "layers": [],
    },
    "light": {
        "coupling_efficiency": 0.10,
    },
    "sipm": {
        "model": "MicroFC-60035",
        "noise_enabled": True,
        "temperature_c": 21.0,
        "pde": 0.35,
        "gain": 3_000_000.0,
        "microcells": 18_980,
        "dcr_hz": 1_200_000.0,
        "crosstalk": 0.12,
        "afterpulsing": 0.02,
        "integration_window_ns": 100.0,
        "sigma_time_ns": 0.10,
        "simulate_unhit_noise": True,
    },
    "energy_loss": {
        "model": "constant",
        "straggling_fraction": 0.10,
    },
    "trigger": {
        "min_layers": 3,
        "threshold_pe": 10.0,
        "window_ns": 20.0,
    },
    "environmental_background": {
        "enabled": False,
        "environment": "cotopaxi",
        "interaction_prob_per_cm": 0.06,
    },
    "lead_shield": {
        "enabled": False,
        "thickness_cm": 2.0,
        "z_cm": 15.0,
    },
    "ml_filter": {
        "enabled": False,
        "threshold": 0.50,
        "model_type": "deep_learning",
    },
    "volcano_mode": {
        "enabled": False,
        "target": "cotopaxi",
        "tilt_deg": 10.0,
        "rock_path_m": 800.0,
        "rock_density_g_cm3": 2.65,
        "tof_filter": True,
        "fast_output_ps": 300.0,
        "panel_area_m2": 1.0,
        "n_panels": 1,
        "exposure_months": 6.0,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Combina dos diccionarios recursivamente sin modificar los originales."""

    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    """Lee un YAML, lo mezcla con los valores por defecto y lo valida."""

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"No encontré el archivo de configuración: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        user_config = yaml.safe_load(handle) or {}

    if not isinstance(user_config, dict):
        raise ValueError("El archivo YAML debe contener un diccionario en el nivel superior.")

    config = _deep_merge(DEFAULTS, user_config)
    validate_config(config)
    return config


def _positive(value: Any, name: str) -> float:
    number = float(value)
    if number <= 0:
        raise ValueError(f"{name} debe ser positivo; recibí {value!r}.")
    return number


def _between(value: Any, name: str, low: float, high: float) -> float:
    number = float(value)
    if not low <= number <= high:
        raise ValueError(f"{name} debe estar entre {low} y {high}; recibí {value!r}.")
    return number


def validate_config(config: dict[str, Any]) -> None:
    """Revisa que la configuración tenga sentido antes de simular."""

    run = config["run"]
    if int(run["n_events"]) <= 0:
        raise ValueError("run.n_events debe ser mayor que cero.")

    source = config["source"]
    source_kind = str(source["kind"]).lower()
    if source_kind not in {"cosmic", "beam"}:
        raise ValueError("source.kind debe ser 'cosmic' o 'beam'.")

    if source_kind == "cosmic":
        if float(source["cos_power"]) < 0:
            raise ValueError("source.cos_power no puede ser negativo.")
        area = source["area_cm"]
        if len(area) != 2:
            raise ValueError("source.area_cm debe tener dos componentes: [ancho_x, ancho_y].")
        _positive(area[0], "source.area_cm[0]")
        _positive(area[1], "source.area_cm[1]")
        if float(source["distance_cm"]) < 0:
            raise ValueError("source.distance_cm no puede ser negativo.")

    energy_model = str(source["energy_model"]).lower()
    if energy_model not in {"power_law", "fixed", "gaussian"}:
        raise ValueError("source.energy_model debe ser 'power_law', 'fixed' o 'gaussian'.")
    if energy_model == "power_law":
        if float(source["e_min_gev"]) <= 0:
            raise ValueError("source.e_min_gev debe ser positivo.")
        if float(source["e_min_gev"]) >= float(source["e_max_gev"]):
            raise ValueError("source.e_min_gev debe ser menor que source.e_max_gev.")
        if float(source["energy_alpha"]) <= 0:
            raise ValueError("source.energy_alpha debe ser positivo.")
    if energy_model == "gaussian" and float(source["beam_sigma_energy_gev"]) < 0:
        raise ValueError("source.beam_sigma_energy_gev no puede ser negativo.")

    direction = source["beam_direction"]
    if len(direction) != 3:
        raise ValueError("source.beam_direction debe tener tres componentes.")
    norm = sum(float(component) ** 2 for component in direction) ** 0.5
    if norm <= 0:
        raise ValueError("source.beam_direction no puede ser el vector nulo.")

    layers = config["detector"]["layers"]
    if not layers:
        raise ValueError("detector.layers debe contener al menos una capa.")

    names: set[str] = set()
    for index, layer in enumerate(layers):
        name = str(layer.get("name", f"capa_{index}"))
        if name in names:
            raise ValueError(f"Hay dos capas con el mismo nombre: {name!r}.")
        names.add(name)

        kind = str(layer.get("kind", "bars")).lower()
        if kind not in {"bars", "tiles"}:
            raise ValueError(f"detector.layers[{index}].kind debe ser 'bars' o 'tiles'.")

        if "z_cm" not in layer:
            raise ValueError(f"detector.layers[{index}] necesita z_cm.")
        _positive(layer.get("thickness_cm", 0), f"detector.layers[{index}].thickness_cm")

        if kind == "bars":
            axis = str(layer.get("axis", "x")).lower()
            if axis not in {"x", "y"}:
                raise ValueError(f"detector.layers[{index}].axis debe ser 'x' o 'y'.")
            if int(layer.get("count", 0)) <= 0:
                raise ValueError(f"detector.layers[{index}].count debe ser positivo.")
            _positive(layer.get("width_cm", 0), f"detector.layers[{index}].width_cm")
            _positive(layer.get("length_cm", 0), f"detector.layers[{index}].length_cm")
            _positive(layer.get("pitch_cm", 0), f"detector.layers[{index}].pitch_cm")
            sipm_ends = str(layer.get("sipm_ends", "both")).lower()
            if sipm_ends not in {"both", "positive", "negative", "none"}:
                raise ValueError(
                    f"detector.layers[{index}].sipm_ends debe ser "
                    "'both', 'positive', 'negative' o 'none'."
                )
        else:
            grid = layer.get("grid", [0, 0])
            if len(grid) != 2 or int(grid[0]) <= 0 or int(grid[1]) <= 0:
                raise ValueError(f"detector.layers[{index}].grid debe ser [nx, ny] con enteros positivos.")
            tile_size = layer.get("tile_size_cm", [0, 0])
            if len(tile_size) != 2:
                raise ValueError(f"detector.layers[{index}].tile_size_cm debe ser [sx, sy].")
            _positive(tile_size[0], f"detector.layers[{index}].tile_size_cm[0]")
            _positive(tile_size[1], f"detector.layers[{index}].tile_size_cm[1]")
            pitch = layer.get("pitch_cm", [0, 0])
            if len(pitch) != 2:
                raise ValueError(f"detector.layers[{index}].pitch_cm debe ser [px, py].")
            _positive(pitch[0], f"detector.layers[{index}].pitch_cm[0]")
            _positive(pitch[1], f"detector.layers[{index}].pitch_cm[1]")
            sipm = str(layer.get("sipm", "face")).lower()
            if sipm not in {"face", "corner", "none"}:
                raise ValueError(
                    f"detector.layers[{index}].sipm debe ser 'face', 'corner' o 'none'."
                )

    trigger = config["trigger"]
    min_layers = int(trigger["min_layers"])
    if not 1 <= min_layers <= len(layers):
        raise ValueError("trigger.min_layers debe estar entre 1 y el número de capas.")
    if float(trigger["threshold_pe"]) < 0:
        raise ValueError("trigger.threshold_pe no puede ser negativo.")
    _positive(trigger["window_ns"], "trigger.window_ns")

    sipm = config["sipm"]
    _between(sipm["pde"], "sipm.pde", 0.0, 1.0)
    _between(sipm["crosstalk"], "sipm.crosstalk", 0.0, 1.0)
    if "afterpulsing" in sipm:
        _between(sipm["afterpulsing"], "sipm.afterpulsing", 0.0, 1.0)
    if int(sipm["microcells"]) <= 0:
        raise ValueError("sipm.microcells debe ser positivo.")
    _positive(sipm["gain"], "sipm.gain")
    if float(sipm["dcr_hz"]) < 0:
        raise ValueError("sipm.dcr_hz no puede ser negativo.")
    _positive(sipm["integration_window_ns"], "sipm.integration_window_ns")
    if float(sipm["sigma_time_ns"]) < 0:
        raise ValueError("sipm.sigma_time_ns no puede ser negativo.")

    _between(config["light"]["coupling_efficiency"], "light.coupling_efficiency", 0.0, 1.0)

    energy_loss_model = str(config["energy_loss"]["model"]).lower()
    if energy_loss_model not in ("constant", "gaussian", "landau"):
        raise ValueError(
            f"Modelo de pérdida de energía desconocido: {energy_loss_model!r}. "
            "Valores permitidos: 'constant', 'gaussian', 'landau'."
        )
    if float(config["energy_loss"]["straggling_fraction"]) < 0:
        raise ValueError("energy_loss.straggling_fraction no puede ser negativo.")

    if float(config["source"]["beam_sigma_xy_cm"]) < 0:
        raise ValueError("source.beam_sigma_xy_cm no puede ser negativo.")

    if "environmental_background" in config:
        bg = config["environmental_background"]
        if "interaction_prob_per_cm" in bg:
            _between(bg["interaction_prob_per_cm"], "environmental_background.interaction_prob_per_cm", 0.0, 1.0)

    if "lead_shield" in config:
        ls = config["lead_shield"]
        if float(ls.get("thickness_cm", 0.0)) < 0:
            raise ValueError("lead_shield.thickness_cm no puede ser negativo.")

    if "ml_filter" in config:
        ml = config["ml_filter"]
        if "threshold" in ml:
            _between(ml["threshold"], "ml_filter.threshold", 0.0, 1.0)

    if "volcano_mode" in config:
        vm = config["volcano_mode"]
        if float(vm.get("tilt_deg", 0.0)) < 0 or float(vm.get("tilt_deg", 0.0)) > 90.0:
            raise ValueError("volcano_mode.tilt_deg debe estar entre 0° y 90°.")
        if float(vm.get("fast_output_ps", 0.0)) <= 0:
            raise ValueError("volcano_mode.fast_output_ps debe ser positivo.")


def resolve_output_dir(config: dict[str, Any], override: str | None = None) -> Path:
    """Devuelve la carpeta de salida; si es relativa, la resuelve desde el cwd."""

    raw = override if override is not None else config["run"]["output_dir"]
    path = Path(raw)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path
