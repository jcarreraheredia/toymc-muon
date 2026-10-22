"""Propiedades de los centelladores usados en la simulación.

Unidades internas del proyecto:
- longitudes: cm
- energía: MeV
- tiempo: ns
- densidad: g/cm^3

Nota didáctica:
`dEdx_mev_cm` es una simplificación. Un muón relativista cerca del mínimo
de ionización pierde aproximadamente 2 MeV por centímetro en plástico.
Más adelante podemos reemplazar este número por una curva de Bethe-Bloch.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    """Propiedades básicas de un centellador plástico."""

    name: str
    density_g_cm3: float
    dEdx_mev_cm: float
    light_yield_ph_mev: float
    attenuation_length_cm: float
    refractive_index: float
    decay_time_ns: float


MATERIALS: dict[str, Material] = {
    "EJ200": Material(
        name="EJ200",
        density_g_cm3=1.023,
        dEdx_mev_cm=2.0,
        light_yield_ph_mev=10_000.0,
        attenuation_length_cm=200.0,
        refractive_index=1.58,
        decay_time_ns=2.1,
    ),
    "BC408": Material(
        name="BC408",
        density_g_cm3=1.032,
        dEdx_mev_cm=2.0,
        light_yield_ph_mev=10_000.0,
        attenuation_length_cm=210.0,
        refractive_index=1.58,
        decay_time_ns=2.1,
    ),
}


def get_material(name: str) -> Material:
    """Devuelve el material pedido o lanza un error con las opciones válidas."""

    key = name.upper()
    if key not in MATERIALS:
        opciones = ", ".join(sorted(MATERIALS))
        raise ValueError(f"Material desconocido: {name!r}. Opciones: {opciones}")
    return MATERIALS[key]
