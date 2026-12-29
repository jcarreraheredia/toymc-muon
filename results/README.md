# Resultados curados de referencia (muontoy v2.0)

Esta carpeta conserva 7 corridas reproducibles de referencia generadas con la versión **v2.0** (`500` eventos, semilla `12345`), incluyendo la simulación volcánica completa sobre Cotopaxi (`residual_dnn` cargado con `weights_only=True`) y las 6 geometrías de centelladores.

Las corridas adicionales creadas por el usuario en `results/` siguen ignoradas por `.gitignore`.

## Tabla resumen

| Corrida | Configuración | Eventos | Cruzan todas | Triggers | Tasa [Hz] | Res. angular [°] | Modelo ML | Archivos |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `volcano_cotopaxi_ml` | Cotopaxi 3D + Guan-2015 + Pb x3 + Residual DNN | 500 | 36 | 55 | 0.0004 | 2.89 | `residual_dnn` | [summary.json](volcano_cotopaxi_ml/summary.json) / [geometry_3d.png](volcano_cotopaxi_ml/plots/geometry_3d.png) |
| `default_bars` | Barras rectangulares X-Y-X-Y (`cos_power: 10.0`, Landau) | 500 | 48 | 59 | 0.7549 | 6.72 | `residual_dnn` | [summary.json](default_bars/summary.json) / [geometry_3d.png](default_bars/plots/geometry_3d.png) |
| `triangular_bars` | Barras triangulares encastradas | 500 | 11 | 17 | 0.7975 | 10.79 | `residual_dnn` | [summary.json](triangular_bars/summary.json) / [geometry_3d.png](triangular_bars/plots/geometry_3d.png) |
| `tubes` | Tubos cilíndricos centelladores | 500 | 8 | 14 | 0.6568 | 5.15 | `residual_dnn` | [summary.json](tubes/summary.json) / [geometry_3d.png](tubes/plots/geometry_3d.png) |
| `pyramids` | Pirámides / troncos cuadrados | 500 | 5 | 13 | 0.7719 | 41.48 | `residual_dnn` | [summary.json](pyramids/summary.json) / [geometry_3d.png](pyramids/plots/geometry_3d.png) |
| `hexagons` | Hexágonos en panal | 500 | 11 | 12 | 0.7125 | 38.29 | `residual_dnn` | [summary.json](hexagons/summary.json) / [geometry_3d.png](hexagons/plots/geometry_3d.png) |
| `tiles` | Baldosas cuadradas (`tiles`) | 500 | 17 | 24 | 1.7593 | 14.79 | `residual_dnn` | [summary.json](tiles/summary.json) / [geometry_3d.png](tiles/plots/geometry_3d.png) |

## Reproducción

```bash
python -m muontoy run --config configs/volcano_cotopaxi_ml.yaml --events 500 --seed 12345 --out results/volcano_cotopaxi_ml
python -m muontoy run --config configs/default.yaml --events 500 --seed 12345 --out results/default_bars
python -m muontoy run --config configs/triangular_bars.yaml --events 500 --seed 12345 --out results/triangular_bars
python -m muontoy run --config configs/tubes.yaml --events 500 --seed 12345 --out results/tubes
python -m muontoy run --config configs/pyramids.yaml --events 500 --seed 12345 --out results/pyramids
python -m muontoy run --config configs/hexagons.yaml --events 500 --seed 12345 --out results/hexagons
python -m muontoy run --config configs/tiles.yaml --events 500 --seed 12345 --out results/tiles
```

> **Nota:** `results/default_bars` usa la configuración actual `configs/default.yaml` (`cos_power: 10.0`).
