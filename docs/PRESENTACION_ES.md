# Avance del Proyecto: Simulador Monte Carlo para Muografía Volcánica (`muontoy` v2.0)

**Fecha de actualización:** Diciembre 2026
**Ramas sincronizadas:** `main` y `volcano-ml` (rama ligera sin PyTorch: `simple-geometry`)
**Estado:** Versión 2.0 completa (física volcánica 3D, 6 geometrías, ML entrenado en CUDA, app web y endurecimiento de seguridad)
**Calidad de software:** Suite automatizada `pytest` (82 pruebas: física, geometría, ML, volcán 3D y seguridad) + CI en GitHub Actions

---

## 1. Resumen Ejecutivo y Motivación

El objetivo de `muontoy` es proporcionar un **simulador Monte Carlo modular, transparente y reproducible** para el diseño y caracterización de telescopios de **muones cósmicos** basados en **centelladores plásticos (EJ-200 / BC-408)** y **fotomultiplicadores de silicio (SiPM onsemi `MicroFC-60035`)**, orientado a la **muografía volcánica en los Andes ecuatorianos (Cotopaxi y Antisana)**.

### ¿Por qué simular antes de construir?
1. **Comparar 6 geometrías de centelladores** (barras rectangulares, baldosas, barras triangulares encastradas tipo MURAVES/MINOS, tubos sólidos/huecos, pirámides truncadas y hexágonos tipo panal) con intersecciones y volúmenes 3D exactos.
2. **Evaluar estrategias de supresión de fondo**: blindaje multi-placa de plomo (Pb), enfriamiento natural en montaña, Tiempo de Vuelo bidireccional (ToF) y filtrado por Machine Learning.
3. **Estimar tasas y viabilidad volcánica**: predecir opacidad integrada en roca, energía mínima `E_min`, precisión estadística en densidad y tiempos de campaña mediante modelos 3D heterogéneos.
4. **Entrenar y validar clasificadores de IA de forma reproducible** antes de recolectar datos reales en campo.

---

## 2. Cadena Completa de Simulación (v2.0)

```text
[1. Fuente Cósmica]
      (cos^n(theta), haz de calibración, o flujo continuo acoplado E-theta Guan 2015)
      |
      v
[2. Transporte en Volcán 3D Heterogéneo]
      (ParametricVolcano3D o archivos DEM / voxel / malla OBJ/STL; Groom et al. 2001)
      |
      v
[3. Geometría 3D (6 formas) + Blindaje Multi-Placa Pb]
      (Intersección exacta rayo-sólido, MCS Highland/Lynch-Dahl y atenuación gamma)
      |
      v
[4. Pérdida de Energía (dE/dx) y Transporte Óptico]
      (Landau asimétrico Chambers-Mallows-Stuck, Poisson ~10^4 ph/MeV, atenuación)
      |
      v
[5. Fotodetección SiPM MicroFC-60035 y Ruido Ambiental]
      (PDE, saturación de 18,980 microceldas, DCR térmico, OCT, afterpulsing, gammas)
      |
      v
[6. Trigger, Tracking 3D por Centroide Ponderado y ToF]
      (Coincidencia temporal, ajuste lineal 3D, ángulo de quiebre kink y Δt ToF)
      |
      v
[7. Filtrado PyTorch Residual DNN (16 observables)]
      (Calibración por temperatura, checkpoint weights_only=True, inferencia en vivo)
```

---

## 3. Fundamento Físico y Novedades Principales frente a v1.0

### 3.1. Flujo Continuo Acoplado Guan-2015 y Rotación de Marco (`source.py`)
Además del muestreo tradicional $\cos^n\theta$ (conservando `cos_power: 10.0` en `configs/default.yaml`), v2.0 implementa la parametrización de **Guan et al. (2015)** con curvatura terrestre ($\cos\theta^*$) y decaimiento atmosférico de muones casi horizontales. Los rayos celestes se rotan explícitamente al marco inclinado del telescopio (`telescope_frame_basis(tilt_deg)`) preservando el vector exacto de línea de visión (`los_dx`, `los_dy`, `los_dz`) para el ray-tracing sobre el volcán.

### 3.2. Seis Geometrías de Centelladores y Tracking Ponderado (`geometry.py`, `tracking.py`)
- `bars`: barras rectangulares cruzadas X-Y-X-Y.
- `tiles`: matrices de baldosas cuadradas.
- `triangular_bars`: prismas triangulares entrelazados que mejoran la resolución por interpolación de carga.
- `tubes`: cilindros sólidos o huecos orientables (`x`, `y`, `z`).
- `pyramids`: pirámides o troncos piramidales cuadrados.
- `hexagons`: celdas hexagonales en empaquetamiento compacto.

La reconstrucción 3D utiliza centroides ponderados por fotoelectrones en cada capa y calcula además el ángulo de quiebre frontal-trasero (`kink_angle_deg`) para detectar dispersión múltiple.

### 3.3. Blindaje Multi-Placa de Plomo y Volcán 3D Multi-Formato (`shield.py`, `volcano_model.py`)
- `LeadShield` soporta `1` a `N` placas de plomo ordenadas según la dirección de propagación del muón, avanzando exactamente a cada plano `z = z_Pb` (sin el artefacto de pivote de la versión temprana), aplicando dispersión múltiple de Coulomb (Highland / Lynch–Dahl), pérdida radiativa y atenuación gamma.
- `volcano_model.py` incorpora `ParametricVolcano3D` (basamento denso `2.85 g/cm^3`, edificio andesítico `2.50 g/cm^3`, conducto/cámara de baja densidad `1.55–1.75 g/cm^3`) y cargadores validados para `.asc`, `.csv`, `.xyz`, `.npz`, `.npy`, `.tif/.tiff`, `.obj` y `.stl`.

---

## 4. Pipeline de Machine Learning Entrenado en CUDA (60,000 eventos)

Se construyó un dataset unificado multiclase de **60,000 eventos** (`10,000 x 6` geometrías; `train=42,000`, `val=9,000`, `test=9,000`) con **16 observables físicos** y 5 poblaciones (`signal_volcano_muon`, `soft_scattered_muon`, `backward_sky_muon`, `gamma_compton_em`, `accidental_sipm_noise`), entrenado en una GPU **NVIDIA GeForce GTX 1650** (`torch 2.14.1+cu126`, `38.9 MiB` VRAM pico, `134.4 s` en total).

### 4.1. Comparativa Global en Conjunto de Test (`9,000` eventos)

| Modelo | ROC-AUC | PR-AUC | F1 | Brier | ECE | Rechazo fondo @95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch Residual DNN (CUDA)** | **0.9495** | **0.9350** | **0.8589** | **0.0889** | **0.0151** | **78.69%** |
| GBDT (`HistGradientBoosting`) | 0.9543 | 0.9423 | 0.8656 | 0.0851 | 0.0107 | 79.94% |
| Cortes clásicos ($\chi^2$ + ToF + kink) | 0.7310 | 0.7138 | 0.5119 | 0.2304 | 0.1473 | 15.39% |

- **Validación cruzada estratificada (3 folds, `MuonResidualDNN`):** `ROC-AUC = 0.9414 ± 0.0015`, `F1 = 0.8508 ± 0.0021`.
- **Variables más influyentes (Integrated Gradients):** `kink_angle_deg` (22.9%), `pe_total` (18.5%), `total_edep_mev` (14.5%), `n_fired_layers` (9.4%) y `pe_ratio_max_min` (6.9%).

### 4.2. Rendimiento por Geometría y Generalización a Forma No Vista (LOGO)

| Geometría | DNN AUC | GBDT AUC | Clásico AUC | DNN Rech@95% | LOGO AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bars` | 0.9501 | 0.9573 | 0.7332 | 80.48% | 0.9373 |
| `triangular_bars` | 0.9676 | 0.9711 | 0.7245 | 83.52% | 0.8313 |
| `tubes` | 0.9398 | 0.9436 | 0.6861 | 76.97% | 0.9172 |
| `pyramids` | 0.9140 | 0.9155 | 0.7400 | 70.30% | 0.8867 |
| `hexagons` | 0.9574 | 0.9636 | 0.7554 | 81.33% | 0.9466 |
| `tiles` | 0.9587 | 0.9658 | 0.7809 | 81.58% | 0.9503 |

Diagrama de alta resolución: [`docs/arquitectura_ml_muontoy.png`](arquitectura_ml_muontoy.png).

---

## 5. Aplicación Web Interactiva y Resultados de Referencia

- **Modo Libro (Guiado):** 5 capítulos didácticos con simulaciones en vivo y glosario integrado.
- **Modo Laboratorio (Libre):** 3 KPIs principales, visor 3D multi-traza e individual, historial de sesión con restauración y deltas `Δ`, Planificador Volcánico con **Mapa 3D / Cargar Modelo**, y panel **Evaluación ML (PyTorch)** con animación paso a paso de activaciones reales (`P1`–`P6`).
- **Resultados curados v2.0:** la carpeta [`results/`](../results/README.md) contiene 7 corridas reproducibles de referencia (`500` eventos, semilla `12345`), incluyendo `volcano_cotopaxi_ml` con inferencia real de `residual_dnn` y las 6 geometrías de centelladores.

---

## 6. Endurecimiento de Ciberseguridad y Reproducibilidad

- **Sin deserialización insegura (`pickle`):** `torch.load(..., weights_only=True)` para checkpoints PyTorch (listas nativas para `scaler_mean`/`scaler_std`) y `np.load(..., allow_pickle=False)` en todo el repositorio.
- **Límites defensivos en cargadores 3D:** tope de `15 MB`, validación de dimensiones DEM/voxel, límite de `50,000` triángulos en `.obj`/`.stl`, validación de índices OBJ, protección contra *decompression bombs* en Pillow e interpolación rápida `cKDTree` en CSV disperso.
- **Protección de despliegue web y CI:** borrado garantizado de archivos temporales, escape HTML, validación de barridos, modo público de solo lectura (`MUONTOY_PUBLIC_MODE=1`), enlace `127.0.0.1` en `iniciar_app.bat` y `permissions: contents: read` en GitHub Actions.

---

## 7. Comandos de Demostración y Reproducibilidad

```powershell
# 1. Ejecutar toda la suite de pruebas (física, geometría, ML, volcán 3D y seguridad)
python -m pytest -q

# 2. Abrir la aplicación web interactiva
python -m streamlit run app.py --server.address 127.0.0.1

# 3. Ejecutar la simulación volcánica Cotopaxi + Residual DNN
python -m muontoy run --config configs/volcano_cotopaxi_ml.yaml --events 500 --seed 12345 --out results/volcano_cotopaxi_ml

# 4. Reproducir todo el pipeline (dataset 60k, entrenamiento CUDA, diagrama y tests)
python scripts/reproduce_all.py --events-per-geometry 10000 --seed 42 --device auto
```

---

## 8. Bibliografía de Respaldo

El catálogo completo de **38 referencias verificadas** (flujo cósmico, Guan 2015, Landau, Groom 2001, SiPM onsemi, MURAVES, Galgóczi 2024, PUMAS, SHAP y geología de Cotopaxi/Antisana) está disponible en [`docs/BIBLIOGRAFIA_ES.md`](BIBLIOGRAFIA_ES.md) y [`docs/referencias.bib`](referencias.bib).
