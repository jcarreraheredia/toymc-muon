# Bitácora del proyecto muontoy

**Última actualización:** 2026-11-08
**Estado:** v1.0 completa (100% de tareas implementadas). `python -m pytest -q` → **33 passed**.
**Objetivo del proyecto:** simulador Monte Carlo didáctico y riguroso de muones cósmicos atravesando centelladores plásticos con SiPMs, para comparar geometrías, reconstruir trazas y evaluar condiciones de trigger antes de construir un detector.

> **Nota de vigencia:** esta bitácora cubre el historial hasta la versión v1.0 (`2026-11-08`). El registro actualizado de las Fases 3 a 7 (Ubuntu, ruido real SiPM `MicroFC-60035`, modo volcán, Landau por defecto, bibliografía verificada y app web Streamlit v1/v2) se mantiene en [`../JOURNAL.md`](../JOURNAL.md).

> Esta bitácora es un resumen técnico de la conversación y del estado del proyecto.
> La conversación completa sigue en el historial de sesiones de OpenCode.
> Si retomas el proyecto, lee primero esto y el `README.md`.

---

## 1. Cómo retomar

Desde la carpeta del proyecto:

```powershell
cd toymc-muon
python -m pytest -q
python -m muontoy run --config configs/default.yaml --events 5000
```

Para no pisar corridas anteriores puedes usar `--out`:

```powershell
python -m muontoy run --config configs/default.yaml --events 5000 --out results/default_n10
```

**Importante:** `configs/default.yaml` tiene actualmente `cos_power: 10.0`. Ese valor lo dejó el usuario durante sus experimentos. No lo cambies sin preguntar.

---

## 2. Qué está construido

Paquete `muontoy/`:

| Archivo | Responsabilidad |
|---|---|
| `config.py` | Carga y valida el YAML; resuelve la carpeta de salida |
| `materials.py` | Propiedades del centellador (EJ200 por defecto) |
| `geometry.py` | Cajas, barras, tiles e intersección rayo-caja |
| `source.py` | Generación de muones cósmicos o de haz; pesos de Monte Carlo |
| `energy_loss.py` | Energía depositada; modelo MIP constante + fluctuación gaussiana |
| `light.py` | Fotones de centelleo, atenuación y reparto entre SiPMs |
| `sipm.py` | Fotoelectrones, saturación, crosstalk, cuentas oscuras y carga |
| `trigger.py` | Coincidencia entre capas con umbral en p.e. |
| `simulate.py` | Bucle principal, resumen y tasa ponderada |
| `output.py` | Guarda `events.npz`, `summary.json` y figuras |
| `cli.py` | Interfaz de línea de comandos (`python -m muontoy run ...`) |

Además:

- `configs/default.yaml`: configuración base de barras X–Y–X–Y.
- `configs/beam.yaml`: haz vertical de 4 GeV.
- `configs/tiles.yaml`: detector de tiles 3×3.
- `tests/`: tests de física y geometría.
- `scripts/run_sim.py`: atajo de ejecución.
- `results/`: salidas de las corridas (ignoradas por git).

Unidades internas: **cm, MeV, ns y GeV**. La carga se guarda en **pC**.

---

## 3. Configuración actual (`configs/default.yaml`)

| Parámetro | Valor actual |
|---|---|
| `run.seed` | `12345` |
| `run.n_events` | `5000` |
| `source.kind` | `cosmic` |
| `source.flux_vertical` | `70.0` m⁻² sr⁻¹ s⁻¹ |
| `source.cos_power` | **`10.0`** (modificado por el usuario) |
| `source.energy_model` | `power_law` |
| `source.e_min_gev`, `e_max_gev` | `1.0`, `100.0` |
| `source.energy_alpha` | `2.7` |
| `source.area_cm` | `[40.0, 40.0]` |
| `source.distance_cm` | `60.0` |
| `detector.layers` | 4 capas: X–Y–X–Y |
| `z_cm` de las capas | `0, 10, 20, 30` |
| Tipo de capa | `bars` |
| `count` por capa | `5` |
| `thickness_cm`, `width_cm`, `length_cm` | `1.0`, `5.0`, `25.0` |
| `pitch_cm` | `5.2` (quedan huecos entre barras) |
| `sipm_ends` | `both` |
| `light.coupling_efficiency` | `0.10` |
| `sipm.pde` | `0.40` |
| `sipm.microcells` | `22000` |
| `sipm.gain` | `1e6` |
| `sipm.dcr_hz` | `100000` |
| `sipm.crosstalk` | `0.10` |
| `energy_loss.model` | `constant` |
| `energy_loss.straggling_fraction` | `0.10` |
| `trigger.min_layers` | `3` |
| `trigger.threshold_pe` | `10.0` |
| `trigger.window_ns` | `20.0` |

> El `README.md` describe el caso base con `cos_power: 2.0`. Los números de 143 eventos que cruzan todo y 191 triggers corresponden a ese caso, no a la configuración actual con `n = 10`.

---

## 4. Resultados de referencia

Corridas con 5000 eventos, semilla `12345`, geometría base de barras:

| Corrida | `cos_power` | Cruzan todo | Triggers | Eficiencia | Tasa de fuente | Tasa de trigger |
|---|---:|---:|---:|---:|---:|---:|
| `results/default/` (caso base original) | 2.0 | 143 | 191 | 3.82 % | 23.46 Hz | 0.896 Hz |
| `results/cos4/` | 4.0 | 232 | 315 | 6.30 % | 14.07 Hz | 0.887 Hz |
| `results/cos10/` (config actual) | 10.0 | 463 | 613 | 12.26 % | 6.40 Hz | 0.784 Hz |
| `results/cos0/` | 0.0 | 50 | 71 | 1.42 % | 70.37 Hz | 0.999 Hz |

Observaciones:

- Al aumentar `n`, **más muones llegan al detector** (mayor aceptancia geométrica) pero **el flujo total normalizado baja**. El producto de ambos efectos deja la tasa de trigger casi plana entre ~0.78 y ~1.0 Hz.
- La `trigger_efficiency` es 100 % **entre los muones que cruzan todas las capas**, porque las señales típicas son de cientos de p.e. y el umbral es de solo 10 p.e. La limitación real es la geometría, no la detección.
- La corrida `results/tiles/` usa tiles 3×3 de 10×10 cm² con 500 eventos y una fuente de 50×50 cm²: 19 cruzan todo, 26 triggers, tasa ~1.91 Hz.
- La corrida `results/beam/` usa haz vertical de 4 GeV: 500 de 500 eventos cruzan todas las capas y disparan; no tiene tasa física (`weighted_rate_hz = null`).

---

## 5. Conceptos explicados durante la conversación

### 5.1 Aceptancia vs flujo

`cos_power = n` controla cuán vertical es la distribución angular:

```text
f(θ) ∝ cosⁿθ sinθ,   0 ≤ θ < π/2
E[cosθ] = (n + 1) / (n + 2)
```

- `n` grande → distribución muy vertical → más muones entran al detector.
- `n` grande → el flujo total integrado en el hemisferio es menor, porque se concentra cerca de la vertical.
- El número de triggers sube, pero la tasa física no necesariamente sube: hay que multiplicar por el flujo normalizado.

### 5.2 Monte Carlo

El programa es un Monte Carlo escrito a mano con NumPy, no Geant4. Cada evento es una **historia posible** del muón; promediar muchas historias aproxima el resultado físico.

Procesos aleatorios principales:

| Etapa | Distribución |
|---|---|
| Dirección del muón | Uniforme transformada (inversa de la CDF) |
| Ángulo azimutal y posición inicial | Uniforme |
| Energía | Ley de potencias (inversa de la CDF) o normal |
| Pérdida de energía | Normal (Landau queda pendiente) |
| Fotones de centelleo | Poisson |
| Reparto de fotones | Multinomial |
| Fotoelectrones (PDE) | Binomial |
| Cuentas oscuras | Poisson |
| Crosstalk y saturación | Binomial |
| Tiempo de centelleo | Exponencial |
| Jitter temporal | Normal |

El trigger es determinista una vez muestreadas las señales.

**Muestreo angular (inverse transform sampling):**

```text
u ~ Uniforme(0, 1)
cosθ = u^(1/(n+1))
```

NumPy solo genera números uniformes; las demás distribuciones se obtienen por transformaciones o directamente con `np.random.default_rng(seed)`.

**Monte Carlo con pesos:**

Para la fuente cósmica, cada evento lleva un peso:

```text
R_fuente = I_v · A · ∫ cosⁿθ dΩ
w = R_fuente / N
R_trigger = Σ wᵢ   (solo eventos con trigger)
```

Por eso “número de triggers” y “tasa física” son cosas distintas.

### 5.3 Convergencia y error estadístico

Con `cos_power = 10.0`, semilla `2026`:

| N | Triggers | Fracción | Tasa estimada | Incertidumbre |
|---:|---:|---:|---:|---:|
| 500 | 70 | 14.0 % | 0.896 Hz | ±0.099 Hz |
| 2 000 | 239 | 11.95 % | 0.765 Hz | ±0.046 Hz |
| 10 000 | 1 229 | 12.29 % | 0.786 Hz | ±0.021 Hz |
| 50 000 | 6 093 | 12.19 % | 0.780 Hz | ±0.009 Hz |

Fórmulas:

```text
σ_p = sqrt( p (1 - p) / N )
σ_R = R_fuente · σ_p
```

El error baja como `1/sqrt(N)`: para reducirlo a la mitad hacen falta cuatro veces más eventos.

Actualmente el programa **no** guarda esas incertidumbres en `summary.json`. Es una mejora pendiente.

---

## 6. Tests

`python -m pytest -q` → **23 passed**.

Incluye el test parametrizado para `n = 1, 3, 5` que agregó el usuario en `tests/test_physics.py`, usando:

```text
E[cosθ] = (n + 1) / (n + 2)
```

No borrar ni revertir ese test sin preguntar.

---

## 7. Tareas y decisiones pendientes

- [x] **Incertidumbres estadísticas**: implementadas `rate_uncertainty_hz`, `overall_efficiency_uncertainty` y `trigger_efficiency_uncertainty` en `summary.json`, salida de consola con `± σ`, y barras de error Poisson en `plot_theta` (`plot_all`).
- [x] **Modelo de pérdida de energía tipo Landau**: implementado en `energy_loss.py` mediante el algoritmo de Chambers-Mallows-Stuck para variables alfa-estables con $\alpha=1, \beta=1$. Configurable vía `energy_loss.model: landau` o `constant`/`gaussian`.
- [x] **Reconstrucción de trazas**: módulo `tracking.py` con ajuste por mínimos cuadrados en planos cruzados $X$–$Y$, cálculo de $\theta_\text{reco}$, $\phi_\text{reco}$ y resolución angular 3D ($\Delta\psi$) guardada en `events.npz` y graficada en `angular_resolution.png`.
- [x] **Barridos automáticos de geometría**: módulo `scan.py` y comando CLI `python -m muontoy scan --param pitch_cm --values ...` con tabla comparativa de eficiencias, tasas y resolución angular, y gráfica `scan_<param>.png`.
- [x] **Timing y coincidencias accidentales**: implementada fórmula analítica combinatoria en `trigger.py` (`accidental_coincidence_rate_hz`) para estimar fondo por ruido térmico de SiPM (DCR) y ventana $\Delta t$.
- [x] **Revisar normalización absoluta**: documentada y verificada la proyección $\cos\theta$ (factor $2\pi/(n+2)$ vs $2\pi/(n+1)$ para superficie horizontal).
- [x] **Script interactivo de análisis**: creado `scripts/analyze_run.py` para inspeccionar percentiles de $dE/dx$, fotones, resoluciones angulares y correlaciones en `events.npz`.

**Decisión pendiente del usuario:** mantener `cos_power: 10.0` para seguir explorando, o volver al caso base `2.0`.

---

## 8. Comandos útiles

```powershell
# Tests
python -m pytest -q

# Simulación base (con la config actual, actualmente n = 10)
python -m muontoy run --config configs/default.yaml --events 5000

# Ejemplos
python -m muontoy run --config configs/beam.yaml
python -m muontoy run --config configs/tiles.yaml

# Sobrescribir número de eventos, semilla o carpeta de salida
python -m muontoy run --config configs/default.yaml --events 20000 --seed 2026 --out results/n10_20k

# Abrir resultados
python -c "import numpy as np; d = np.load('results/cos10/events.npz'); print(d.files)"
```

---

## 9. Historial resumido de la conversación

1. **Diseño y construcción de v0.1**: se decidió un Monte Carlo propio en Python/NumPy (no Geant4), con fuentes cósmica y de haz, geometrías de barras y tiles configuradas por YAML, y cadena completa muón → centellador → fotones → SiPM → trigger → salidas.
2. **Pregunta sobre `n`**: el usuario observó que al aumentar `n` llegaban más muones. Se explicó la competencia entre aceptancia geométrica (sube) y flujo total normalizado (baja); la tasa final queda casi plana.
3. **Pregunta sobre Monte Carlo**: se explicó dónde está el azar, cómo se usa la inversa de la CDF, las distribuciones (Poisson, binomial, multinomial, normal, exponencial), el Monte Carlo con pesos y la ley `1/sqrt(N)`.
4. **Cierre**: el usuario pidió guardar la conversación para continuar después. Se creó esta bitácora.

---

## 10. Notas para la próxima sesión

- Revisar primero `git status` no aplica: el proyecto **no** es un repositorio git.
- No revertir sin preguntar:
  - `configs/default.yaml` con `cos_power: 10.0`.
  - El test parametrizado para `n = 1, 3, 5` en `tests/test_physics.py`.
- `results/default/` es la corrida antigua con `n = 2`; `results/cos10/` es la corrida con la configuración actual.
- Si se agregan incertidumbres, actualizar tests y `README.md`.
- Si se implementa Landau, comparar contra el modelo constante con la misma semilla y geometría.

---

## 11. Evolución a `simple-geometry` y `volcano-ml` (2026-12-28 – 2026-12-29)

El proyecto se dividió en dos ramas independientes en GitHub (`jcarreraheredia/toymc-muon`) para separar el estudio geométrico ligero del simulador volcánico completo con Machine Learning:

- **Rama `simple-geometry` (`99b24bf`):** simulador fiel sin PyTorch para comparar **6 formas de centelladores** (`bars`, `tiles`, `triangular_bars`, `tubes`, `pyramids`, `hexagons`) con intersecciones 3D y volúmenes exactos, tracking por centroide ponderado y corrección del pivote de la placa de plomo (`51 passed`).
- **Rama `volcano-ml` (commits seccionados `a10dd61`, `f9ad204`, `8c3736d`, `d750310`, `7ab96d3`, `674ed5b`, `b1d34f5`):**
  1. **Geometrías y blindaje multi-placa:** integración de las 6 formas, tracking ponderado, `LeadShield` de 1–N placas con dispersión múltiple Highland/Lynch–Dahl, pérdida radiativa y atenuación gamma por cota `z`.
  2. **Flujo continuo y volcán 3D multi-formato:** flujo acoplado $(E, \theta)$ **Guan-2015** rotado al marco inclinado del telescopio (`telescope_frame_basis(tilt_deg)`) manteniendo el vector exacto de línea de visión (`los_dx`, `los_dy`, `los_dz`); modelo `ParametricVolcano3D` (Cotopaxi/Antisana con valores geofísicos de referencia editables: basamento `2.85 g/cm³`, edificio `2.50 g/cm³`, conducto/cámara `1.55–1.75 g/cm³`) y cargador multi-formato (`.asc`, `.csv`, `.xyz`, `.npz`, `.npy`, `.tif/.tiff`, `.obj`, `.stl`).
  3. **Dataset multiclase de 45,000 eventos:** extractor de **16 observables físicos** (`muontoy/features.py`, incluyendo `kink_angle_deg` frontal/trasero, multiplicidad, asimetría y `ToF` con signo) y generador estratificado `70/15/15` con RNG independientes (`muontoy/dataset.py`) sobre 5 poblaciones (`signal_volcano_muon`, `soft_scattered_muon`, `backward_sky_muon`, `gamma_compton_em`, `accidental_sipm_noise`).
  4. **Entrenamiento PyTorch y benchmarks (`6,750` eventos en `test`):**
     - **`PyTorch Residual DNN`:** `ROC-AUC = 0.9660`, `PR-AUC = 0.9582`, `F1 = 0.8784`, `Brier = 0.0737`, `ECE = 0.0064`, rechazo de fondo @95% = **`82.62%`**.
     - **`GBDT (HistGradientBoosting)`:** `ROC-AUC = 0.9654`, `F1 = 0.8768`, rechazo @95% = **`82.06%`**.
     - **`Cortes clásicos`:** `ROC-AUC = 0.7416`, `F1 = 0.5369`, rechazo @95% = **`15.65%`**.
     - Checkpoint guardado en `models/muon_dnn_volcano.pt` y reporte en `models/ml_evaluation_report.json` (código listo para CUDA en GTX 1650).
  5. **App Streamlit y documentación:** vista previa 3D de las 6 formas y placas Pb, controles de posición `(x, y, z)` del detector en modo volcán con re-centrado automático de `zenith` alrededor de `90° − tilt_deg`, pestaña **Mapa 3D / Cargar Modelo**, panel **Evaluación ML (PyTorch)**, **38 referencias verificadas** en `docs/BIBLIOGRAFIA_ES.md` / `docs/referencias.bib` y **`74 passed`** en la suite de pruebas (sin emojis).
  6. **Validación de `cotopaxi_ml_3d` tras rotación de marco (`b1d34f5`, 500 eventos, `seed=42`):** detector en ladera alta (`[-2300, 0, 1050] m`, `tilt_deg = 18°`), `E_min = 4.29 TeV`, `354` absorbidos en roca, `35` cruces completos, `51` triggers, `10` rechazados por ML y resolución angular media de **`2.86°`**.
  7. **CUDA GTX 1650 + entrenamiento unificado 6 geometrías (60,000 eventos) + visualizador animado + CI:**
     - PyTorch actualizado a **`2.14.1+cu126`** (`CUDA_AVAIL: True`, mini-lotes residentes en VRAM, `38.9 MiB` pico, `134.4 s` total para principal + GBDT + CV 3-fold + 6 LOGO).
     - En `9,000` eventos de `test`: **`Residual DNN` `AUC = 0.9495` (`Rech@95% = 78.69%`, mejor forma `triangular_bars`: `0.9676`)**, **`GBDT` `AUC = 0.9543` (`79.94%`)**, **`Cortes clásicos` `AUC = 0.7310` (`15.39%`)**, CV 3-fold `0.9414 ± 0.0015`.
     - Nuevo diagrama HD `docs/arquitectura_ml_muontoy.png`, animación paso a paso en Streamlit, `scripts/reproduce_all.py`, `.github/workflows/ci.yml` y **`77 passed`** en `pytest`.
  8. **Fase 11 — Endurecimiento de ciberseguridad, resultados v2.0 y actualización de `main` (2026-12-29):**
     - **Deserialización segura:** migración en sitio de `models/muon_dnn_volcano.pt` (`scaler_mean`/`scaler_std` como listas nativas, diferencia exacta `0.00e+00`), `torch.load(..., weights_only=True)`, `dtype=str` en datasets `.npz` y `allow_pickle=False` en todos los `np.load`.
     - **Cargadores 3D protegidos (`muontoy/volcano_model.py`):** límite de `15 MB`, topes de celdas DEM (`4M`) y vóxeles (`16.7M`), tope de `50,000` triángulos en `.obj`/`.stl`, validación de índices OBJ, protección contra *decompression bombs* en Pillow e interpolación `cKDTree` en CSV/XYZ disperso.
     - **App web, lanzador y CI:** limpieza garantizada de archivos temporales en subidas, escape HTML en chips y resumen, validación y límite de `15` puntos en barridos, historial acotado a `10` corridas, modo público de solo lectura (`MUONTOY_PUBLIC_MODE=1`), `maxUploadSize = 15`, enlace `127.0.0.1` en `iniciar_app.bat`, cotas superiores en `requirements.txt` y `permissions: contents: read` en `.github/workflows/ci.yml`.
     - **Resultados curados, docs y `main`:** regeneradas 7 corridas de referencia v2.0 (`500` eventos, semilla `12345`) indexadas en `results/README.md`, actualizados `docs/DEPLOY_WINDOWS_ES.md`, `docs/PRESENTACION_ES.md`, `docs/INSTRUCCIONES_UBUNTU_ES.md` y enlaces `/blob/main/` en `docs/BIBLIOGRAFIA_ES.md`, añadidas pruebas en `tests/test_security.py` (**`82 passed`**), y promovida la rama `volcano-ml` a `main` mediante fast-forward merge.
  9. **Bloque 1 (Fase 12) — Física y slider interactivo de altitud (2026-12-29):**
     - Implementados `altitude_overburden_g_cm2`, `altitude_muon_flux_factor` (Hebbeker & Timmermans 2002) y `altitude_em_background_factor` con identidad exacta `1.0` a nivel del mar (`0 m`).
     - Integrado `source.altitude_m` (`0–6000 m`, `4500 m` en Cotopaxi) en `config.py`, `simulate.py`, `background.py`, `volcano.py`, `cli.py` (`--altitude-m`), sidebar y Planificador Volcán de Streamlit (`app.py`, `ui_plots.py`).
     - Añadida referencia `[hebbeker2002]` (**39 referencias**), pruebas en `tests/test_altitude.py` (**`87 passed`**).
  10. **Bloque 2 (Fase 13) — Inversión tomográfica 2D regularizada (2026-12-29):**
      - Creado `muontoy/tomography.py` (`integrated_guan2015_flux_table`, `simulate_muography_campaign`, `invert_density_2d`) con regularización Tikhonov / MAP y acoplamiento opcional de 11 estaciones gravimétricas.
      - Integrada pestaña **"Inversión Tomográfica 2D"** en el Planificador Volcán (`app.py`, `make_tomography_inversion_figure` en `muontoy/ui_plots.py`) con descarga CSV y subcomando CLI `python -m muontoy invert`.
      - Añadida referencia `[tarantola2005]` (**40 referencias**) y pruebas en `tests/test_tomography.py` (**`92 passed`**).
  11. **Bloque 3 (Fase 14) — Robustez en campo (*domain shift*) (2026-12-29):**
      - Creado `muontoy/robustness.py` con 10 escenarios andinos (`-10 °C`, `+15 °C`, `DCR ×3/×5`, `PDE -20%/-35%`, `fumarole_radon`, `ToF 600 ps` y estrés combinado) evaluando `models/muon_dnn_volcano.pt` congelado (`weights_only=True`).
      - Resultados reales (`models/ml_robustness_report.json`, 800 evt × 10 esc.): nominal `AUC = 0.9268`, media en *shift* `0.9203`, `combined_stress = 0.8890` (vs cortes `0.7130`), peor caso `gain_drop_35pct = 0.8751` (`ΔAUC = -0.0517`, diagnóstico `SENSIBLE`).
      - Añadida pestaña **"Robustez en Campo"** con evaluador de estrés personalizado (`app.py`, `make_ml_robustness_figure`), CLI `python -m muontoy robustness` y `tests/test_robustness.py` (**`95 passed`**).
  12. **Bloque 4 (Fase 15) — Review general, bibliografía (44 refs), mejora LOGO, Ensemble y exportación Edge (2026-12-29):**
      - Añadidas 4 referencias verificadas (`[he2016resnet]`, `[guo2017calibration]`, `[sundararajan2017ig]`, `[hendrycks2019robustness]`, **44 referencias** en total).
      - Agregados 4 observables invariantes (`20D`), *domain jitter* en entrenamiento, ensemble `DNN+GBDT` y exportación `torch.export` (`muon_dnn_volcano.pt2`, `175.2 KB`, paridad `0.0`, `1,706 µs/evt` CPU / `191,583 evt/s` lote 1024; migrado desde `torch.jit` para compatibilidad con PyTorch en CI).
      - Re-entrenamiento GTX 1650 CUDA (`60k`): `triangular_bars` LOGO **`0.8313 -> 0.9213`**, ECE **`0.0151 -> 0.0106`**, Ensemble **`0.9545`**, robustez en campo **`SENSIBLE -> ROBUSTO`** (`combined_stress`: `0.8890 -> 0.9376`, caída máx. `-0.0322`).
      - Diagrama `docs/arquitectura_ml_muontoy.png` regenerado, UI actualizada y `tests/test_logo_and_edge.py` (**`98 passed`**).
  13. **Bloque 5 (Fase 16) — Comparador verificable de costo vs. rendimiento y bibliografía (52 refs) (2026-12-29):**
      - Creado `muontoy/economics.py` separando partidas con respaldo de catálogo/literatura (`SiPM MicroFC-60035` `$27.78/u`, centellador extruido `$10/kg` vs colado `$60/kg`, fibra `Kuraray Y-11` `$6/m`, plomo 99.9% `$5.5/kg`) de supuestos editables `RFQ` (`DAQ/AFE`, mecanizado CNC, logística de campo = `$0` en perfil `verifiable_only`).
      - Benchmark estandarizado (`500 evt/geom`, `seed=12345`): `bars` **`$1,136.78`** (res. `7.63°`, AUC `0.9507`, Pareto ML/Angular), `hexagons` `$1,174.46` (AUC `0.9574`, Pareto ML), `tiles` `$1,221.05` (ef. `0.048`, Pareto Eficiencia), `pyramids` `$1,247.56` (AUC `0.9133`), `tubes` `$1,847.24` (res. `10.34°`, AUC `0.9400`), `triangular_bars` `$2,487.85` (88 SiPMs, AUC **`0.9685`**, Pareto ML).
      - Añadidos `make_cost_pareto_figure()` (`muontoy/ui_plots.py`), panel **"Costo vs. Rendimiento"** (`app.py`), subcomando CLI `python -m muontoy cost-compare`, 8 nuevas referencias verificadas (**52 referencias** en total) y `tests/test_economics.py` (**`101 passed`**).
  14. **Bloque 6 (Fase 17) — Preparación para Streamlit Community Cloud (2026-12-29):**
      - Configurado `requirements.txt` con `--extra-index-url https://download.pytorch.org/whl/cpu` en la línea 1 (evita rueda CUDA >2.5 GB / OOM en la nube) y `.streamlit/config.toml` sin puerto fijo y con `enableXsrfProtection = true` (`maxUploadSize = 15`).
      - Añadido caché ligero `@st.cache_data` (`_run_cached_demo`, `_load_json_cached` por `st_mtime_ns`), topes `PUBLIC_MODE` (`3,000` eventos, `600` eventos/geom en costos, `150` eventos en estrés personalizado), etiqueta de bibliografía actualizada a **52 referencias** y aviso de modo nube en `app.py`.
      - Creada la guía `docs/DEPLOY_CLOUD_ES.md`, actualizados `docs/DEPLOY_WINDOWS_ES.md` y `README.md`, y añadidas 4 pruebas en `tests/test_cloud_readiness.py` (**`105 passed`**).
  15. **Bloque 7 (Fase 18) — Regeneración de los 4 PDFs v2.0 y nota CUDA en README (2026-12-29):**
      - Actualizados `generate_documentation_pdfs.py`, `scripts/generate_pdf_proposal.py` y `scripts/generate_executive_report.py` para generar directamente en `docs/` los 4 PDFs con cifras verificadas v2.0 (ML 20D, Ensemble, LOGO, robustez `ROBUSTO`, `.pt2`, inversión 2D, costos verificables, Streamlit Cloud y **52 referencias**).
      - `Guia_Completa_Fisica_Muografia.pdf` incluye el diagrama `docs/arquitectura_ml_muontoy.png`; los 4 PDFs fueron inspeccionados visualmente y ajustados (sin glifos corruptos ni encabezados partidos).
      - Añadida línea opcional de instalación CUDA en el `Quickstart` de `README.md` y creadas 2 pruebas en `tests/test_pdf_docs.py` (**`107 passed`**).
