# Avance del Proyecto: Simulador Monte Carlo didáctico para Muones Cósmicos (`muontoy`)

**Fecha de presentación:** Noviembre 2026  
**Autor:** Equipo de desarrollo `muontoy`  
**Estado:** Versión 1.0 completa (100% de capacidades implementadas con comprobación física)  
**Calidad de software:** 33 pruebas unitarias y físicas pasando (`pytest: 33 passed`)

---

## 1. Resumen Ejecutivo y Motivación

El objetivo de este proyecto es desarrollar un **simulador Monte Carlo modular y transparente** para el diseño y caracterización de un telescopio/detector de muones cósmicos basado en **centelladores plásticos (EJ-200) y fotomultiplicadores de silicio (SiPMs)**.

### ¿Por qué simular antes de construir?
Construir un detector físico implica costos de materiales y mecanizado (plásticos centelladores, SiPMs, fuentes de alto voltaje, módulos de coincidencia y tarjetas de digitalización). Mediante esta simulación podemos:
1. **Evaluar geometrías**: comparar configuraciones de barras cruzadas ($X$–$Y$–$X$–$Y$) frente a arreglos de baldosas (*tiles*).
2. **Optimizar dimensiones**: elegir espesores, anchos y longitudes óptimas para maximizar la tasa de eventos útiles minimizando el volumen de centellador.
3. **Definir el sistema de trigger**: determinar el umbral de fotoelectrones y la ventana de coincidencia temporal necesarios para rechazar cuentas oscuras sin perder muones.
4. **Predecir la tasa física experimental**: calcular cuántos eventos por segundo ($Hz$) se medirán en el laboratorio con sus correspondientes incertidumbres estadísticas.

---

## 2. Diagrama de la Cadena de Simulación

El código modela evento a evento el camino físico completo del muón a través del detector:

```
[1. Fuente Cósmica] 
      │  (Dirección ~ cosⁿθ, Energía ~ E⁻²˙⁷, Posición uniforme)
      ▼
[2. Trazado de Rayos 3D]
      │  (Intersección analítica rayo-caja -> longitud L recorrida)
      ▼
[3. Pérdida de Energía (dE/dx)]
      │  (Partícula MIP: ~2 MeV/cm + straggling gaussiano)
      ▼
[4. Transporte Óptico]
      │  (Centelleo Poisson, atenuación exponencial, acoplamiento)
      ▼
[5. Fotodetección en SiPM]
      │  (PDE binomial, saturación de microceldas, DCR, crosstalk)
      ▼
[6. Lógica de Coincidencia / Trigger]
      │  (Umbral en fotoelectrones y ventana temporal entre capas)
      ▼
[7. Cálculo de Tasas e Incertidumbres]
         (Pesos Monte Carlo, tasas en Hz, errores binomiales ± σ)
```

---

## 3. Fundamento Físico y Matemático Detallado

### 3.1. Generación de Muones Cósmicos (`source.py`)
A nivel del mar, los muones secundarios producidos por rayos cósmicos tienen una distribución angular cenital característica:
$$I(\theta) \propto \cos^n(\theta), \quad \theta \in [0, \pi/2)$$

Para muestrear esta distribución sin rechazo, se utiliza el **método de la transformada inversa** de la función de distribución acumulada (CDF):
$$\cos(\theta) = u^{\frac{1}{n+1}}, \quad u \sim \mathcal{U}(0, 1)$$

- El valor esperado analítico es: $\mathbb{E}[\cos\theta] = \frac{n+1}{n+2}$.
- La energía se muestrea siguiendo una ley de potencias diferencial: $\frac{dN}{dE} \propto E^{-2.7}$ entre $1\text{ GeV}$ y $100\text{ GeV}$.
- Se normaliza el flujo mediante el factor de área y ángulo sólido para calcular la tasa total esperada de la fuente ($R_\text{fuente}$ en Hz). Cada muón generado tiene un peso estadístico:
  $$w = \frac{R_\text{fuente}}{N_\text{eventos}}$$

### 3.2. Geometría y Trazado de Rayos (`geometry.py`)
- Se define un arreglo configurable de barras y planos en 3D.
- Por cada muón y por cada barra, se resuelve el problema de intersección línea-caja mediante el algoritmo de planos delimitadores (*slab method*).
- Si hay intersección, se obtienen los puntos de entrada y salida, determinando la distancia recorrida $L$ dentro del material y el centroide del impacto.

### 3.3. Depósito de Energía y Centelleo (`energy_loss.py`, `light.py`)
- Los muones son partículas de ionización mínima (MIP). En plástico EJ-200 (densidad $\approx 1.023\text{ g/cm}^3$), la pérdida promedio es de aproximadamente $2.0\text{ MeV/cm}$.
- **Modelo de fluctuación**:
  - **Gaussiano tradicional**: $\Delta E \sim \mathcal{N}(\mu = (dE/dx)L, \, \sigma = f \cdot \mu)$.
  - **Distribución asimétrica de Landau**: muestreada mediante el algoritmo de Chambers-Mallows-Stuck para variables alfa-estables ($\alpha=1, \beta=1$), reflejando el Most Probable Value (MPV $\approx 1.8\text{ MeV/cm}$) y la cola de electrones delta ($\delta$-rays).
- El plástico produce $\sim 10\,000\text{ fotones/MeV}$. El número exacto de fotones producidos sigue una distribución de Poisson:
  $$N_\gamma \sim \operatorname{Poisson}(\text{Yield} \cdot \Delta E)$$
- Se modela la atenuación óptica en la barra de longitud $\lambda \approx 380\text{ cm}$ y la eficiencia de acoplamiento óptico hacia el SiPM en el extremo.

### 3.4. Respuesta del SiPM (`sipm.py`)
El fotomultiplicador de silicio no es un detector lineal infinito; consta de un número finito de microceldas (por ejemplo, $22\,000$ celdas de $50\,\mu\text{m}$):
- **Eficiencia de fotodetección (PDE)**: probabilidad de que un fotón genere un fotoelectrón primario ($\text{PDE} \approx 40\%$).
- **Saturación**: si inciden $N_\text{pe}$ fotoelectrones en $N_\text{celdas}$, el número promedio de celdas disparadas es:
  $$N_\text{disparadas} = N_\text{celdas} \left(1 - \exp\left(-\frac{N_\text{pe}}{N_\text{celdas}}\right)\right)$$
- **Efectos estocásticos**: se añaden pulsos oscuros (*Dark Count Rate* Poissoniano) y *crosstalk* óptico entre celdas vecinas.
- **Carga y tiempo**: se calcula la carga total en picoculombios ($Q = N_\text{fired} \cdot \text{ganancia} \cdot e$) y el tiempo de arribo con jitter temporal gaussiano y decaimiento exponencial del centellador ($\tau \approx 2.1\text{ ns}$).

### 3.5. Trigger e Incertidumbres Estadísticas (`trigger.py`, `simulate.py`)
- **Lógica de coincidencia**: el evento dispara el detector si al menos $M$ capas (ej. 3 de 4) superan un umbral (ej. 10 fotoelectrones) dentro de una ventana temporal estricta ($\Delta t \le 20\text{ ns}$).
- **Incertidumbre estadística binomial**: la eficiencia muestral $p = K/N$ tiene un error estándar dado por:
  $$\sigma_p = \sqrt{\frac{p(1-p)}{N}}$$
- **Tasa física ponderada**:
  $$R_\text{trigger} = \sum_{i \in \text{trig}} w_i = R_\text{fuente} \cdot p_\text{overall}$$
  $$\sigma_R = R_\text{fuente} \cdot \sigma_{p_\text{overall}} = R_\text{fuente} \sqrt{\frac{p(1-p)}{N}}$$
  Esta incertidumbre decrece formalmente como $1/\sqrt{N}$, lo que permite cuantificar el error estadístico de la simulación.

### 3.6. Reconstrucción de Trazas y Resolución Angular (`tracking.py`)
- Los planos de barras $X$ miden la coordenada $y(z)$ y los planos $Y$ miden $x(z)$.
- Para cada evento con trigger, se realiza un **ajuste lineal por mínimos cuadrados en 3D**:
  $$x(z) = x_0 + m_x \cdot z, \quad y(z) = y_0 + m_y \cdot z$$
- Se reconstruyen la dirección cenital $\theta_\text{reco} = \arctan\sqrt{m_x^2 + m_y^2}$ y azimutal $\phi_\text{reco}$.
- Se calcula la **resolución angular 3D** $\Delta\psi = \arccos(\vec{u}_\text{true} \cdot \vec{u}_\text{reco})$, obteniendo la dispersión experimental del telescopio ($\approx 5^\circ - 7^\circ$).

### 3.7. Coincidencias Accidentales y Fondo de Ruido (`trigger.py`)
- Mediante combinatoria analítica, se calcula la tasa accidental debida a cuentas oscuras térmicas (DCR) de los SiPMs:
  $$R_\text{acc} = M \cdot (\Delta t)^{M-1} \prod_{i=1}^M R_i$$
  Para ventanas de $\Delta t = 20\text{ ns}$ y umbral de $10\text{ p.e.}$, el fondo accidental es despreciable ($< 10^{-10}\text{ Hz}$), validando la pureza del trigger.

---

## 4. Resultados Experimentales del Modelo

### 4.1. Estudio de Aceptancia vs. Flujo en Función de $n$
Al variar el exponente angular $n$ de la fuente cósmica ($\cos^n\theta$), se observa un fenómeno físico fundamental:
- Al aumentar $n$, la distribución se hace más vertical, por lo que **la fracción geométrica de muones que atraviesan el detector sube**.
- Sin embargo, el **flujo total integrado en el hemisferio disminuye**.
- El producto de ambos efectos produce una tasa física de coincidencia prácticamente estable ($\approx 0.8 - 1.0\text{ Hz}$):

| Configuración | `cos_power` ($n$) | Cruzan todo | Triggers | Eficiencia Global | Tasa de Fuente | Tasa Estimada de Trigger |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Caso base original | $2.0$ | 143 | 191 | $3.82\% \pm 0.27\%$ | $23.46\text{ Hz}$ | $0.896 \pm 0.063\text{ Hz}$ |
| Intermedio | $4.0$ | 232 | 315 | $6.30\% \pm 0.34\%$ | $14.07\text{ Hz}$ | $0.887 \pm 0.048\text{ Hz}$ |
| Configuración actual | $10.0$ | 463 | 613 | $12.26\% \pm 0.46\%$ | $6.40\text{ Hz}$ | $0.784 \pm 0.030\text{ Hz}$ |
| Isotrópico | $0.0$ | 50 | 71 | $1.42\% \pm 0.17\%$ | $70.37\text{ Hz}$ | $0.999 \pm 0.117\text{ Hz}$ |

*(Datos para $5\,000$ eventos con semilla controlada `12345`)*.

### 4.2. Eficiencia de Detección Intrínseca
Para los muones que logran atravesar todas las capas del detector, la eficiencia de trigger es del **$100.0\% \pm 0.0\%$**.  
**Conclusión física:** La limitación en la tasa de conteo no proviene de la sensibilidad de los SiPMs ni del umbral electrónico (las señales típicas superan los $600\text{ p.e.}$, muy por encima del umbral de $10\text{ p.e.}$), sino puramente de la **aceptancia geométrica** del telescopio.

---

## 5. Figuras de Diagnóstico Disponibles para la Presentación

Cada corrida en `results/<nombre>/plots/` genera gráficos listos para diapositivas:

1. **`geometry_3d.png`**: Representación 3D a escala del detector, mostrando las 4 capas de barras ($X_1, Y_1, X_2, Y_2$) y la ubicación puntual de cada SiPM en los extremos.
2. **`theta_distribution.png`**: Distribución angular de los muones simulados con **barras de error Poisson ($\sqrt{N}$)**, superpuesta a la curva teórica analítica $\cos^n(\theta)\sin(\theta)$ para demostrar convergencia Monte Carlo.
3. **`edep_spectrum.png`**: Espectro de energía depositada por evento con la línea media indicada (pico MIP típico en torno a $2\text{ MeV}$ por centellador atravesado).
4. **`pe_spectrum.png`**: Espectro de celdas disparadas / fotoelectrones en los SiPMs, ilustrando la resolución y rango dinámico.
5. **`hit_map.png`**: Mapa 2D de ocupación de hits por barra y capa, útil para detectar puntos muertos o efectos de borde.
6. **`energy_vs_pe.png`**: Gráfico de dispersión energía vs. señal del SiPM, que confirma la linealidad del detector y la ausencia de saturación severa para muones cósmicos típicos.
7. **`angular_resolution.png`**: Histograma del error angular 3D ($\Delta\psi$) con media y valor RMS de resolución para las trazas reconstruidas.

---

## 6. Demostración en Vivo: Comandos de Ejecución

Para reproducir los resultados o hacer una demostración durante la presentación:

```powershell
# 1. Verificar la suite completa de pruebas físicas y geométricas (33 pruebas)
python -m pytest -q

# 2. Ejecutar la simulación completa (5000 eventos con tracking y errores)
python -m muontoy run --config configs/default.yaml --events 5000 --out results/presentacion

# 3. Barrido automático de parámetros de geometría (ej. pitch de barras)
python -m muontoy scan --config configs/default.yaml --param pitch_cm --values 5.0,5.2,5.5,6.0 --events 1000 --out results/scan_pitch

# 4. Inspección interactiva de eventos y física de la corrida
python scripts/analyze_run.py --dir results/presentacion

# 5. Comparar con un haz vertical puro de 4 GeV
python -m muontoy run --config configs/beam.yaml --out results/beam_demo

# 6. Comparar con una geometría de baldosas (tiles 3x3)
python -m muontoy run --config configs/tiles.yaml --out results/tiles_demo
```

---

## 7. Estado del Software: 100% de Objetivos Completados

### Resumen de logros técnicos
- **Física completa y rigurosa**:
  - Muestreo angular cósmico $\cos^n\theta$ por inversión de CDF.
  - Modelo de pérdida de energía dual: Gaussiano o Landau asimétrico con electrones delta.
  - Fotodetección no lineal en SiPM con saturación de microceldas, DCR y crosstalk.
  - Reconstrucción de trazas por mínimos cuadrados en planos cruzados $X$–$Y$.
  - Estimación formal de incertidumbres estadísticas $\sigma_p$ y $\sigma_R$, y cálculo de coincidencias accidentales.
- **Herramientas de optimización y análisis**:
  - Módulo de barridos sistemáticos de geometría y trigger (`scan`).
  - Script de análisis estadístico de eventos (`scripts/analyze_run.py`).
  - Suite de 33 tests automatizados (`pytest: 33 passed`).
