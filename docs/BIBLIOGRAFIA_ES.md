# Bibliografía del Proyecto `toymc_muon`

**Última actualización:** 2026-12-29
**Archivo BibTeX complementario:** [`referencias.bib`](https://github.com/jcarreraheredia/toymc-muon/blob/main/docs/referencias.bib) (40 referencias listas para LaTeX / Overleaf / Zotero)

Este documento reúne toda la bibliografía técnica, científica y de instrumentación que respalda los modelos físicos, numéricos y experimentales implementados en `toymc_muon`.

- **Referencias ya citadas explícitamente en el repositorio:** datasheets y nota técnica de onsemi (`MicroFC-60035`, `AND9770/D`), `SimSiPM`, Galgóczi et al. (2024), Groom et al. / PDG, Highland, Chambers–Mallows–Stuck y Tanaka et al.
- **Referencias investigadas y verificadas para completar la base teórica:** flujo cósmico, pérdida de energía y Landau, propiedades de centelladores plásticos (EJ-200 / BC-408), estadística de crosstalk en SiPM, muografía volcánica y ToF, blindaje de plomo (MURAVES), inversión conjunta con gravimetría, radioactividad ambiental natural y geología volcánica de Ecuador/región andina.

> **Nota sobre integridad:** Todos los DOIs y URLs incluidos en este catálogo fueron verificados contra sus fuentes editoriales y técnicas oficiales.

---

## Tabla de trazabilidad: código ↔ bibliografía

| Módulo / archivo | Modelo, ecuación o parámetro clave | Citekeys |
|---|---|---|
| [`muontoy/source.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/source.py) | Flujo vertical `70 m⁻² sr⁻¹ s⁻¹`, ley angular $\cos^n\theta$, espectro $E^{-2.7}$, flujo continuo acoplado $(E,\theta)$ con curvatura terrestre (Guan 2015) y escalamiento atmosférico por altitud (`altitude_muon_flux_factor`) | `navas2024pdg`, `gaisser2016`, `guan2015`, `pagano2021ecomug`, `hebbeker2002` |
| [`muontoy/energy_loss.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/energy_loss.py) | Pérdida de energía MIP, distribución de Landau (`MPV = -0.22278298`), muestreo de Chambers–Mallows–Stuck ($\alpha=1,\beta=1$) | `landau1944`, `chambers1976`, `kolbig1984`, `navas2024pdg` |
| [`muontoy/materials.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/materials.py), [`muontoy/light.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/light.py) | Centelladores `EJ200` y `BC408` ($10^4\text{ ph/MeV}$, atenuación, $n = 1.58$, $\tau = 2.1\text{ ns}$), producción Poisson y reparto multinomial | `eljen_ej200`, `luxium_bc408`, `knoll2010` |
| [`muontoy/sipm.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/sipm.py) | onsemi `MicroFC-60035` (`18 980` microceldas, $V_{br} \approx 24.7\text{ V}$, $+21.5\text{ mV/}^\circ\text{C}$, DCR térmico, OCT, AP, saturación) | `onsemi_microc`, `onsemi_and9770`, `proserpio_simsipm`, `vinogradov2012` |
| [`muontoy/trigger.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/trigger.py) | Coincidencia temporal entre capas y tasa analítica de accidentales $M\,\tau^{M-1}\prod R_i$ | `knoll2010` |
| [`muontoy/shield.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/shield.py) | Placa de plomo (`X_0 = 0.56 cm`, `dE/dx = 12.7 MeV/cm`), atenuación gamma y dispersión múltiple de Coulomb (Highland) | `highland1975`, `lynch1991`, `navas2024pdg`, `derrico2022muraves` |
| [`muontoy/background.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/background.py) | Fondo gamma natural ($^{40}\text{K}$, $^{238}\text{U}$, $^{232}\text{Th}$, $^{208}\text{Tl}$ a `2.61 MeV`, $^{222}\text{Rn}$) y rocas de Cotopaxi/Antisana | `iaea2003`, `knoll2010`, `hall2008cotopaxi`, `hall2017antisana`, `bourdon2002antisana`, `nishiyama2014noise` |
| [`muontoy/ml.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/ml.py), [`muontoy/features.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/features.py) | Red neuronal residual PyTorch (16 features, CUDA-ready), benchmarks GBDT/cortes clásicos e interpretabilidad (Integrated Gradients / permutación) | `galgoczi2024mlst`, `galgoczi2024jais`, `lundberg2017shap` |
| [`muontoy/volcano.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/volcano.py), [`muontoy/volcano_model.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/volcano_model.py), [`muontoy/tomography.py`](https://github.com/jcarreraheredia/toymc-muon/blob/main/muontoy/tomography.py) | Opacidad en roca ($-dE/dX = a + bE$), volcán 3D heterogéneo + cargador multi-formato (DEM/voxel/malla), ToF bidireccional, exposición modular, gravimetría conjunta e inversión tomográfica 2D regularizada (Tikhonov/MAP) | `groom2001`, `niess2018pumas`, `lesparre2010`, `marteau2012`, `jourde2013`, `tanaka2009`, `tanaka2014`, `tanaka2023primer`, `bonechi2020`, `nishiyama2014joint`, `blakely1995`, `tarantola2005`, `vesgaramirez2020`, `penarodriguez2022` |

---

## 1. Flujo de muones cósmicos y física de partículas

- **`[navas2024pdg]`** S. Navas et al. (Particle Data Group). *Review of Particle Physics*. **Physical Review D**, 110(3), 030001 (2024). DOI: [10.1103/PhysRevD.110.030001](https://doi.org/10.1103/PhysRevD.110.030001). *(Referencia principal para los capítulos «Cosmic Rays» y «Passage of Particles Through Matter», incluyendo el flujo de muones al nivel del mar, pérdidas de energía, dispersión múltiple y propiedades de materiales).*
- **`[gaisser2016]`** T. K. Gaisser, R. Engel, & E. Resconi. *Cosmic Rays and Particle Physics* (2nd ed.). Cambridge University Press (2016). ISBN: 978-0-521-01646-9. DOI: [10.1017/CBO9781139192194](https://doi.org/10.1017/CBO9781139192194). *(Texto de referencia sobre espectros de rayos cósmicos, distribución angular y energética de muones atmosféricos).*
- **`[hebbeker2002]`** T. Hebbeker & C. Timmermans. *A compilation of high energy atmospheric muon data at sea level*. **Astroparticle Physics**, 18(1), 107–127 (2002). DOI: [10.1016/S0927-6505(01)00180-3](https://doi.org/10.1016/S0927-6505(01)00180-3). *(Respalda la longitud de atenuación atmosférica dependiente de la energía $L_\mu(E) = 4900 + 750E\text{ m}$ para escalar el flujo de muones con la altitud en `muontoy/source.py`).*

---

## 2. Pérdida de energía, Landau, opacidad en roca y dispersión múltiple

- **`[landau1944]`** L. Landau. *On the energy loss of fast particles by ionization*. **Journal of Physics (USSR)**, 8, 201–205 (1944). *(Derivación original de las fluctuaciones asimétricas de energía depositada en absorbedores delgados).*
- **`[chambers1976]`** J. M. Chambers, C. L. Mallows, & B. W. Stuck. *A Method for Simulating Stable Random Variables*. **Journal of the American Statistical Association**, 71(354), 340–344 (1976). DOI: [10.1080/01621459.1976.10480344](https://doi.org/10.1080/01621459.1976.10480344). *(Algoritmo implementado en `muontoy/energy_loss.py` para muestrear la distribución estándar de Landau como variable alfa-estable $\alpha = 1, \beta = 1$).*
- **`[kolbig1984]`** K. S. Kölbig & B. Schorr. *A program package for the Landau distribution*. **Computer Physics Communications**, 31(1), 97–111 (1984). DOI: [10.1016/0010-4655(84)90085-7](https://doi.org/10.1016/0010-4655(84)90085-7) *(Erratum: [10.1016/j.cpc.2008.03.002](https://doi.org/10.1016/j.cpc.2008.03.002))*. *(Referencia estándar para propiedades numéricas y valor más probable `MPV = -0.22278298` de la distribución estándar de Landau).*
- **`[groom2001]`** D. E. Groom, N. V. Mokhov, & S. I. Striganov. *Muon Stopping Power and Range Tables: 10 MeV–100 TeV*. **Atomic Data and Nuclear Data Tables**, 78(2), 183–356 (2001). DOI: [10.1006/adnd.2001.0861](https://doi.org/10.1006/adnd.2001.0861). *(Respalda la parametrización $-dE/dX = a + bE$ y los rangos de muones de alta energía en roca estándar usados en `muontoy/volcano.py`).*
- **`[highland1975]`** V. L. Highland. *Some practical remarks on multiple scattering*. **Nuclear Instruments and Methods**, 129(2), 497–499 (1975). DOI: [10.1016/0029-554X(75)90743-0](https://doi.org/10.1016/0029-554X(75)90743-0) *(Erratum: Nuclear Instruments and Methods, 161, 171, 1979)*. *(Fórmula de dispersión múltiple de Coulomb aplicada en `muontoy/shield.py`).*
- **`[lynch1991]`** G. R. Lynch & O. I. Dahl. *Approximations to multiple Coulomb scattering*. **Nuclear Instruments and Methods in Physics Research Section B**, 58(1), 6–10 (1991). DOI: [10.1016/0168-583X(91)95671-Y](https://doi.org/10.1016/0168-583X(91)95671-Y). *(Refinamiento adoptado por el PDG para la parametrización logarítmica de la fórmula de Highland).*

---

## 3. Centelladores plásticos y detección de radiación

- **`[eljen_ej200]`** Eljen Technology. *General Purpose Plastic Scintillator: EJ-200, EJ-204, EJ-208, EJ-212 — Technical Data Sheet*. Portal oficial: [https://eljentechnology.com/products/plastic-scintillators/ej-200-ej-204-ej-208-ej-212](https://eljentechnology.com/products/plastic-scintillators/ej-200-ej-204-ej-208-ej-212). *(Especificaciones de densidad, rendimiento de luz, longitud de atenuación, índice de refracción y tiempo de decaimiento de `EJ200`).*
- **`[luxium_bc408]`** Luxium Solutions (anteriormente Saint-Gobain Crystals). *BC-400, BC-404, BC-408, BC-412, BC-416 Premium Plastic Scintillators — Data Sheet*. *(Especificaciones del centellador alternativo `BC408` incluido en `muontoy/materials.py`).*
- **`[knoll2010]`** G. F. Knoll. *Radiation Detection and Measurement* (4th ed.). John Wiley & Sons (2010). ISBN: 978-0-470-13148-0. *(Referencia general de centelleo plástico, estadística de conteo, interacciones gamma/Compton y cálculo de coincidencias accidentales).*

---

## 4. Fotomultiplicadores de silicio (SiPM) y ruido estocástico

- **`[onsemi_microc]`** onsemi (anteriormente SensL). *Silicon Photomultipliers (SiPM), Low-Noise, Blue-Sensitive — C-Series Sensors (MicroFC-60035-SMT-TA), Datasheet MICROC-SERIES/D*. PDF: [https://www.onsemi.com/pub/Collateral/MICROC-SERIES-D.PDF](https://www.onsemi.com/pub/Collateral/MICROC-SERIES-D.PDF). *(Ficha técnica oficial del sensor del laboratorio: 6×6 mm², 18 980 microceldas de 35 µm, $V_{br} \approx 24.7\text{ V}$, sensibilidad pico a 420 nm y salida rápida Fast Output).*
- **`[onsemi_and9770]`** onsemi (anteriormente SensL). *Introduction to the Silicon Photomultiplier (SiPM), Application Note AND9770/D*. PDF: [https://www.onsemi.com/pub/Collateral/AND9770-D.PDF](https://www.onsemi.com/pub/Collateral/AND9770-D.PDF). *(Guía técnica de polarización, PDE, DCR, crosstalk óptico, afterpulsing, tiempo de recuperación y compensación térmica de $V_{br}$).*
- **`[proserpio_simsipm]`** E. Proserpio & R. Santoro (University of Insubria, Como, Italy). *SimSiPM: A fast, dependency-free C++ library (with Python bindings) to simulate Silicon Photomultipliers*. GitHub: [https://github.com/EdoPro98/SimSiPM](https://github.com/EdoPro98/SimSiPM) | PyPI: [https://pypi.org/project/SiPM/](https://pypi.org/project/SiPM/). *(Inspiración conceptual para el modelo estocástico de ruido de SiPM en `muontoy/sipm.py`).*
- **`[vinogradov2012]`** S. Vinogradov. *Analytical models of probability distribution and excess noise factor of Solid State Photomultiplier signals with crosstalk*. **Nuclear Instruments and Methods in Physics Research Section A**, 695, 247–251 (2012). DOI: [10.1016/j.nima.2011.11.086](https://doi.org/10.1016/j.nima.2011.11.086) *(arXiv:1109.2014)*. *(Modelo estadístico del crosstalk óptico y exceso de ruido en SiPM).*

---

## 5. Muografía volcánica, supresión de fondo (plomo, ToF) y Machine Learning

- **`[bonechi2020]`** L. Bonechi, R. D'Alessandro, & A. Giammanco. *Atmospheric muons as an imaging tool*. **Reviews in Physics**, 5, 100038 (2020). DOI: [10.1016/j.revip.2020.100038](https://doi.org/10.1016/j.revip.2020.100038). *(Revisión integral de muografía, física de fondo y diseños de telescopios).*
- **`[tanaka2023primer]`** H. K. M. Tanaka et al. *Muography*. **Nature Reviews Methods Primers**, 3, 88 (2023). DOI: [10.1038/s43586-023-00270-7](https://doi.org/10.1038/s43586-023-00270-7). *(Primer metodológico de referencia para aplicaciones geológicas y volcánicas).*
- **`[tanaka2014]`** H. K. M. Tanaka, T. Kusagaya, & H. Shinohara. *Radiographic visualization of magma dynamics in an erupting volcano*. **Nature Communications**, 5, 3381 (2014). DOI: [10.1038/ncomms4381](https://doi.org/10.1038/ncomms4381). *(Aplicación de radiografía muónica a la dinámica magmática en volcanes activos).*
- **`[tanaka2009]`** H. K. M. Tanaka, T. Uchida, M. Tanaka, H. Shinohara, & H. Taira. *Cosmic-ray muon imaging of magma in a conduit: Degassing process of Satsuma-Iwojima Volcano, Japan*. **Geophysical Research Letters**, 36(1), L01304 (2009). DOI: [10.1029/2008GL036451](https://doi.org/10.1029/2008GL036451). *(Imágenes de conductos volcánicos y desgasificación mediante muones cósmicos).*
- **`[lesparre2010]`** N. Lesparre, D. Gibert, J. Marteau, Y. Déclais, D. Carbone, & E. Galichet. *Geophysical muon imaging: feasibility and limits*. **Geophysical Journal International**, 183(3), 1348–1361 (2010). DOI: [10.1111/j.1365-246X.2010.04790.x](https://doi.org/10.1111/j.1365-246X.2010.04790.x). *(Análisis cuantitativo de aceptancia, tiempos de exposición y precisión estadística en densidad).*
- **`[marteau2012]`** J. Marteau, D. Gibert, N. Lesparre, F. Nicollin, P. Noli, & F. Giacoppo. *Muons tomography applied to geosciences and volcanology*. **Nuclear Instruments and Methods in Physics Research Section A**, 695, 23–28 (2012). DOI: [10.1016/j.nima.2011.11.061](https://doi.org/10.1016/j.nima.2011.11.061). *(Diseño instrumental de telescopios centelladores para tomografía muónica volcánica).*
- **`[jourde2013]`** K. Jourde, D. Gibert, J. Marteau, J. de Bremond d'Ars, S. Gardien, C. Girerd, J.-C. Ianigro, & D. Carbone. *Experimental detection of upward going cosmic particles and consequences for correction of density radiography of volcanoes*. **Geophysical Research Letters**, 40(24), 6334–6339 (2013). DOI: [10.1002/2013GL058357](https://doi.org/10.1002/2013GL058357). *(Fundamenta la discriminación bidireccional por Tiempo de Vuelo ToF implementada en `muontoy/volcano.py`).*
- **`[nishiyama2014noise]`** R. Nishiyama, S. Miyamoto, & N. Naganawa. *Experimental study of source of background noise in muon radiography using emulsion film detectors*. **Geoscientific Instrumentation, Methods and Data Systems**, 3, 29–39 (2014). DOI: [10.5194/gi-3-29-2014](https://doi.org/10.5194/gi-3-29-2014). *(Caracterización experimental de fuentes de ruido de fondo en radiografía muónica).*
- **`[derrico2022muraves]`** M. D'Errico et al. (MURAVES Collaboration). *The MURAVES Experiment: A Study of the Vesuvius Great Cone with Muon Radiography*. **Journal of Advanced Instrumentation in Science (JAIS)**, 2022, 273 (2022). DOI: [10.31526/JAIS.2022.273](https://doi.org/10.31526/JAIS.2022.273). *(Ver también descripción instrumental en JINST 15, C03014, DOI: [10.1088/1748-0221/15/03/C03014](https://doi.org/10.1088/1748-0221/15/03/C03014); referencia clave para el uso de absorbedores de plomo entre planos de seguimiento).*
- **`[galgoczi2024mlst]`** G. Galgóczi, G. Albrecht, G. Hamar, & D. Varga. *Background suppression for volcano muography with machine learning*. **Machine Learning: Science and Technology**, 5(3), 035032 (2024). DOI: [10.1088/2632-2153/ad64a7](https://doi.org/10.1088/2632-2153/ad64a7). *(Artículo base que inspira el clasificador neuronal en `muontoy/ml.py`).*
- **`[galgoczi2024jais]`** G. Galgóczi, G. Albrecht, G. Hamar, & D. Varga. *Background suppression for volcano muography with machine learning* (conference version). **Journal of Advanced Instrumentation in Science (JAIS)**, 2024, 495 (2024). DOI: [10.31526/JAIS.2024.495](https://doi.org/10.31526/JAIS.2024.495). *(Versión extendida de actas de conferencia del mismo estudio).*

---

## 6. Acoplamiento gravimétrico e inversión conjunta

- **`[nishiyama2014joint]`** R. Nishiyama, H. Y. Tanaka, S. Okubo, H. Oshima, H. K. M. Tanaka, & T. Maekawa. *Integrated processing of muon radiography and gravity anomaly data toward the realization of high-resolution 3-D density structural analysis of volcanoes: Case study of Showa-Shinzan lava dome, Usu, Japan*. **Journal of Geophysical Research: Solid Earth**, 119(1), 699–710 (2014). DOI: [10.1002/2013JB010234](https://doi.org/10.1002/2013JB010234). *(Metodología de inversión conjunta de muografía y anomalías gravimétricas).*
- **`[blakely1995]`** R. J. Blakely. *Potential Theory in Gravity and Magnetic Applications*. Cambridge University Press (1995). ISBN: 978-0-521-57547-8. DOI: [10.1017/CBO9780511549816](https://doi.org/10.1017/CBO9780511549816). *(Expresiones analíticas de anomalía de placa de Bouguer y esfera enterrada usadas en `GravimetryCoupling`).*
- **`[tarantola2005]`** A. Tarantola. *Inverse Problem Theory and Methods for Model Parameter Estimation*. Society for Industrial and Applied Mathematics (SIAM) (2005). ISBN: 978-0-89871-572-9. DOI: [10.1137/1.9780898717921](https://doi.org/10.1137/1.9780898717921). *(Marco bayesiano / MAP con regularización Tikhonov aplicado a la inversión tomográfica 2D de densidad en `muontoy/tomography.py`).*

---

## 7. Radioactividad ambiental natural y contexto volcánico andino (Ecuador y región)

- **`[iaea2003]`** International Atomic Energy Agency (IAEA). *Guidelines for Radioelement Mapping Using Gamma Ray Spectrometry Data*. **IAEA-TECDOC-1363**, Viena (2003). *(Guía de referencia sobre radionúclidos naturales $^{40}\text{K}$, $^{238}\text{U}$, $^{232}\text{Th}$ y líneas gamma típicas usadas para parametrizar el fondo en `muontoy/background.py`).*
- **`[hall2008cotopaxi]`** M. L. Hall & P. A. Mothes. *The rhyolitic–andesitic eruptive history of Cotopaxi volcano, Ecuador*. **Bulletin of Volcanology**, 70(6), 675–702 (2008). DOI: [10.1007/s00445-007-0161-2](https://doi.org/10.1007/s00445-007-0161-2). *(Geología, litología andesítica/riolitica e historia eruptiva del volcán Cotopaxi).*
- **`[hall2017antisana]`** M. L. Hall, P. A. Mothes, P. Samaniego, A. Militzer, B. Beate, P. Ramón, & C. Robin. *Antisana volcano: A representative andesitic volcano of the eastern cordillera of Ecuador: Petrography, chemistry, tephra and glacial stratigraphy*. **Journal of South American Earth Sciences**, 73, 50–64 (2017). DOI: [10.1016/j.jsames.2016.11.005](https://doi.org/10.1016/j.jsames.2016.11.005). *(Petrografía, geoquímica y estratigrafía del volcán Antisana).*
- **`[bourdon2002antisana]`** E. Bourdon, J.-P. Eissen, M. Monzier, C. Robin, H. Martin, J. Cotten, & M. L. Hall. *Adakite-like Lavas from Antisana Volcano (Ecuador): Evidence for Slab Melt Metasomatism Beneath the Andean Northern Volcanic Zone*. **Journal of Petrology**, 43(2), 199–217 (2002). DOI: [10.1093/petrology/43.2.199](https://doi.org/10.1093/petrology/43.2.199). *(Geoquímica de lavas dacíticas/andesíticas del Antisana).*
- **`[vesgaramirez2020]`** A. Vesga-Ramírez, D. Sierra-Porta, J. Peña-Rodríguez, J. D. Sanabria-Gómez, M. Valencia-Otero, C. Sarmiento-Cano, M. Suárez-Durán, H. Asorey, & L. A. Núñez. *Muon Tomography sites for Colombian volcanoes*. **Annals of Geophysics**, 63(6), VO661 (2020). DOI: [10.4401/ag-8353](https://doi.org/10.4401/ag-8353). *(Evaluación regional de viabilidad de muografía en volcanes andinos del norte).*
- **`[penarodriguez2022]`** J. Peña-Rodríguez, A. Vesga-Ramírez, H. Asorey, L. A. Núñez, et al. *Muography in Colombia: simulation framework, instrumentation and data analysis*. **Journal of Advanced Instrumentation in Science (JAIS)**, 2022, 271 (2022). DOI: [10.31526/JAIS.2022.271](https://doi.org/10.31526/JAIS.2022.271) *(arXiv:2201.11160)*. *(Marco regional de simulación, instrumentación y análisis de datos para muografía volcánica en los Andes).*

---

## 8. Flujo continuo acoplado, transporte en roca 3D e interpretabilidad ML

- **`[guan2015]`** M. Guan, M.-C. Chu, J. Cao, K.-B. Luk, & C. Yang. *A parametrization of the cosmic-ray muon flux at sea-level*. **arXiv:1509.06176** (2015). URL: [https://arxiv.org/abs/1509.06176](https://arxiv.org/abs/1509.06176). *(Parametrización de Gaisser modificada con curvatura terrestre $\cos\theta^*$ y decaimiento de muones a baja energía, implementada en `muontoy/source.py`).*
- **`[pagano2021ecomug]`** D. Pagano, G. Bonomi, A. Donzella, A. Zenoni, G. Zumerle, & N. Zurlo. *EcoMug: An Efficient COsmic MUon Generator for cosmic-ray muon applications*. **Nuclear Instruments and Methods in Physics Research Section A**, 1014, 165732 (2021). DOI: [10.1016/j.nima.2021.165732](https://doi.org/10.1016/j.nima.2021.165732). *(Referencia metodológica para generación eficiente de muones casi horizontales en muografía).*
- **`[niess2018pumas]`** V. Niess, A. Barnoud, C. Cârloganu, & E. Le Menedeu. *Backward Monte-Carlo applied to muon transport* (PUMAS). **Computer Physics Communications**, 229, 54–65 (2018). DOI: [10.1016/j.cpc.2018.04.001](https://doi.org/10.1016/j.cpc.2018.04.001). *(Referencia de transporte estocástico de muones en roca heterogénea y topografía DEM).*
- **`[lundberg2017shap]`** S. M. Lundberg & S.-I. Lee. *A Unified Approach to Interpreting Model Predictions* (SHAP). **Advances in Neural Information Processing Systems (NeurIPS)**, 30, 4765–4774 (2017). URL: [https://arxiv.org/abs/1705.07874](https://arxiv.org/abs/1705.07874). *(Marco teórico de atribución aditiva de variables que respalda la interpretabilidad del clasificador en `muontoy/ml.py`).*
