# muontoy (`toymc-muon`)

A modular, pure-Python Monte Carlo simulator for designing and characterizing **cosmic-ray muon telescopes** based on **plastic scintillators (EJ-200 / BC-408)** and **silicon photomultipliers (SiPMs)**, with specialized physics modules for **volcanic muography** (Cotopaxi & Antisana, Ecuador).

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/pytest-107%20passed-brightgreen)
[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B)](https://toymc-muon.streamlit.app/)
![Branch](https://img.shields.io/badge/branch-main%20%3D%20volcano--ml-informational)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

**Live Demo:** [https://toymc-muon.streamlit.app/](https://toymc-muon.streamlit.app/) *(no local install required — read-only Cloud mode)*

---

## Repository Branches

| Branch | Purpose | Dependencies |
| --- | --- | --- |
| **`main` / `volcano-ml`** *(synchronized, v2.0)* | Full volcanic muography & ML simulator: 6 scintillator shapes, multi-plate Pb shield, continuous Guan-2015 flux, 3D heterogeneous volcano with hardened multi-format loader, 60k multi-geometry dataset pipeline, CUDA-trained PyTorch Residual DNN benchmarked vs. GBDT and classical cuts, curated v2.0 `results/`, and security hardening. | Adds PyTorch, scikit-learn, Pillow, ReportLab |
| **`simple-geometry`** | Lightweight, faithful zero-PyTorch simulator focused purely on comparing 6 scintillator geometries. | NumPy, SciPy, Matplotlib, Plotly, Streamlit |

---

## Overview

Building a physical muon telescope requires committing to scintillator bar geometries, photosensor models, shielding, and trigger electronics. **muontoy** simulates the full detection chain event by event in NumPy/SciPy (with an optional PyTorch DNN background filter) so designs can be benchmarked, scanned, and verified before hardware procurement.

## Full Simulation Chain (`volcano-ml`)

1. **Source Generation (`muontoy/source.py`)** — Classic $\cos^n(\theta)$ cosmic rays, vertical test beam, or **continuous coupled $(E,\theta)$ Guan et al. (2015) flux** accounting for Earth curvature ($\cos\theta^*$) and low-energy muon decay near the horizon, plus **energy-dependent altitude scaling (`altitude_m`, 0–6,000 m a.s.l.)** based on Hebbeker & Timmermans (2002) and soft atmospheric EM background scaling (`muontoy/background.py`).
2. **6 Interchangeable Scintillator Geometries (`muontoy/geometry.py`)** — Rectangular bars, square tiles, interlocking triangular bars (`triangular_bars`, MURAVES/MINOS style), solid/hollow cylinders (`tubes`), square pyramids/frustums (`pyramids`), and honeycomb hexagons (`hexagons`) with exact 3D ray-solid intersections and volumes.
3. **Energy Loss (`muontoy/energy_loss.py`)** — Constant/Gaussian or **asymmetric Landau fluctuations** (Chambers–Mallows–Stuck algorithm, `default: landau`).
4. **Scintillation & Optics (`muontoy/materials.py`, `muontoy/light.py`)** — `EJ200` and `BC408`, Poisson yield (~10,000 ph/MeV), bulk attenuation, and multinomial splitting to SiPM-coupled ends.
5. **Realistic SiPM Response (`muontoy/sipm.py`)** — **onsemi `MicroFC-60035-SMT-TA`** (18,980 microcells, thermal DCR, 12% optical crosstalk, 2% afterpulsing, saturation).
6. **Multi-Plate Lead Shield & Volcanic Background (`muontoy/shield.py`, `muontoy/background.py`)** — Supports 0 to $N$ Pb plates along ray travel order (with exact advance to `z = z_Pb` removing the old pivot artifact), Highland/Lynch–Dahl MCS, radiative loss term, and per-layer gamma attenuation (`cotopaxi`, `antisana`, `basalt`, `fumarole_radon`, `laboratory`).
7. **3D Heterogeneous Volcano & Multi-Format Loader (`muontoy/volcano.py`, `muontoy/volcano_model.py`, `muontoy/tomography.py`)** — `ParametricVolcano3D` (dense basement + andesitic edifice + low-density conduit/chamber), loaders for `.asc`, `.csv`, `.xyz`, `.npz`, `.npy`, `.tif/.tiff`, `.obj`, and `.stl` (DEM, voxel 3D, and triangular mesh via Möller–Trumbore), Groom et al. (2001) stochastic rock propagation, and **regularized 2D Tikhonov / MAP tomographic density inversion (`muontoy invert`)** with optional joint gravimetry coupling (Tarantola 2005; Nishiyama et al. 2014).
8. **16-Feature Dataset Pipeline (`muontoy/features.py`, `muontoy/dataset.py`)** — Stratified 70/15/15 `train/val/test` splits across 5 populations (`signal_volcano_muon`, `soft_scattered_muon`, `backward_sky_muon`, `gamma_compton_em`, `accidental_sipm_noise`) using independent RNG streams.
9. **PyTorch Residual DNN & Benchmarks (`muontoy/ml.py`, `scripts/train_ml.py`)** — CUDA-ready `MuonResidualDNN` (`BCEWithLogitsLoss`, `AdamW`, cosine schedule, temperature calibration) benchmarked against `HistGradientBoostingClassifier` (GBDT) and tuned Classical Cuts, with Permutation ΔAUC and Integrated Gradients interpretability.
10. **Interactive Streamlit App (`app.py`, `muontoy/ui_plots.py`)** — Dual Book/Lab modes, live 3D 6-shape & multi-plate Pb preview, sidebar controls for volcano placement `detector_position_m` `(x, y, z)` and `tilt_deg` with automatic `guan2015` zenith centering around `90° − tilt_deg`, Volcanic Planner with **"Mapa 3D / Cargar Modelo"** file uploader, **"Evaluación ML (PyTorch)"** benchmark panel, and **"Costo vs. Rendimiento"** Pareto comparator.
11. **Verifiable Cost vs. Performance Comparator (`muontoy/economics.py`, `muontoy cost-compare`)** — Exact solid-geometry volumes/masses, SiPM counts, and transparent separation between public catalog/literature hardware costs (`MicroFC-60035`, extruded vs. cast scintillator, optional `Kuraray Y-11` WLS, 99.9% Pb) and user-configurable RFQ assumptions (`DAQ/AFE`, CNC machining, field logistics), plotting Pareto frontiers across all 6 geometries.

### ML Benchmark Results (Unified 60,000 events: 10,000 × 6 geometries, CUDA GTX 1650, test split `9,000` events)

![MuonResidualDNN Architecture](docs/arquitectura_ml_muontoy.png)

| Model | ROC-AUC | PR-AUC | F1 | Brier | ECE | Bkg. Rej. @95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **PyTorch Residual DNN (CUDA, 20D)** | **0.9489** | **0.9336** | **0.8592** | **0.0893** | **0.0106** | **78.51%** |
| **Ensemble (DNN + GBDT)** | **0.9545** | **0.9421** | **0.8642** | **0.0848** | **0.0163** | **79.66%** |
| GBDT (`HistGradientBoosting`, 20D) | 0.9548 | 0.9433 | 0.8643 | 0.0846 | 0.0127 | 79.54% |
| Classical Cuts ($\chi^2$ + ToF + kink) | 0.7310 | 0.7138 | 0.5119 | 0.2304 | 0.1473 | 15.39% |

- **Training environment:** `torch 2.14.1+cu126`, **NVIDIA GeForce GTX 1650** (`39.25 MiB` peak VRAM, `184.6 s` total for main model + GBDT + Ensemble + 3-fold CV + 6 Leave-One-Geometry-Out runs + `torch.export` export, `18,689` params).
- **3-Fold Stratified CV (`MuonResidualDNN`):** `ROC-AUC = 0.9421 ± 0.0011`, `F1 = 0.8512 ± 0.0018`.
- **Edge Export (`muon_dnn_volcano.pt2`, `torch.export`):** `175.2 KB`, exact numerical parity `0.0`, CPU single-event latency **`1,706 µs/evt` (`586 evt/s`)**, CPU batch-1024 **`191,583 evt/s`** (`5.22 µs/evt` CPU / `5.42 µs/evt` CUDA).
- **Field robustness / domain-shift (`muontoy robustness`, frozen model, 800 events × 10 scenarios):** Nominal `AUC = 0.9254` (`Rech@95% = 70.9%`), mean across 9 shifted mountain scenarios **`0.9383`**, `combined_stress` **`0.9376`** (vs. classical cuts `0.7130`), worst case `gain_drop_35pct`: **`0.8932`** (`ΔAUC = -0.0322`, diagnosis **`ROBUSTO`**, improved from `SENSIBLE`). Full report: `models/ml_robustness_report.json`.
- **Top features by Integrated Gradients:** `kink_angle_deg`, `pe_total`, `total_edep_mev`, `n_fired_layers`, `pe_ratio_max_min`.

| Geometry | DNN AUC | GBDT AUC | Classical AUC | DNN Rech@95% | LOGO DNN AUC | LOGO Ens. AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bars` | 0.9507 | 0.9570 | 0.7332 | 80.12% | 0.9417 | **0.9515** |
| `triangular_bars` | **0.9685** | 0.9718 | 0.7245 | 83.76% | **0.9213** *(was 0.8313)* | 0.8952 |
| `tubes` | 0.9400 | 0.9457 | 0.6861 | 76.97% | 0.9262 | **0.9389** |
| `pyramids` | 0.9133 | 0.9132 | 0.7400 | 69.70% | 0.8816 | **0.8862** |
| `hexagons` | 0.9574 | 0.9643 | 0.7554 | 81.09% | 0.9446 | **0.9541** |
| `tiles` | 0.9568 | 0.9651 | 0.7809 | 81.58% | 0.9474 | **0.9586** |

### One-Command Reproducibility & CI

```bash
# Re-generate 60k 6-geometry dataset, train (CUDA auto), rebuild diagram & run pytest
python scripts/reproduce_all.py --events-per-geometry 10000 --seed 42 --device auto

# Or step-by-step
python -m muontoy dataset --all-geometries --events-per-geometry 10000 --seed 42 --out datasets/volcano_ml_multigeom_60k
python scripts/train_ml.py --dataset datasets/volcano_ml_multigeom_60k --out models --device cuda --cv --logo
python scripts/generate_ml_diagram.py
```

Automated verification on GitHub Actions (`.github/workflows/ci.yml`) runs `pytest`, checks the `cos_power: 10.0` invariant in `configs/default.yaml`, and enforces zero emojis on every push/PR.

---

## Quickstart

### Windows / Local Python

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

*(Note: `requirements.txt` installs CPU-only PyTorch by default for fast installs and Streamlit Community Cloud compatibility. To enable an NVIDIA GPU locally for retraining, run: `python -m pip install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126`.)*

### Interactive Web App (Streamlit + Plotly)

**Try it online:** [https://toymc-muon.streamlit.app/](https://toymc-muon.streamlit.app/) (hosted on Streamlit Community Cloud).

A dual-mode interactive web application (`app.py`) lets both newcomers and experienced researchers explore volcanic muography visually:

- **Book Mode (Guided):** 5 interactive chapters with progress bar and *Previous / Next* navigation covering cosmic-ray muons, scintillator/SiPM zoom, a live 300-muon demo, noise suppression (cold, Pb shield, ToF, ML), and Cotopaxi campaign exposure planning.
- **Lab Mode (Free):** Clean initial workspace showing **3 KPIs**, the **3D Viewer**, and a segmented bottom panel bar (default: *Clean View*) that expands on demand into *Interpretation*, *Plots*, *Session History*, *Volcanic Planner*, *Design Scans*, *Saved Runs*, *Save / Export*, and *Glossary & Bibliography*.
- **Session Configuration History:** Tracks every run in the current session with an automatic comparison table, one-click **Restore configuration**, and **Reference** selection showing live `Δ` deltas on the main KPIs.
- **Full-Width Volcanic Planner & Clean Charts:** Four dedicated full-width sub-tabs (*Topografía y Opacidad*, *Tiempo de Vuelo (ToF)*, *Exposición Modular*, *Acoplamiento Gravimétrico*) with bottom-placed legends, generous margins for dual-axis labels, and a clean scientific interface free of emojis.
- **Multi-Track & Single-Event 3D Viewer:** Toggle between *All tracks together* (color-coded by status; hover or click any track to inspect and illuminate all activated scintillators) and *Inspect 1 event* with live category counters (including ML-rejected events).
- **Physics Fixes:** Deterministic PyTorch ML weight initialization (`muontoy/ml.py`) and realistic high-energy volcanic preset spectra (`150–6,000 GeV` for 800 m tilt, `1–15 TeV` for 2.5 km base).

```bash
# Direct launch
python -m streamlit run app.py
```

On Windows, double-click **`instalar_windows.bat`** (first-time setup into `.venv`) and then **`iniciar_app.bat`** to open `http://localhost:8501`. See [`docs/DEPLOY_WINDOWS_ES.md`](docs/DEPLOY_WINDOWS_ES.md) for local-network sharing and [`docs/DEPLOY_CLOUD_ES.md`](docs/DEPLOY_CLOUD_ES.md) for one-click deployment on [Streamlit Community Cloud](https://share.streamlit.io/) (`requirements.txt` uses CPU-only PyTorch via `--extra-index-url https://download.pytorch.org/whl/cpu`; select **Python 3.12** in *Advanced settings* and set `MUONTOY_PUBLIC_MODE = "1"`).

### Ubuntu (20.04 / 22.04 / 24.04 LTS)

Automated virtual-environment setup (PEP 668 compliant) and guided demo scripts are included:

```bash
chmod +x setup_ubuntu.sh run_demo.sh
./setup_ubuntu.sh
./run_demo.sh
```

---

## Usage Examples

```bash
# Default cosmic simulation (4 crossed X-Y bar layers, asymmetric Landau dE/dx)
python -m muontoy run --config configs/default.yaml --events 5000

# Explicitly toggle Landau mode and save to a custom directory
python -m muontoy run --config configs/default.yaml --landau --events 5000 --out results/landau_5k

# Fast high-statistics run without rendering Matplotlib PNGs
python -m muontoy run --config configs/default.yaml --events 50000 --no-plots

# Test beam and 3x3 tile geometry presets
python -m muontoy run --config configs/beam.yaml
python -m muontoy run --config configs/tiles.yaml

# Automated geometry parameter sweep (pitch in cm)
python -m muontoy scan --config configs/default.yaml --param pitch_cm --values 5.0,5.2,5.5,6.0 --events 1500 --out results/scan_pitch

# Inspect summary percentiles and angular resolution from a completed run
python scripts/analyze_run.py --dir results/default
```

### Key Reference Results (v1.0 Base Geometry, 5,000 events, seed `12345`)

| Run | `cos_power` ($n$) | Cross All Layers | Triggers | Overall Eff. | Source Rate | Trigger Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Isotropic | 0.0 | 50 | 71 | 1.42% ± 0.17% | 70.37 Hz | 0.999 ± 0.117 Hz |
| Baseline | 2.0 | 143 | 191 | 3.82% ± 0.27% | 23.46 Hz | 0.896 ± 0.063 Hz |
| Intermediate | 4.0 | 232 | 315 | 6.30% ± 0.34% | 14.07 Hz | 0.887 ± 0.048 Hz |
| Current config | 10.0 | 463 | 613 | 12.26% ± 0.46% | 6.40 Hz | 0.784 ± 0.030 Hz |

> On 5,000 cosmic events with `cos_power: 10.0`, 3D least-squares track reconstruction achieves a mean angular resolution of **7.22°** and 100.0% trigger efficiency for muons traversing all four layers.

---

## Security & Robustness Hardening (v2.0)

- **Safe deserialization only:** `models/muon_dnn_volcano.pt` stores plain Python lists (`scaler_mean`/`scaler_std`) and loads strictly with `torch.load(..., weights_only=True)`; every `.npz`/`.npy` reader enforces `allow_pickle=False`.
- **Hardened 3D volcano loaders (`muontoy/volcano_model.py`):** 15 MB file-size limit, DEM/voxel dimension limits (`4M` / `16.7M` cells), `50,000` triangle limit in `.obj`/`.stl`, OBJ face-index bounds checks, Pillow `MAX_IMAGE_PIXELS` guard against decompression bombs, and `cKDTree` replacement for scattered CSV/XYZ interpolation.
- **Safe web & CI defaults:** guaranteed temporary-file cleanup on uploads, HTML escaping in dynamic chips/captions, scan input validation and `15`-point limit, bounded session history (`10` runs), read-only `MUONTOY_PUBLIC_MODE=1` disk guard (auto-enabled on Streamlit Community Cloud), `maxUploadSize = 15`, `127.0.0.1` bind in `iniciar_app.bat`, upper-bounded `requirements.txt`, and `permissions: contents: read` in `.github/workflows/ci.yml`.

## Curated v2.0 Results

Reference runs (`500` events, `seed=12345`) for `volcano_cotopaxi_ml` (with live `residual_dnn` inference) and all 6 scintillator geometries are tracked under [`results/`](results/README.md).

## Verification

```bash
python -m pytest -q
# 98 passed
```

The test suite covers geometry intersections, inverse-CDF cosmic sampling, Landau & Gaussian energy deposition, SiPM noise/saturation, volcanic background, lead shielding, Deep Learning filter integration, volcano base ToF mode, 3D tracking, geometry scans, end-to-end smoke runs, and security/robustness checks (`tests/test_security.py`).

---

## Repository Structure

```text
toymc-muon/
├── .streamlit/config.toml          # Streamlit theme & server defaults
├── configs/                        # YAML presets (default, beam, tiles)
├── docs/                           # PDF manuals, bibliography & Spanish logs
│   ├── BIBLIOGRAFIA_ES.md          # Verified bibliography (52 references)
│   ├── BITACORA_ES.md
│   ├── DEPLOY_CLOUD_ES.md          # Streamlit Community Cloud deployment guide
│   ├── DEPLOY_WINDOWS_ES.md        # Windows double-click & LAN deploy guide
│   ├── PRESENTACION_ES.md
│   ├── INSTRUCCIONES_UBUNTU_ES.md
│   ├── arquitectura_ml_muontoy.png # 300 DPI ML architecture diagram
│   ├── referencias.bib             # BibTeX catalog (LaTeX / Zotero)
│   ├── Propuesta_Tecnica_Muografia_Volcan.pdf
│   ├── Informe_Ejecutivo_Muografia_Lab.pdf
│   ├── Guia_Completa_Fisica_Muografia.pdf
│   └── Resumen_Ejecutivo_Bullet_Points.pdf
├── muontoy/                        # Core simulation package
│   ├── background.py               # Volcanic gamma & radon background
│   ├── cli.py                      # CLI entry point (run, scan, invert, robustness, cost-compare)
│   ├── config.py                   # YAML validation & defaults
│   ├── economics.py                # Verifiable BOM & 6-geometry Pareto comparator
│   ├── energy_loss.py              # Constant/Gaussian & Landau dE/dx
│   ├── geometry.py                 # Bars, tiles, ray-box slab intersection
│   ├── light.py                    # Scintillation yield & optical attenuation
│   ├── materials.py                # EJ-200 & BC-408 properties
│   ├── ml.py                       # PyTorch DNN background classifier
│   ├── output.py                   # NPZ/JSON writers & 7 diagnostic plots
│   ├── scan.py                     # Automated geometry/trigger parameter sweeps
│   ├── shield.py                   # Passive lead shielding attenuation
│   ├── simulate.py                 # Main Monte Carlo simulation loop
│   ├── sipm.py                     # MicroFC-60035 noise & saturation model
│   ├── source.py                   # Cosmic & beam muon generators
│   ├── tracking.py                 # 3D least-squares track reconstruction
│   ├── trigger.py                  # Coincidence logic & accidental rate
│   ├── ui_plots.py                 # Presets, helpers & Plotly figures
│   └── volcano.py                  # Quasi-horizontal muography & ToF mode
├── results/                        # Curated v2.0 reference runs & index
│   └── README.md
├── scripts/                        # Helper CLI, training & diagram scripts
├── tests/                          # 107 automated pytest unit/physics/ML/security/cloud/PDF tests
├── app.py                          # Interactive Streamlit web application
├── generate_documentation_pdfs.py  # Generates physics & cheat-sheet PDFs
├── iniciar_app.bat                 # Windows one-click app launcher
├── instalar_windows.bat            # Windows venv installer
├── run_demo.sh                     # Guided end-to-end demo script (Ubuntu)
├── setup_ubuntu.sh                 # Automated Ubuntu venv setup script
├── requirements.txt
├── JOURNAL.md                      # Chronological development log
└── LICENSE                         # MIT License
```

---

## Development History

See [`JOURNAL.md`](JOURNAL.md) for the full chronological engineering journal across all seven phases (October–December 2026), including physics design choices, coordinator feedback, Streamlit web app evolution, and validation metrics.

## References

A full verified catalog of **52 references** mapped directly to every module and equation is maintained in [`docs/BIBLIOGRAFIA_ES.md`](docs/BIBLIOGRAFIA_ES.md) and [`docs/referencias.bib`](docs/referencias.bib) (BibTeX). Core sources include:

- onsemi (SensL), *C-Series Silicon Photomultipliers (`MICROC-SERIES-D.PDF`)* — `MicroFC-60035-SMT-TA` parameters.
- Galgóczi, G., Albrecht, G., Hamar, G., & Varga, D. (2024). *Background suppression for volcano muography with machine learning*. Machine Learning: Science and Technology, 5(3), 035032. DOI: [10.1088/2632-2153/ad64a7](https://doi.org/10.1088/2632-2153/ad64a7).
- Chambers, J. M., Mallows, C. L., & Stuck, B. W. (1976). *A method for simulating stable random variables*. JASA, 71(354), 340–344.
- Navas, S. et al. (Particle Data Group) (2024). *Review of Particle Physics*. Phys. Rev. D, 110(3), 030001.

## License

Released under the [MIT License](LICENSE).
