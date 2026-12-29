# muontoy (`toymc-muon`)

A modular, pure-Python Monte Carlo simulator for designing and characterizing **cosmic-ray muon telescopes** based on **plastic scintillators (EJ-200 / BC-408)** and **silicon photomultipliers (SiPMs)**, with specialized physics modules for **volcanic muography** (Cotopaxi & Antisana, Ecuador).

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/pytest-52%20passed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Overview

Building a physical muon telescope requires committing to scintillator bar geometries, photosensor models, shielding, and trigger electronics. **muontoy** simulates the full detection chain event by event in NumPy/SciPy (with an optional PyTorch DNN background filter) so designs can be benchmarked, scanned, and verified before hardware procurement.

### Full Simulation Chain

1. **Source Generation (`muontoy/source.py`)** — Cosmic-ray flux sampled via inverse-CDF transform of $I(\theta) \propto \cos^n(\theta)$ with a power-law energy spectrum and Monte Carlo event weights, or a monoenergetic vertical test beam.
2. **3D Detector Geometry (`muontoy/geometry.py`)** — Configurable crossed `X-Y-X-Y` scintillator bar planes or 2D tile arrays with exact analytical ray-box (slab method) path lengths.
3. **Energy Loss (`muontoy/energy_loss.py`)** — Dual model supporting constant MIP + Gaussian straggling or **asymmetric Landau fluctuations** (Chambers–Mallows–Stuck algorithm for $\alpha = 1, \beta = 1$ stable distributions) capturing $\delta$-ray tails in thin scintillators (`default: landau`).
4. **Scintillation & Optics (`muontoy/materials.py`, `muontoy/light.py`)** — Material presets (`EJ200`, `BC408`), Poisson photon yield (~10,000 photons/MeV), exponential bulk attenuation, and multinomial splitting to SiPM-coupled ends.
5. **Realistic SiPM Response (`muontoy/sipm.py`)** — Calibrated to the laboratory's **onsemi `MicroFC-60035-SMT-TA`** C-Series datasheet: 18,980 microcells ($6 \times 6\text{ mm}^2$, $35\ \mu\text{m}$ pitch), temperature-dependent dark count rate (DCR ~1.2 MHz at 21 °C, $V_{\text{br}}$ shift $+21.5\text{ mV}/^\circ\text{C}$), prompt optical crosstalk (~12%), afterpulsing (~2%), and non-linear microcell saturation.
6. **Volcanic Background & Shielding (`muontoy/background.py`, `muontoy/shield.py`)** — Natural gamma/radon environmental background presets (`cotopaxi`, `antisana`, `basalt`, `fumarole_radon`, `laboratory`) and passive lead shielding (default 2.0 cm Pb plate between middle layers).
7. **Coincidence Trigger & Accidental Rate (`muontoy/trigger.py`)** — Multi-layer time-coincidence trigger with configurable photoelectron threshold and coincidence window, plus analytical combinatorial accidental rate estimation.
8. **3D Track Reconstruction (`muontoy/tracking.py`)** — Independent least-squares linear fits in crossed `X–Z` and `Y–Z` planes, reconstructing $(\theta_{\text{reco}}, \phi_{\text{reco}})$ and 3D angular resolution $\Delta\psi$.
9. **Deep Learning Background Filter (`muontoy/ml.py`)** — PyTorch DNN event classifier (`MuonDeepClassifier`) evaluating 7 topological/physical features to separate transmitted muons from spurious noise, inspired by Galgóczi et al. (2024).
10. **Volcanic Base Muography Mode (`muontoy/volcano.py`)** — Quasi-horizontal flux ($\theta \sim 80^\circ\text{--}90^\circ$), topographic tilt optimization ($+5^\circ$ to $+15^\circ$), rock opacity attenuation, and Fast-Output Time-of-Flight (ToF, ~300 ps jitter) upward/backward rejection.
11. **Parameter Scans & Diagnostics (`muontoy/scan.py`, `muontoy/output.py`)** — Automated sweeps over geometry and trigger parameters, saving `events.npz`, `summary.json`, and 7 diagnostic plots (`geometry_3d.png`, `theta_distribution.png`, `edep_spectrum.png`, `pe_spectrum.png`, `hit_map.png`, `energy_vs_pe.png`, `angular_resolution.png`).

---

## Quickstart

### Windows / Local Python

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

### Interactive Web App (Streamlit + Plotly)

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

On Windows, double-click **`instalar_windows.bat`** (first-time setup into `.venv`) and then **`iniciar_app.bat`** to open `http://localhost:8501`. See [`docs/DEPLOY_WINDOWS_ES.md`](docs/DEPLOY_WINDOWS_ES.md) for local-network sharing and Streamlit Community Cloud deployment.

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

## Verification

```bash
python -m pytest -q
# 52 passed
```

The test suite covers geometry intersections, inverse-CDF cosmic sampling, Landau & Gaussian energy deposition, SiPM noise/saturation, volcanic background, lead shielding, Deep Learning filter integration, volcano base ToF mode, 3D tracking, geometry scans, and end-to-end smoke runs.

---

## Repository Structure

```text
toymc-muon/
├── .streamlit/config.toml          # Streamlit theme & server defaults
├── configs/                        # YAML presets (default, beam, tiles)
├── docs/                           # PDF manuals, bibliography & Spanish logs
│   ├── BIBLIOGRAFIA_ES.md          # Verified bibliography (34 references)
│   ├── BITACORA_ES.md
│   ├── DEPLOY_WINDOWS_ES.md        # Windows double-click & cloud deploy guide
│   ├── PRESENTACION_ES.md
│   ├── INSTRUCCIONES_UBUNTU_ES.md
│   ├── referencias.bib             # BibTeX catalog (LaTeX / Zotero)
│   ├── Propuesta_Tecnica_Muografia_Volcan.pdf
│   ├── Informe_Ejecutivo_Muografia_Lab.pdf
│   ├── Guia_Completa_Fisica_Muografia.pdf
│   └── Resumen_Ejecutivo_Bullet_Points.pdf
├── muontoy/                        # Core simulation package
│   ├── background.py               # Volcanic gamma & radon background
│   ├── cli.py                      # CLI entry point (run, scan)
│   ├── config.py                   # YAML validation & defaults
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
├── scripts/                        # Helper CLI & PDF report generators
├── tests/                          # 52 automated pytest unit/physics/UI tests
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

A full verified catalog of **34 references** mapped directly to every module and equation is maintained in [`docs/BIBLIOGRAFIA_ES.md`](docs/BIBLIOGRAFIA_ES.md) and [`docs/referencias.bib`](docs/referencias.bib) (BibTeX). Core sources include:

- onsemi (SensL), *C-Series Silicon Photomultipliers (`MICROC-SERIES-D.PDF`)* — `MicroFC-60035-SMT-TA` parameters.
- Galgóczi, G., Albrecht, G., Hamar, G., & Varga, D. (2024). *Background suppression for volcano muography with machine learning*. Machine Learning: Science and Technology, 5(3), 035032. DOI: [10.1088/2632-2153/ad64a7](https://doi.org/10.1088/2632-2153/ad64a7).
- Chambers, J. M., Mallows, C. L., & Stuck, B. W. (1976). *A method for simulating stable random variables*. JASA, 71(354), 340–344.
- Navas, S. et al. (Particle Data Group) (2024). *Review of Particle Physics*. Phys. Rev. D, 110(3), 030001.

## License

Released under the [MIT License](LICENSE).
