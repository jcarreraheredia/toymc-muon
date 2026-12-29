# muontoy (`toymc-muon`)

A modular, pure-Python Monte Carlo simulator for designing and characterizing **cosmic-ray muon telescopes** based on **plastic scintillators (EJ-200 / BC-408)** and **silicon photomultipliers (SiPMs)** — currently on the **`simple-geometry`** branch focused on fast, faithful **multi-geometry detector studies with zero PyTorch dependency**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/pytest-51%20passed-brightgreen)
![Branch](https://img.shields.io/badge/branch-simple--geometry-informational)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Repository Branches

| Branch | Purpose | Dependencies |
| --- | --- | --- |
| **`simple-geometry`** *(this branch)* | Lightweight, faithful core simulator for studying **6 interchangeable scintillator shapes** with exact 3D ray-solid intersections, real SiPM noise, optional Pb shield, and live-preview Streamlit UI. | NumPy, SciPy, Matplotlib, Plotly, Streamlit (**zero PyTorch**) |
| **`volcano-ml`** / **`main`** | Full volcanic muography & ML branch (Cotopaxi/Antisana rock opacity, environmental gamma/radon background, Fast-Output ToF, PyTorch DNN filter, PDF report generators). | Adds PyTorch & ReportLab |

---

## Overview (`simple-geometry`)

Building a physical muon telescope requires comparing scintillator bar shapes, cross-sections, pitches, and layer spacings before hardware procurement. **muontoy (`simple-geometry`)** keeps the real detection physics intact while removing ML/volcanic overhead so geometry comparisons are fast, transparent, and reproducible.

### 6 Interchangeable Scintillator Geometries (`muontoy/geometry.py`)

| Geometry key | Config file | Solid & Analytical Intersection |
| --- | --- | --- |
| `bars` | `configs/default.yaml` | Crossed `X-Y-X-Y` rectangular bars (exact slab method) |
| `tiles` | `configs/tiles.yaml` | 2D square tile arrays (`grid: [nx, ny]`) |
| `triangular_bars` | `configs/triangular_bars.yaml` | Interlocking triangular bars (MINOS/MURAVES style, alternating apex orientation, half-space intersection) |
| `tubes` | `configs/tubes.yaml` | Solid or hollow cylindrical tubes along `x`, `y`, or `z` (exact quadratic cylinder + inner bore subtraction) |
| `pyramids` | `configs/pyramids.yaml` | Square pyramids or frustums (`top_cm = 0` for sharp apex, apex up/down, half-space intersection) |
| `hexagons` | `configs/hexagons.yaml` | Honeycomb regular hexagonal prisms (exact 8-plane half-space intersection) |

### Full Simulation Chain

1. **Source Generation (`muontoy/source.py`)** — Cosmic-ray flux sampled via inverse-CDF transform of $I(\theta) \propto \cos^n(\theta)$ with a power-law energy spectrum and Monte Carlo event weights, or a monoenergetic vertical test beam.
2. **Exact 3D Detector Geometry (`muontoy/geometry.py`)** — Supports all 6 scintillator shapes with exact analytical path lengths (`ray_element_path`) and solid volumes (`element_volume_cm3`).
3. **Energy Loss (`muontoy/energy_loss.py`)** — Dual model supporting constant MIP + Gaussian straggling or **asymmetric Landau fluctuations** (Chambers–Mallows–Stuck algorithm for $\alpha = 1, \beta = 1$ stable distributions) capturing $\delta$-ray tails (`default: landau`).
4. **Scintillation & Optics (`muontoy/materials.py`, `muontoy/light.py`)** — Material presets (`EJ200`, `BC408`), Poisson photon yield (~10,000 photons/MeV), exponential bulk attenuation, and multinomial splitting to SiPM-coupled ends.
5. **Realistic SiPM Response (`muontoy/sipm.py`)** — Calibrated to the laboratory's **onsemi `MicroFC-60035-SMT-TA`** C-Series datasheet: 18,980 microcells ($6 \times 6\text{ mm}^2$, $35\ \mu\text{m}$ pitch), temperature-dependent dark count rate (DCR ~1.2 MHz at 21 °C, $V_{\text{br}}$ shift $+21.5\text{ mV}/^\circ\text{C}$), prompt optical crosstalk (~12%), afterpulsing (~2%), and non-linear microcell saturation.
6. **Optional Passive Lead Shield (`muontoy/shield.py`, `muontoy/simulate.py`)** — Configurable Pb plate between layers (disabled by default in `simple-geometry`). Deflection advances the muon ray cleanly to `z = lead_shield.z_cm` before scattering (fixing the earlier source-plane pivot artifact).
7. **Coincidence Trigger & Accidental Rate (`muontoy/trigger.py`)** — Multi-layer time-coincidence trigger with configurable photoelectron threshold and coincidence window, plus analytical combinatorial accidental rate estimation.
8. **3D Track Reconstruction (`muontoy/tracking.py`)** — Signal-weighted (`n_fired`) centroid per layer for all 6 shapes followed by independent least-squares linear fits in `X–Z` and `Y–Z` planes, yielding $(\theta_{\text{reco}}, \phi_{\text{reco}})$ and 3D angular resolution $\Delta\psi$.
9. **Parameter Scans & Diagnostics (`muontoy/scan.py`, `muontoy/output.py`)** — Automated sweeps across geometry and trigger parameters (`pitch_cm`, `count`, `width_cm`, `radius_cm`, `thickness_cm`, `layer_gap`, `threshold_pe`, `min_layers`, `cos_power`) recording `scintillator_volume_cm3`, plus `events.npz`, `summary.json`, and 7 diagnostic plots.

---

## Quickstart

### Windows / Local Python

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

### Interactive Web App (Streamlit + Plotly)

A lightweight, zero-PyTorch dual-mode interactive web application (`app.py`) built for geometry exploration:

- **Book Mode (Guided):** 5 interactive chapters with progress bar and *Previous / Next* navigation covering cosmic-ray muons, scintillator shape comparison, optical/SiPM response, a live demo simulation, and parameter sweeps.
- **Lab Mode (Free):** Minimalist sidebar with a dynamic **shape selector** (6 geometries + dimension controls), **live 3D preview** that updates immediately when geometry changes before running the simulation, **3 KPIs** with `Ref` deltas, a dual multi-track / single-event 3D viewer, and segmented on-demand panels (*Clean View*, *Interpretation*, *Plots*, *Session History*, *Design Scans*, *Saved Runs*, *Save / Export*, *Glossary & Bibliography*).
- **Session Configuration History:** Tracks every run with `Forma` and `Vol. [cm³]`, one-click **Restore configuration**, and **Reference** comparison deltas.
- **Zero Emojis / Clean Scientific Charts:** Wide margins, bottom legends, and `width="stretch"` compatibility for Streamlit 1.50+.

```bash
# Direct launch
python -m streamlit run app.py
```

On Windows, double-click **`instalar_windows.bat`** (first-time setup into `.venv`) and then **`iniciar_app.bat`** to open `http://localhost:8501`. See [`docs/DEPLOY_WINDOWS_ES.md`](docs/DEPLOY_WINDOWS_ES.md) for local-network sharing and Streamlit Community Cloud deployment.

### Ubuntu (20.04 / 22.04 / 24.04 LTS)

```bash
chmod +x setup_ubuntu.sh run_demo.sh
./setup_ubuntu.sh
./run_demo.sh
```

---

## Usage Examples

```bash
# Default cosmic simulation (4 crossed X-Y rectangular bar layers, Landau dE/dx)
python -m muontoy run --config configs/default.yaml --events 5000

# New scintillator shape presets
python -m muontoy run --config configs/triangular_bars.yaml --events 2000
python -m muontoy run --config configs/tubes.yaml --events 2000
python -m muontoy run --config configs/pyramids.yaml --events 2000
python -m muontoy run --config configs/hexagons.yaml --events 2000

# Test beam and 3x3 tile presets
python -m muontoy run --config configs/beam.yaml
python -m muontoy run --config configs/tiles.yaml

# Automated geometry parameter sweep (pitch in cm)
python -m muontoy scan --config configs/default.yaml --param pitch_cm --values 5.0,5.2,5.5,6.0 --events 1500 --out results/scan_pitch

# Inspect summary percentiles and angular resolution from a completed run
python scripts/analyze_run.py --dir results/default
```

### Key Reference Results (`configs/default.yaml`, v1.0 Base Geometry, 5,000 events, seed `12345`)

| Run | `cos_power` ($n$) | Cross All Layers | Triggers | Overall Eff. | Source Rate | Trigger Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Isotropic | 0.0 | 50 | 71 | 1.42% ± 0.17% | 70.37 Hz | 0.999 ± 0.117 Hz |
| Baseline | 2.0 | 143 | 191 | 3.82% ± 0.27% | 23.46 Hz | 0.896 ± 0.063 Hz |
| Intermediate | 4.0 | 232 | 315 | 6.30% ± 0.34% | 14.07 Hz | 0.887 ± 0.048 Hz |
| Current config | 10.0 | 463 | 613 | 12.26% ± 0.46% | 6.40 Hz | 0.784 ± 0.030 Hz |

---

## Verification

```bash
python -m pytest -q
# 51 passed
```

The test suite covers exact analytical ray-solid intersections and volumes for all 6 scintillator shapes, inverse-CDF cosmic sampling, Landau & Gaussian energy deposition, SiPM noise/saturation, optional lead shielding (including the non-pivoting deflection test), weighted-centroid 3D tracking, geometry scans, Plotly UI/preset helpers, absence of PyTorch imports, and end-to-end smoke runs.

---

## Repository Structure

```text
toymc-muon/
├── .streamlit/config.toml          # Streamlit theme & server defaults
├── configs/                        # YAML presets for all 6 shapes + test beam
│   ├── default.yaml                # Crossed rectangular bars (cos_power: 10.0)
│   ├── beam.yaml                   # Vertical monoenergetic test beam
│   ├── tiles.yaml                  # 3x3 square tiles
│   ├── triangular_bars.yaml        # Interlocking triangular bars
│   ├── tubes.yaml                  # Solid/hollow cylindrical tubes
│   ├── pyramids.yaml               # Square pyramids / frustums
│   └── hexagons.yaml               # Honeycomb hexagonal prisms
├── docs/                           # Bibliography, manuals & Spanish logs
│   ├── BIBLIOGRAFIA_ES.md          # Verified bibliography (34 references)
│   ├── BITACORA_ES.md
│   ├── DEPLOY_WINDOWS_ES.md        # Windows double-click & cloud deploy guide
│   ├── PRESENTACION_ES.md
│   ├── INSTRUCCIONES_UBUNTU_ES.md
│   └── referencias.bib             # BibTeX catalog (LaTeX / Zotero)
├── muontoy/                        # Core simulation package (zero PyTorch)
│   ├── cli.py                      # CLI entry point (run, scan)
│   ├── config.py                   # YAML validation for 6 shapes
│   ├── energy_loss.py              # Constant/Gaussian & Landau dE/dx
│   ├── geometry.py                 # 6 shapes, exact ray-solid intersections & volumes
│   ├── light.py                    # Scintillation yield & optical attenuation
│   ├── materials.py                # EJ-200 & BC-408 properties
│   ├── output.py                   # NPZ/JSON writers & 7 diagnostic plots
│   ├── scan.py                     # Multi-geometry parameter sweeps
│   ├── shield.py                   # Optional passive lead shielding
│   ├── simulate.py                 # Main Monte Carlo loop (lead pivot fix)
│   ├── sipm.py                     # MicroFC-60035 noise & saturation model
│   ├── source.py                   # Cosmic & beam muon generators
│   ├── tracking.py                 # Weighted-centroid 3D track reconstruction
│   ├── trigger.py                  # Coincidence logic & accidental rate
│   └── ui_plots.py                 # 7 geometry presets & Plotly 3D/2D figures
├── scripts/                        # Helper CLI & report generators
├── tests/                          # 51 automated pytest unit/physics/UI tests
│   ├── test_geometry.py
│   ├── test_physics.py
│   ├── test_scan.py
│   ├── test_shapes.py              # Exact tests for triangles, tubes, pyramids, hexagons
│   ├── test_smoke.py
│   ├── test_tracking.py
│   └── test_ui_plots.py            # Presets, 3D meshes, history & no-torch check
├── app.py                          # Interactive Streamlit web app (zero PyTorch)
├── iniciar_app.bat                 # Windows one-click app launcher
├── instalar_windows.bat            # Windows venv installer
├── run_demo.sh                     # Guided end-to-end demo script (Ubuntu)
├── setup_ubuntu.sh                 # Automated Ubuntu venv setup script
├── requirements.txt                # Lightweight deps (no torch, no reportlab)
├── JOURNAL.md                      # Chronological development log
└── LICENSE                         # MIT License
```

---

## Development History

See [`JOURNAL.md`](JOURNAL.md) for the full chronological engineering journal across all eight phases (October–December 2026), including the split between `simple-geometry` and `volcano-ml`.

## References

A full verified catalog of **34 references** mapped directly to every module and equation is maintained in [`docs/BIBLIOGRAFIA_ES.md`](docs/BIBLIOGRAFIA_ES.md) and [`docs/referencias.bib`](docs/referencias.bib) (BibTeX). Core sources include:

- onsemi (SensL), *C-Series Silicon Photomultipliers (`MICROC-SERIES-D.PDF`)* — `MicroFC-60035-SMT-TA` parameters.
- Chambers, J. M., Mallows, C. L., & Stuck, B. W. (1976). *A method for simulating stable random variables*. JASA, 71(354), 340–344.
- Navas, S. et al. (Particle Data Group) (2024). *Review of Particle Physics*. Phys. Rev. D, 110(3), 030001.

## License

Released under the [MIT License](LICENSE).
