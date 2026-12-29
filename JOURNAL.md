# Development Journal — `toymc-muon` (`muontoy`)

A chronological engineering log documenting the iterative design, physics modeling, coordinator feedback, and verification milestones from v0.1 to the volcanic muography simulator.

---

## Phase 1 — Core Monte Carlo Simulator v0.1 (`2026-10-21`)

**Goal:** Build a fast, transparent, zero-Geant4 cosmic-ray muon telescope simulator in pure Python/NumPy to compare detector geometries before purchasing scintillator bars and SiPMs.

**Implemented:**
- Package skeleton (`muontoy/`), YAML configuration presets (`configs/beam.yaml`, `configs/tiles.yaml`, `configs/default.yaml`), and `scripts/run_sim.py`.
- Material presets (`EJ200`, `BC408`) with realistic density ($1.023\text{--}1.032\text{ g/cm}^3$), light yield (10,000 ph/MeV), attenuation length, refractive index, and decay time ($2.1\text{ ns}$).
- Exact 3D ray-box intersection (`geometry.py`, slab method) supporting crossed `X-Y-X-Y` bar layers and 2D tile arrays.
- Inverse-CDF cosmic-ray angular sampling ($\cos^n\theta\sin\theta$) with Monte Carlo event weights, plus a monoenergetic vertical test beam.
- Optical photon transport (`light.py`) with exponential attenuation and multinomial sharing across coupled ends.

**Key Physics Investigation (`cos_power = n`):**
- While testing `cos_power` values of 0, 2, 4, and 10 (5,000 events, seed `12345`), we observed that raising `n` increased raw trigger counts (50 → 463 traversing all layers) while lowering the integrated hemispherical flux (70.37 Hz → 6.40 Hz).
- Multiplying acceptance by normalized flux keeps the physical trigger rate nearly flat (~0.78–1.00 Hz), confirming that geometric acceptance—not SiPM threshold—limits the counting rate.
- **Verification:** 23 passing unit/physics tests (including a parameterized test for $E[\cos\theta] = (n+1)/(n+2)$ at $n = 1, 3, 5$).

---

## Phase 2 — Physics Completeness & Engineering Tools v1.0 (`2026-11-08`)

**Goal:** Close every open item from the initial backlog so the simulator can produce statistically rigorous design studies.

**Implemented:**
- **Statistical uncertainties (`simulate.py`, `output.py`):** Binomial standard errors ($\sigma_p = \sqrt{p(1-p)/N}$, $\sigma_R = R_{\text{source}}\sigma_p$) saved to `summary.json`, printed in console summaries, and plotted as Poisson $\sqrt{N}$ error bars on `theta_distribution.png`.
- **3D track reconstruction (`tracking.py`):** Independent least-squares linear fits in crossed `X-Z` and `Y-Z` planes yielding $(\theta_{\text{reco}}, \phi_{\text{reco}})$ and 3D opening-angle error $\Delta\psi$ (`angular_resolution.png`, mean **7.22°** on 5,000 events with `cos_power = 10.0`).
- **Automated geometry sweeps (`scan.py`):** CLI command `python -m muontoy scan --param ... --values ...` generating comparison tables and `scan_<param>.png`.
- **Analytical accidental coincidence rate (`trigger.py`):** Combinatorial rate formula $R_{\text{acc}} = \sum_{\text{comb}} M \tau^{M-1} \prod R_i$ to quantify DCR-driven false triggers.
- **Interactive run inspection (`scripts/analyze_run.py`):** Reports percentiles (10/50/90%), energy deposits, photon counts, and angular resolution statistics from `events.npz`.
- **Verification:** Suite expanded from 23 to **33 passed** tests. Updated Spanish technical logs (`docs/BITACORA_ES.md`, `docs/PRESENTACION_ES.md`).

---

## Phase 3 — Portable Ubuntu Demo Packaging (`2026-11-14`)

**Goal:** Prepare a turnkey Linux deployment for a live laboratory demonstration with the research coordinator.

**Implemented:**
- `setup_ubuntu.sh`: Validates Python 3 / `venv`, creates an isolated `.venv` (PEP 668 compliant for Ubuntu 24.04), installs dependencies, and runs `pytest`.
- `run_demo.sh`: Executes tests, a 5,000-event cosmic simulation, `analyze_run.py`, and a pitch-sweep scan (`5.0, 5.2, 5.5, 6.0 cm`) in a single command.
- Converted shell scripts to LF line endings and wrote step-by-step Linux instructions (`docs/INSTRUCCIONES_UBUNTU_ES.md`).

---

## Phase 4 — Realistic Noise, Volcanic Muography & Coordinator Feedback (`2026-11-16` – `2026-11-17`)

**Context:** Following the lab review, the research coordinator requested incorporating:
1. Intrinsic noise of the actual lab photosensor (**onsemi `MicroFC-60035-SMT-TA`**),
2. Natural environmental radiation (rock radionuclides and radon gas),
3. Combinatorial false-coincidence analysis (e.g., muon hitting 2 layers + noise triggering the other 2), and
4. Road-mapping toward 3D volcanic density tomography.

**Implemented:**
- **Real SiPM datasheet modeling (`muontoy/sipm.py`):** Updated parameters to `MicroFC-60035-SMT-TA` (18,980 microcells, $6\times 6\text{ mm}^2$, $35\ \mu\text{m}$, $V_{\text{br}} \approx 24.7\text{ V}$, $+21.5\text{ mV}/^\circ\text{C}$, DCR ~1.2 MHz at 21 °C halving roughly every $-10^\circ\text{C}$, ~12% optical crosstalk, ~2% afterpulsing, optional DCR on unhit channels).
- **Environmental volcanic background (`muontoy/background.py`):** Models gamma/radon Compton interactions across presets (`cotopaxi`, `antisana`, `basalt`, `fumarole_radon`, `laboratory`).
- **Passive lead shielding (`muontoy/shield.py`):** Configurable 2.0 cm Pb absorber plate between middle layers (`z = 15.0 cm`) attenuating low-energy gammas and soft backgrounds.
- **Deep Learning background suppression (`muontoy/ml.py`):** PyTorch DNN classifier (`MuonDeepClassifier`) inspired by Galgóczi et al. (2024), scoring 7 track/physics features with configurable threshold ($P(\mu) \ge 0.50$).
- **Volcanic base muography mode (`muontoy/volcano.py`):** Quasi-horizontal angles ($\theta \sim 80^\circ\text{--}90^\circ$), topographic tilt optimization ($+5^\circ$ to $+15^\circ$), rock-path opacity, and Fast-Output ToF filtering (~300 ps jitter).
- **Reports & tests:** Added `tests/test_advanced_features.py`, `tests/test_volcano.py`, `scripts/generate_pdf_proposal.py`, `scripts/generate_executive_report.py`, and generated technical/executive PDFs in `docs/`.

---

## Phase 5 — Asymmetric Landau Default & Physics Manuals (`2026-11-22`)

**Goal:** Enable physically accurate thin-absorber energy deposition by default and produce concise study documentation.

**Implemented:**
- Switched `configs/default.yaml` to `energy_loss.model: landau` using the Chambers–Mallows–Stuck generator (`muontoy/energy_loss.py`) with $\delta$-ray escape cutoff (MPV ~1.6–1.8 MeV, mean ~2.1 MeV per 1 cm EJ-200 bar).
- Added `--landau` and `--no-plots` flags in `muontoy/cli.py` and config validation in `muontoy/config.py`.
- Performance check: simulated 200 events in ~0.31 s (~630–785 evt/s) — confirmed Matplotlib PNG rendering dominates runtime for small tests, motivating `--no-plots` for large statistics runs.
- Created `generate_documentation_pdfs.py` to produce `docs/Guia_Completa_Fisica_Muografia.pdf` and `docs/Resumen_Ejecutivo_Bullet_Points.pdf`.
- **Verification:** Clean test run on staged repository: **`44 passed`**.

---

## Publication & Documentation Polish (`2026-12-26`)

- Reorganized deliverables under `docs/`, removed stray archives and local temporary files, added MIT `LICENSE`, expanded `.gitignore` and `requirements.txt` (including `torch` and `reportlab`), sanitized local paths, and authored English `README.md` and `JOURNAL.md`.

---

## Phase 6 — Verified Bibliography & Interactive Streamlit Web App v1 (`2026-12-28`)

**Goal:** Consolidate all scientific/technical references and build an accessible interactive web interface (`Streamlit + Plotly`) with one-click Windows deployment.

**Implemented:**
- **Verified bibliography (`docs/BIBLIOGRAFIA_ES.md`, `docs/referencias.bib`):** Compiled 34 traceable references mapped to every simulation module, correcting two prior link mistakes (`Galgóczi et al. 2024` DOI → `10.1088/2632-2153/ad64a7`, and replacing an unrelated PMC ID with `Tanaka et al. 2014` `10.1038/ncomms4381` / `2023` `10.1038/s43586-023-00270-7`).
- **Visualization layer (`muontoy/ui_plots.py`):** 5 ready-to-run presets (`laboratorio`, `cotopaxi_tilt`, `cotopaxi_base`, `haz_calibracion`, `tiles`), 3D Plotly detector/track viewer, 6 interactive diagnostic charts, 4 real-time volcanic planner figures, dual-axis geometry scan chart, plain-language summary interpreter, and saved-run loader.
- **Interactive web app v1 (`app.py`, `.streamlit/config.toml`):** 5 tabs (Simulator & 3D Viewer, Volcanic Planner, Design Scans, Saved Runs Comparator, Glossary & Bibliography) migrated cleanly to `width="stretch"` for Streamlit 1.50+.
- **Windows deployment:** Added `instalar_windows.bat`, `iniciar_app.bat`, and `docs/DEPLOY_WINDOWS_ES.md` (double-click setup/launch, LAN sharing, and Streamlit Community Cloud). Updated `requirements.txt`.
- **Verification:** Added `tests/test_ui_plots.py` (`48 passed` total) and validated `app.py` end-to-end with Streamlit `AppTest` (0 exceptions, 0 errors).

---

## Phase 7 — Streamlit Web App v2: Book Mode, Session History & Multi-Track 3D (`2026-12-29`)

**Goal:** Simplify the initial interface based on user feedback, add a guided book-like onboarding flow, track configurations across a session, and fix ML-rejected and multi-track 3D inspection.

**Implemented:**
- **Dual mode (`app.py`):** Top switcher between **Book Mode (Guided)** (5 interactive chapters with progress bar and *Previous / Next* navigation) and **Lab Mode (Free)** (minimalist sidebar with 2 collapsed expanders, 3 KPIs, 3D viewer, and segmented on-demand panels defaulting to *Clean View*).
- **Session configuration history (`app.py`, `muontoy/ui_plots.py`):** Automatically records each run, renders a comparison table via `build_history_row()`, supports one-click **Restore configuration**, and allows marking any run as **Reference** to display live `Δ` deltas on the KPIs.
- **Multi-track 3D viewer & event filtering (`muontoy/ui_plots.py`):** Added `make_multi_track_3d_figure()`, `_clip_ray_segment()`, `summarize_activated_scintillators()`, `filter_events_by_category()`, and `event_category_counts()` with exact counts per category and click/hover inspection highlighting every activated scintillator.
- **ML determinism & volcanic preset energies (`muontoy/ml.py`, `muontoy/ui_plots.py`):** Seeded PyTorch weight initialization deterministically (`seed=42`) and raised volcanic preset spectra (`150–6,000 GeV` for `cotopaxi_tilt`, `1–15 TeV` for `cotopaxi_base`) so transmitted muons reach the detector instead of being 100% absorbed.
- **Verification:** Expanded `tests/test_ui_plots.py` to cover volcanic transmission, category filters, scintillator deduplication, multi-track 3D `customdata`, session history rows, and ML determinism (`52 passed`). Verified Lab Mode, History panel, and all 5 Book Mode chapters via Streamlit `AppTest` with 0 exceptions and 0 errors.

### UX & Visualization Polish (`2026-12-29`)
- **Volcanic Planner layout overhaul:** Reorganized input controls into two wide 3-column rows and moved the four analytical plots into dedicated full-width sub-tabs (`st.tabs`), preventing chart/text crowding.
- **Plotly margin & legend fixes (`muontoy/ui_plots.py`):** Placed horizontal legends below the X-axis, enabled `automargin=True` on dual Y-axes, increased plot height/margins (`height=430`), and repositioned ToF/histogram annotations (`Media` / `Mediana` and `Corte Δt = 0 ns`) to eliminate overlaps.
- **Emoji removal & documentation sync:** Removed all emojis across source code, tests, UI, and documentation (`README.md`, `JOURNAL.md`, `docs/BITACORA_ES.md`, `docs/DEPLOY_WINDOWS_ES.md`).
- **Bibliography cleanup & PDF reference fixes:** Fixed legacy links in `scripts/generate_pdf_proposal.py` and `scripts/generate_executive_report.py` (`Galgóczi et al. 2024` DOI → `10.1088/2632-2153/ad64a7`, `Tanaka et al.` → `10.1038/ncomms4381` & `10.1038/s43586-023-00270-7`), regenerated both PDFs under `docs/`, removed the temporary audit section from `docs/BIBLIOGRAFIA_ES.md`, and replaced relative module paths with direct GitHub HTTPS links so links work cleanly inside Streamlit.

---

## Phase 8 — Lightweight Multi-Geometry Branch (`simple-geometry`, `2026-12-29`)

**Goal:** Split the repository so detector geometry studies run on a fast, faithful, zero-PyTorch branch supporting 6 interchangeable scintillator shapes, while preserving the full volcanic/ML simulator on a dedicated backup branch.

**Implemented:**
- **Branch split:** Backed up `main` (`91753a6`) to `origin/volcano-ml` and branched `simple-geometry` from it. Pruned `muontoy/ml.py`, `muontoy/volcano.py`, `muontoy/background.py`, `tests/test_volcano.py`, and `tests/test_advanced_features.py`; removed `torch` and `reportlab` from `requirements.txt`.
- **6 exact scintillator geometries (`muontoy/geometry.py`, `muontoy/config.py`):** Added half-space and quadratic analytical intersections (`ray_element_path`) and exact volumes (`element_volume_cm3`) for rectangular bars (`bars`), square tiles (`tiles`), interlocking triangular bars (`triangular_bars`), solid/hollow cylindrical tubes (`tubes`, axis `x`/`y`/`z`), square pyramids/frustums (`pyramids`), and honeycomb regular hexagonal prisms (`hexagons`). Added example configs: `configs/triangular_bars.yaml`, `configs/tubes.yaml`, `configs/pyramids.yaml`, and `configs/hexagons.yaml`.
- **Lead-shield pivot fix (`muontoy/simulate.py`):** Advanced `ray_origin` cleanly to `z = lead_shield.z_cm` (and accumulated `elapsed_flight_ns`) before applying angular deflection so scattered muons no longer pivot around the source plane. Recorded `geometry_kind` in `summary.json`.
- **Weighted-centroid tracking & multi-geometry scans (`muontoy/tracking.py`, `muontoy/scan.py`, `muontoy/cli.py`):** Updated `_measured_axes(box)` for all 6 shapes with signal-weighted (`n_fired`) layer centroids and extended `run_scan` to record `scintillator_volume_cm3`.
- **Zero-PyTorch Streamlit app (`app.py`, `muontoy/ui_plots.py`):** Added 3D Plotly mesh builders for triangular prisms, cylinders, pyramids/frustums, and hexagonal prisms; 7 geometry presets; dynamic per-shape controls; live 3D geometry preview before running a simulation; 5-chapter Geometry Book Mode; and session history rows including `Forma` and `Vol. [cm³]`.
- **Verification:** Added `tests/test_shapes.py` and rewrote `tests/test_ui_plots.py` (including an explicit `"torch" not in sys.modules` check). During verification, fixed a frustum test expectation in `tests/test_shapes.py` (confirming a vertical ray at `(3.5, 3.5)` intersects the slanted skirt for exactly `2/3 cm`). Final suite result: **`51 passed`**.
