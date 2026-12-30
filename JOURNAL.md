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

## Phase 9 — Realistic Volcanic Physics, 45k Dataset & PyTorch Residual DNN (`volcano-ml`, `2026-12-29`)

**Goal:** Upgrade the `volcano-ml` branch into a physically realistic volcanic muography and machine-learning pipeline with sectioned milestone commits.

**Implemented:**
- **Milestone 1 (`a10dd61`):** Merged the 6 exact scintillator shapes and weighted-centroid tracking from `simple-geometry`, upgraded `LeadShield` (`muontoy/shield.py`) to support 1–N plates with Highland/Lynch–Dahl MCS and radiative energy loss, fixed the lead-shield pivot bug in `muontoy/simulate.py`, and wired per-layer gamma attenuation in `muontoy/background.py`. Verified: `64 passed`.
- **Milestone 2 (`f9ad204`):** Implemented continuous coupled $(E, \theta)$ Guan et al. (2015) flux with Earth-curvature correction ($\cos\theta^*$) in `muontoy/source.py`, created `muontoy/volcano_model.py` with `ParametricVolcano3D` (`cotopaxi_3d`, `antisana_3d`) and multi-format loaders (`.asc`, `.csv`, `.xyz`, `.npz`, `.npy`, `.tif/.tiff`, `.obj`, `.stl`), added `propagate_muon_through_rock()` in `muontoy/volcano.py`, and created `configs/volcano_cotopaxi_ml.yaml`. Verified: `69 passed`.
- **Milestone 3 (`8c3736d`):** Created `muontoy/features.py` (16 physical observables including front/rear `kink_angle_deg`, multiplicity, energy asymmetry, and signed `ToF`) and `muontoy/dataset.py` (fast 5-class generator with independent-RNG 70/15/15 splits across `signal_volcano_muon`, `soft_scattered_muon`, `backward_sky_muon`, `gamma_compton_em`, `accidental_sipm_noise`). Generated `datasets/volcano_ml_45k` (31,500 train / 6,750 val / 6,750 test). Verified: `71 passed`.
- **Milestone 4 (PyTorch training & benchmarks):** Replaced synthetic DNN weights with CUDA-ready `MuonResidualDNN` (`BCEWithLogitsLoss`, `AdamW`, cosine schedule, early stopping, temperature calibration), trained on 45k events (CPU wheel `torch 2.13.0+cpu`; host GPU is GTX 1650 4 GB), and benchmarked against `HistGradientBoostingClassifier` (GBDT) and tuned Classical Cuts. Results on 6,750 test events:
  - **PyTorch Residual DNN:** `ROC-AUC = 0.9660`, `PR-AUC = 0.9582`, `F1 = 0.8784`, `Brier = 0.0737`, `ECE = 0.0064`, Bkg. Rej. @95% = **`82.62%`**.
  - **GBDT (`HistGradientBoosting`):** `ROC-AUC = 0.9654`, `PR-AUC = 0.9575`, `F1 = 0.8768`, `Brier = 0.0743`, `ECE = 0.0143`, Bkg. Rej. @95% = **`82.06%`**.
  - **Classical Cuts:** `ROC-AUC = 0.7416`, `PR-AUC = 0.7268`, `F1 = 0.5369`, `Brier = 0.2169`, `ECE = 0.1123`, Bkg. Rej. @95% = **`15.65%`**.
  - Saved `models/muon_dnn_volcano.pt` and `models/ml_evaluation_report.json`. Verified: `74 passed`.
- **Milestone 5 (UI & bibliography):** Added 6-shape 3D meshes, multi-plate Pb visualization, `cotopaxi_ml_3d` preset, **"Mapa 3D / Cargar Modelo"** sub-tab with multi-format uploader, and **"Evaluación ML (PyTorch)"** benchmark panel in `app.py` / `muontoy/ui_plots.py`. Expanded `docs/BIBLIOGRAFIA_ES.md` and `docs/referencias.bib` from 34 to **38 verified references** (`guan2015`, `pagano2021ecomug`, `niess2018pumas`, `lundberg2017shap`).

### Post-Review Fixes & UI Controls (`2026-12-29`)
- **Preset switching & restore fix (`674ed5b`):** Guarded `st.session_state["sb_preset"]` inside `_sync_sidebar_from_config(..., include_preset=...)` and deferred History restore via `_pending_sidebar_sync` in `_init_session_state()`, eliminating `StreamlitAPIException` when switching presets or restoring historical runs.
- **Tilted-telescope frame rotation for `guan2015` (`b1d34f5`):** Added `telescope_frame_basis(tilt_deg)` in `muontoy/source.py` to rotate sky rays into the tilted detector frame while keeping exact sky line-of-sight vectors (`los_dx`, `los_dy`, `los_dz`) for 3D volcano ray-tracing in `muontoy/simulate.py`. Repositioned `configs/volcano_cotopaxi_ml.yaml` to a realistic Cotopaxi flank (`[-2300, 0, 1050] m`, `tilt_deg = 18°`), yielding **`51` triggers**, **`35` full crossings**, **`354` rock-absorbed muons**, `E_min = 4.29 TeV`, **`2.86°`** mean angular resolution, and **`10` ML-rejected events** on a 500-event run (`seed = 42`).
- **Interactive volcano placement & auto-centered zenith (`app.py`):** Added sidebar sliders for `detector_position_m` (`x, y, z`) and altitude control in *Mapa 3D / Cargar Modelo*, plus automatic re-centering of the `guan2015` zenith window around `90° − tilt_deg` (`±14°`) so changing `tilt_deg` preserves detector acceptance. Synced `docs/BITACORA_ES.md`.

---

## Phase 10 — CUDA GTX 1650, Unified 6-Geometry Training, Animated Visualizer & CI (`volcano-ml`, `2026-12-29`)

- **PyTorch CUDA enabled:** Upgraded global Python 3.14 `torch` from `2.13.0+cpu` to **`2.14.1+cu126`** on **NVIDIA GeForce GTX 1650**. Switched `_train_single_dnn` in `muontoy/ml.py` to GPU-resident mini-batching (eliminating Windows `DataLoader(pin_memory=True)` stall).
- **Unified 60,000-event 6-geometry dataset & CUDA training:** Added `generate_multigeometry_dataset()` (`10,000` × 6 shapes, independent `SeedSequence` splits, `geometry_*` tracking), 3-fold stratified CV, Leave-One-Geometry-Out (LOGO) validation, and `extract_layer_activations()`. Results on 9,000 test events (`38.9 MiB` VRAM, `134.4 s` total for main + GBDT + CV + 6 LOGO):
  - **PyTorch Residual DNN:** `ROC-AUC = 0.9495`, `PR-AUC = 0.9350`, `F1 = 0.8589`, `ECE = 0.0151`, Rech@95% = **`78.69%`** (best shape: `triangular_bars`, `AUC = 0.9676`, `Rech@95% = 83.52%`).
  - **GBDT (`HistGradientBoosting`):** `ROC-AUC = 0.9543`, `F1 = 0.8656`, Rech@95% = **`79.94%`**.
  - **Classical Cuts:** `ROC-AUC = 0.7310`, `F1 = 0.5119`, Rech@95% = **`15.39%`**.
  - **3-Fold CV:** `ROC-AUC = 0.9414 ± 0.0015`, `F1 = 0.8508 ± 0.0021`.
  - **LOGO unseen-shape AUC:** `tiles = 0.9503`, `hexagons = 0.9466`, `bars = 0.9373`, `tubes = 0.9172`, `pyramids = 0.8867`, `triangular_bars = 0.8313`.
- **Animated ML visualizer & HD diagram:** Added 6-step animated forward-pass visualizer (`make_ml_architecture_animation_figure`) and per-geometry chart (`make_ml_per_geometry_figure`) inside `Evaluación ML (PyTorch)`, plus 300 DPI static diagram `docs/arquitectura_ml_muontoy.png` (`scripts/generate_ml_diagram.py`).
- **GitHub reproducibility & CI:** Added `scripts/reproduce_all.py` and `.github/workflows/ci.yml` (`pytest`, `cos_power: 10.0` invariant, zero-emoji check). Verified: **`77 passed`**.

---

## Phase 11 — Security Hardening, Curated v2.0 Results, Updated Docs, and `main` Promotion (2026-12-29)

- **Deserialization hardening:** Migrated `models/muon_dnn_volcano.pt` in-place to plain Python lists for `scaler_mean`/`scaler_std` (verified exact `0.00e+00` numerical diff), switched `torch.load` to `weights_only=True`, converted dataset string arrays from `dtype=object` to `dtype=str`, and enforced `allow_pickle=False` across all `np.load` calls (`muontoy/ml.py`, `muontoy/volcano_model.py`, `scripts/analyze_run.py`, `app.py`).
- **3D loader DoS hardening (`muontoy/volcano_model.py`):** Added 15 MB file-size limit, DEM (`4M` cells) and voxel (`16.7M` cells) caps, `50,000` triangle caps for `.obj`/`.stl`, OBJ vertex-index bounds checks, Pillow `MAX_IMAGE_PIXELS` guard, and `cKDTree` scattered CSV/XYZ interpolation.
- **Web app, config & CI hardening:** Guaranteed temp-file cleanup on uploads, HTML escaping in dynamic badges/captions, scan parsing validation and 15-point cap, bounded session history (`10` runs), `MUONTOY_PUBLIC_MODE=1` disk-write guard, `maxUploadSize = 15` in `.streamlit/config.toml`, `127.0.0.1` bind in `iniciar_app.bat`, upper-bounded `requirements.txt`, and `permissions: contents: read` in `.github/workflows/ci.yml`.
- **Tests:** Added `tests/test_security.py` covering checkpoint safety, non-pickle datasets, loader limits, `cKDTree` CSV loading, and scan input validation (**`82 passed`**).
- **Curated v2.0 `results/` & docs:** Replaced stale Oct–Nov 2026 outputs with 7 fresh reproducible runs (`500` events, `seed=12345`: `volcano_cotopaxi_ml` + all 6 shapes) indexed in `results/README.md`, updated `docs/DEPLOY_WINDOWS_ES.md`, `docs/PRESENTACION_ES.md`, `docs/INSTRUCCIONES_UBUNTU_ES.md`, and `docs/BIBLIOGRAFIA_ES.md` (`/blob/main/` links), and promoted `volcano-ml` to `main` via fast-forward merge.

---

## Phase 12 — Block 1: Station Altitude Physics & Interactive Slider (2026-12-29)

- **Physics (`muontoy/source.py`, `muontoy/background.py`, `muontoy/volcano.py`):** Added barometric atmospheric depth `altitude_overburden_g_cm2(h)`, energy-dependent muon flux scaling `altitude_muon_flux_factor(h, E)` (`L_mu = 4900 + 750E m`, Hebbeker & Timmermans 2002), and soft atmospheric EM background scaling `altitude_em_background_factor(h)` (`H_EM = 1900 m`), preserving exact `1.0` identity at sea level (`0 m`).
- **Config, CLI & presets:** Added validated `source.altitude_m` (`0–6000 m`, default `0.0` in `default.yaml`, `4500.0` in `volcano_cotopaxi_ml.yaml` and Cotopaxi presets), CLI `--altitude-m` override, and summary telemetry (`altitude_m`, `altitude_muon_factor`, `altitude_em_factor`).
- **Streamlit UI:** Added prominent sidebar altitude slider (`0–6000 m`) with live atmospheric overburden / muon / EM multipliers, Volcanic Planner altitude slider wired into `ModularExposureEstimator` and `make_exposure_figure`, inline plain-language note, and `Altitud [m]` column in Session History.
- **Bibliography & tests:** Added `[hebbeker2002]` (`39` verified references) and `tests/test_altitude.py` (5 tests covering sea-level identity, altitude/energy monotonicity, background/exposure scaling, validation, UI helpers & CLI `--altitude-m`, plus sidebar slider assertion in `tests/test_security.py`). Suite: **`87 passed`**.

---

## Phase 13 — Block 2: Regularized 2D Tomographic Density Inversion (2026-12-29)

- **Forward & inverse module (`muontoy/tomography.py`):** Added `integrated_guan2015_flux_table()` (altitude-aware integral flux), `simulate_muography_campaign()` (Poisson signal + ML-suppressed residual background + systematic subtraction error), and `invert_density_2d()` (first-order Tikhonov / MAP sparse linear solve with optional 11-station joint gravimetry coupling and conduit SNR detection).
- **UI & CLI:** Added `make_tomography_inversion_figure()` (2×2 Plotly heatmap grid) in `muontoy/ui_plots.py`, new **"Inversión Tomográfica 2D"** tab in the Volcanic Planner (`app.py`) with filter/smoothing/gravimetry controls and CSV export, and `python -m muontoy invert` CLI subcommand writing `inversion_summary.json` and `inversion_maps.npz` (`allow_pickle=False`).
- **Bibliography & tests:** Added `[tarantola2005]` (`40` verified references) and `tests/test_tomography.py` (5 tests covering flux table monotonicity, Cotopaxi conduit recovery, ML filter improvement over unfiltered, joint gravimetry + exposure scaling, and Plotly/CLI outputs). Suite: **`92 passed`**.

---

## Phase 14 — Block 3: Field Robustness & Domain-Shift Benchmark (2026-12-29)

- **Robustness module (`muontoy/robustness.py`):** Added 10 Andean mountain perturbation scenarios (`nominal_0c`, `cold_minus10c`, `warm_15c`, `dcr_3x`, `dcr_5x`, `gain_drop_20pct`, `gain_drop_35pct`, `fumarole_radon`, `timing_jitter_600ps`, `combined_stress`), non-mutating `apply_field_perturbation()`, and `evaluate_model_under_domain_shift()` loading the frozen checkpoint strictly via `weights_only=True`.
- **Measured benchmark (`models/ml_robustness_report.json`, 800 evt × 10 scenarios):** Nominal `AUC = 0.9268`, mean shifted `AUC = 0.9203`, `all_above_085 = true`, `combined_stress` `AUC = 0.8890` (vs classical cuts `0.7130`), worst scenario `gain_drop_35pct` `AUC = 0.8751` (`ΔAUC = -0.0517`, `status = SENSIBLE`), confirming SiPM PDE/gain drift dominates over DCR or radon noise.
- **UI, CLI & tests:** Added `make_ml_robustness_figure()` (`muontoy/ui_plots.py`), **"Robustez en Campo"** tab + custom extreme-condition stress tester in `app.py`, `python -m muontoy robustness` CLI subcommand, and `tests/test_robustness.py` (3 tests). Suite: **`95 passed`**.

---

## Phase 15 — Repo Review Bibliography Sync & Block 4: LOGO Generalization, Ensemble & Edge Export (2026-12-29)

- **Repo review & bibliography:** Verified clean git branches, zero security regressions (`weights_only=False` / `allow_pickle=True` = 0 hits outside negative test), and expanded `docs/BIBLIOGRAFIA_ES.md` + `docs/referencias.bib` to **44 verified references** (`[he2016resnet]`, `[guo2017calibration]`, `[sundararajan2017ig]`, `[hendrycks2019robustness]`).
- **Invariant features, domain jitter & ensemble (`muontoy/ml.py`):** Added 4 geometry/scale-invariant observables (`pe_per_layer_log`, `edep_per_layer`, `mult_excess`, `pe_per_edep_log` -> 20D), mild training-time calibration & multiplicity jitter, and calibrated `ensemble_dnn_gbdt` (`0.5 * DNN + 0.5 * GBDT`).
- **Retrained on GTX 1650 CUDA (60k events, `184.6 s`, `39.25 MiB` VRAM):**
  - `triangular_bars` LOGO AUC jumped **`0.8313 -> 0.9213` (+0.0900)**; `bars` `0.9373 -> 0.9417`, `tubes` `0.9172 -> 0.9262`, 3-fold CV `0.9421 ± 0.0011`, DNN ECE **`0.0151 -> 0.0106`**.
  - Ensemble `AUC = 0.9545` (`Rech@95% = 79.66%`); LOGO Ensemble: `tiles 0.9586`, `hexagons 0.9541`, `bars 0.9515`, `tubes 0.9389`.
  - Field robustness upgraded **`SENSIBLE -> ROBUSTO`**: `gain_drop_35pct` `0.8751 -> 0.8932` (`ΔAUC = -0.0322`), `combined_stress` **`0.8890 -> 0.9376`**, mean shifted AUC `0.9203 -> 0.9383`.
- **Edge export (`muon_dnn_volcano.pt2`, `torch.export`):** `175.19 KB`, parity error `0.0`, CPU single-event latency `1,705.6 µs` (`586 evt/s`), batch-1024 `191,583 evt/s` (`5.22 µs/evt` CPU / `5.42 µs/evt` CUDA). Migrated from deprecated `torch.jit` for forward compatibility with PyTorch CPU wheels in CI.
- **Diagram, UI & tests:** Regenerated `docs/arquitectura_ml_muontoy.png` (20D + Ensemble), added Ensemble row + LOGO Ensemble column + Edge Export card in `app.py`, and added `tests/test_logo_and_edge.py` (3 tests). Suite: **`98 passed`**.

---

## Phase 16 — Block 5: Verifiable Cost vs. Performance Comparator & Bibliography (52 refs) (2026-12-29)

- **Cost economics module (`muontoy/economics.py`):** Implemented exact solid-volume calculations for all 6 geometries (`box`, `triangular_bar`, `tube`, `pyramid` frustum, `hexagon`), strict separation between verifiable catalog/literature costs (`SiPM MicroFC-60035` `$27.78/u`, extruded scintillator `$10/kg` vs cast `$60/kg`, optional `Kuraray Y-11` WLS `$6/m`, commercial 99.9% Pb `$5.5/kg`) and configurable RFQ assumptions (`DAQ/AFE`, CNC machining, Andean field logistics — defaulting to `$0` in `verifiable_only`).
- **Standardized 6-geometry benchmark (`muontoy cost-compare --profile verifiable_only --events 500 --seed 12345`):**
  - `bars` (40 SiPMs, `2.56 kg`, extruded): **`$1,136.78`**, eff `0.030`, res **`7.63°`**, DNN AUC `0.9507` (**Pareto ML & Angular**).
  - `hexagons` (36 SiPMs, `2.91 kg`, cast): `$1,174.46`, eff `0.020`, res `40.78°`, DNN AUC `0.9574` (**Pareto ML**).
  - `tiles` (36 SiPMs, `3.68 kg`, cast): `$1,221.05`, eff **`0.048`**, res `14.72°`, DNN AUC `0.9568` (**Pareto Efficiency**).
  - `pyramids` (36 SiPMs, `4.12 kg`, cast): `$1,247.56`, eff `0.022`, res `40.40°`, DNN AUC `0.9133`.
  - `tubes` (56 SiPMs, `4.86 kg`, cast): `$1,847.24`, eff `0.026`, res `10.34°`, DNN AUC `0.9400`.
  - `triangular_bars` (88 SiPMs, `4.32 kg`, extruded): `$2,487.85`, eff `0.026`, res `19.60°`, DNN AUC **`0.9685`** (**Pareto ML**).
- **UI, CLI, bibliography & tests:** Added `make_cost_pareto_figure()` (`muontoy/ui_plots.py`), **"Costo vs. Rendimiento"** panel with editable RFQ assumptions + CSV export + source traceability table (`app.py`), `python -m muontoy cost-compare` CLI subcommand, 8 newly verified references (`[pladalmau2001]`, `[axani2018cosmicwatch]`, `[axani2025v3x]`, `[vanamelrooij2022blosm]`, `[ambrosi2013muray]`, `[baccani2019mima]`, `[penarodriguez2020mute]`, `[penarodriguez2023sipm]` -> **52 references** total), and `tests/test_economics.py` (3 tests). Suite: **`101 passed`**.

---

## Phase 17 — Block 6: Streamlit Community Cloud Deployment Readiness (2026-12-29)

- **CPU-only PyTorch & Cloud config:** Prepended `--extra-index-url https://download.pytorch.org/whl/cpu` to `requirements.txt` (avoiding the >2.5 GB CUDA wheel OOM on Cloud runners), removed hardcoded `port = 8501`, and enabled `enableXsrfProtection = true` in `.streamlit/config.toml` (keeping `maxUploadSize = 15` MB and omitting `headless = true` so Windows auto-open still works).
- **Caching & `PUBLIC_MODE` resource guards (`app.py`):** Added `@st.cache_data` helpers (`_run_cached_demo` for the initial 300-event simulation and `_load_json_cached` keyed by `st_mtime_ns` for ML/robustness reports), added public caps (`MAX_SIM_EVENTS=3000`, `MAX_COST_CMP_EVENTS=600`, `ROB_CUSTOM_EVENTS=150`), added a read-only Cloud caption, and updated the bibliography expander label to **52 references**.
- **Guide & verification tests:** Created `docs/DEPLOY_CLOUD_ES.md` (exact `share.streamlit.io` steps, Python 3.12 via *Advanced settings*, `6.1 MB` repo / `263.8 KB` model assets budget), updated `docs/DEPLOY_WINDOWS_ES.md` and `README.md`, and added `tests/test_cloud_readiness.py` (4 tests, including CPU-only `weights_only=True` and `.pt2` parity checks). Suite: **`105 passed`**.

---

## Phase 18 — Block 7: Regenerate All 4 v2.0 Documentation PDFs & CUDA Quickstart Note (2026-12-29)

- **Updated PDF generators (`generate_documentation_pdfs.py`, `scripts/generate_pdf_proposal.py`, `scripts/generate_executive_report.py`):** Rebuilt all 4 PDFs directly in `docs/` using WinAnsi-safe formatting (zero garbled glyphs, zero emojis) and verified v2.0 numbers (6 geometries, Guan 2015, altitude `0-6,000 m`, `MuonResidualDNN` 20D + Ensemble + `LOGO` + `ROBUSTO` field shift + `.pt2` edge export, Tikhonov 2D inversion, verifiable cost comparator, Streamlit Cloud deploy, **52 verified references**).
- **Embedded diagram & layout check:** `docs/Guia_Completa_Fisica_Muografia.pdf` (`526 KB`) embeds `docs/arquitectura_ml_muontoy.png`; all 4 PDFs were visually inspected as rendered images (fixed column header wrapping in `Informe_Ejecutivo_Muografia_Lab.pdf`).
- **Quickstart & tests:** Added optional NVIDIA CUDA reinstall command in `README.md` Quickstart and created `tests/test_pdf_docs.py` (2 tests verifying headers, sizes, and clean regeneration). Suite: **`107 passed`**.
