# Orbitsim — 2D Central-Force Orbit Simulation

**Basic Physics Project 09: *Computational Planetary System***

[![Tests](https://github.com/moonhalo97/Orbitsim/actions/workflows/test.yml/badge.svg)](https://github.com/moonhalo97/Orbitsim/actions/workflows/test.yml)
![Python >= 3.11](https://img.shields.io/badge/python-%3E%3D3.11-blue)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

`orbitsim` is a Python (`>= 3.11`) package and CLI for simulating the 2D motion of a **test body** in the gravitational field of a single **central body** fixed at the origin, and quantitatively validating its numerical accuracy against **analytical benchmarks** of Kepler's equation, conservation of physical quantities, and Kepler's Laws I–III. All technical terminology follows [`GLOSSARY.md`](GLOSSARY.md).

---

## Physics & Numerical Model Overview

The equation of motion in SI units (`float64`) with position vector $\mathbf{r} = (x, y)$ relative to the **central body**:

$$\frac{\mathrm{d}^2\mathbf{r}}{\mathrm{d}t^2} = -GM\,\frac{\mathbf{r}}{\vert{}\mathbf{r}\vert{}^3}$$

Every **run** starts at an **apsis** on the positive $x$-axis, $\mathbf{r}(0) = (r_0, 0)$, with perpendicular initial velocity $\mathbf{v}(0) = (0, k \, v_{\text{circ}})$, where $v_{\text{circ}} = \sqrt{GM / r_0}$ and $k = v_0 / v_{\text{circ}}$ is the **velocity ratio**:
- $k = 1$: **circular orbit** ($e = 0$)
- $k < \sqrt{2}$ ($k \neq 1$): **elliptical orbit** ($0 < e < 1$, $\varepsilon < 0$)
- $k = \sqrt{2}$: **parabolic trajectory** (exact **escape threshold**, $e = 1$, $\varepsilon = 0$)
- $k > \sqrt{2}$: **hyperbolic trajectory** ($e > 1$, $\varepsilon > 0$)

The conserved quantities monitored throughout a **run** are **specific mechanical energy** $\varepsilon = v^2/2 - GM/r$ and **specific angular momentum** $h = x v_y - y v_x$.

### Standard Scenarios (`src/orbitsim/constants.py`)

| Scenario ID | Central & Test Body | Gravitational Parameter (`GM`) | Initial Distance (`r₀`) | Central Body Radius | Reference Period (`T_ref`) |
|---|---|---|---|---|---|
| `sun_earth` | Sun–Earth | `1.32712440018 × 10²⁰ m³ s⁻²` (IAU 2015) | `1 AU` (`1.495978707 × 10¹¹ m`) | `6.957 × 10⁸ m` | `≈ 365.26 days` |
| `earth_leo` | Earth–LEO satellite | `3.986004418 × 10¹⁴ m³ s⁻²` (IERS/WGS84) | `R⊕ + 400 km` (`6.7781 × 10⁶ m`) | `6.3781 × 10⁶ m` | `≈ 92.6 minutes` |

### Fixed-Time-Step Integrators (`src/orbitsim/integrators.py`)

All **integrators** use a fixed **time step** $\Delta t = T_{\text{ref}} / N$, where $N$ is **steps per period**:

| Integrator ID | Name | Theoretical Order | Symplectic | Conserves `h` Exactly (up to *round-off*)? | Role |
|---|---|---:|---|---|---|
| `euler` | Explicit Euler | 1 | No | No | Non-symplectic 1st-order baseline |
| `euler_cromer` | Euler–Cromer | 1 | Yes | Yes | Symplectic 1st-order baseline |
| `verlet` | Velocity Verlet | 2 | Yes | Yes | **Default integrator** ([ADR 0002](docs/adr/0002-velocity-verlet-langkah-tetap.md)) |
| `rk4` | Classical 4th-order Runge–Kutta | 4 | No | No | Non-symplectic high-order baseline |

---

## Pipeline Flow ([ADR 0003](docs/adr/0003-pipeline-simulasi-data-grafik.md))

Simulation, analysis, and visualization generation are strictly separated so that every number in the IMRAD report, scientific poster, and demo video can be traced back to the **raw data** and the generating code commit:

```mermaid
flowchart LR
    YAML["experiments/*.yaml"] --> RUN["orbitsim run"]
    RUN --> RAW["data/runs/<br/>(trajectory.csv %.17g,<br/>meta.json, *__searches.json)"]
    RAW --> ANALYZE["orbitsim analyze"]
    ANALYZE --> DERIVED["data/derived/<br/>(F1.csv–F10.csv,<br/>summary.json, summary.md)"]
    DERIVED --> PLOT["orbitsim plot [--poster]"]
    PLOT --> FIG["figures/<br/>(vector *.pdf & 300 dpi *.png)"]
    RAW --> ANIM["orbitsim animate"]
    ANIM --> CLIPS["animations/<br/>(gallery, euler_vs_verlet)"]
    RAW --> PKG["orbitsim package"]
    PKG --> ZIP["dataset.zip<br/>(GitHub Release archive)"]
```

- `orbitsim plot` reads **only** the **derived data** CSV files in `data/derived/`, never running simulations in memory.
- The `data/runs/` directory is not stored in Git ([ADR 0006](docs/adr/0006-data-mentah-di-release-bukan-git.md)); all **raw data** is packaged into `dataset.zip` via `orbitsim package` and can be regenerated identically via `orbitsim all`.

---

## Installation & Quick Start

### Prerequisites
- **Python `>= 3.11`** (tested in CI on Python `3.11` and `3.12`).
- **Optional — `ffmpeg`**: required if you want to export animation clips in `.mp4` format (H.264 `yuv420p`).

### 1. Local Installation

```bash
git clone [https://github.com/moonhalo97/Orbitsim.git](https://github.com/moonhalo97/Orbitsim.git)
cd Orbitsim

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Once installed, the CLI can be invoked directly with `orbitsim ...` or `python -m orbitsim ...`.

### 2. Running a Single Experiment

Example of running the **elliptical orbit** convergence test (`E3c`) through to figure `F9` (report and poster modes):

```bash
orbitsim run experiments/e3c.yaml
orbitsim analyze e3c
orbitsim plot F9
orbitsim plot F9 --poster
```

Generated files:
- **Raw data**: `data/runs/e3c__sun_earth__k1.2__<integrator>__N<N>/{trajectory.csv,meta.json}`
- **Derived data**: `data/derived/F9.csv`
- **Figures**: `figures/F9.pdf`, `figures/F9.png`, `figures/F9_poster.pdf`, `figures/F9_poster.png`

### 3. Full Reproduction from Scratch

The following single command runs all **experiments** `E1a`–`E3d`, generates all **derived data** along with `summary.json` and `summary.md`, renders `F1`–`F10` (report and `--poster` modes), renders both animation clips (`gallery` and `euler_vs_verlet`), packages `dataset.zip`, and verifies that no artifacts are missing or empty:

```bash
orbitsim all
```

### Notes on `ffmpeg` Usage

- The `animate` and `all` subcommands use the default option `--format auto`: if the `ffmpeg` binary is available on `PATH`, clips are rendered to `.mp4` (`libx264`, `yuv420p`); if `ffmpeg` is not found, the program automatically falls back to `.gif` (via Pillow).
- Installing `ffmpeg` (optional):
  - Ubuntu / Debian: `sudo apt-get update && sudo apt-get install -y ffmpeg`
  - macOS (Homebrew): `brew install ffmpeg`
- To force GIF output without `ffmpeg`, add `--format gif`.

### Running in Google Colab

The Google Colab environment already includes Python `>= 3.11` and `ffmpeg`. Run the following cell:

```python
!git clone [https://github.com/moonhalo97/Orbitsim.git](https://github.com/moonhalo97/Orbitsim.git)
%cd Orbitsim
!pip install -q -e .

# Quick single-experiment example (or replace with `!orbitsim all` for full reproduction)
!orbitsim run experiments/e1a.yaml
!orbitsim analyze e1a
!orbitsim plot F1
!orbitsim animate gallery --frames 150

from IPython.display import Image, display
display(Image("figures/F1.png"))
```

If running `!orbitsim all` in Colab, the `dataset.zip` archive can be downloaded via `from google.colab import files; files.download("dataset.zip")`.

---

## CLI Subcommand Reference

All subcommands and options below are verified from [`src/orbitsim/__main__.py`](src/orbitsim/__main__.py).

### `orbitsim run`
Runs a single YAML **experiment** configuration file and writes **raw data** to `<data-dir>/runs/`.

```bash
orbitsim run <config> [--data-dir DATA_DIR]
```
- `config`: Path to the YAML configuration file (e.g., `experiments/e3c.yaml`).
- `--data-dir`: Root data directory (default: `data`).

### `orbitsim analyze`
Analyzes **raw data** in `<data-dir>/runs/` to produce **derived data** CSV files and summaries in `<data-dir>/derived/`.

```bash
orbitsim analyze <experiment> [--data-dir DATA_DIR]
```
- `experiment`: **Experiment** ID (`e1a`, `e1b`, `e2a`, `e2b`, `e2c`, `e2d`, `e3a`, `e3b`, `e3c`, `e3d`), `summary`, or `all`.
- `--data-dir`: Root data directory (default: `data`).

### `orbitsim plot`
Generates vector PDF and 300 dpi PNG figures purely from **derived data** CSVs.

```bash
orbitsim plot <figure> [--poster] [--derived-dir DERIVED_DIR] [--figures-dir FIGURES_DIR]
```
- `figure`: Figure ID (`F1`..`F10`) or `all`.
- `--poster`: Enable the poster style variant (`<ID>_poster.pdf` and `<ID>_poster.png`) with larger font sizes and thicker lines.
- `--derived-dir`: Directory of **derived data** CSV files (default: `data/derived`).
- `--figures-dir`: Output directory for PDF and PNG figures (default: `figures`).

### `orbitsim animate`
Renders orbital trajectory animation clips from `E1a` / `E1b` **raw data**.

```bash
orbitsim animate <clip> [--frames FRAMES] [--fps FPS] [--format {auto,mp4,gif}] [--animations-dir ANIMATIONS_DIR] [--data-dir DATA_DIR]
```
- `clip`: Name of the clip to render (`gallery`, `euler_vs_verlet`, or `all`).
- `--frames`: Number of frames per clip, integer `>= 2` (default: `300`).
- `--fps`: Frames per second (default: `30`).
- `--format`: Animation file format: `auto` (MP4 if `ffmpeg` is available, otherwise GIF), `mp4`, or `gif` (default: `auto`).
- `--animations-dir`: Output directory for animation clips (default: `animations`).
- `--data-dir`: Root data directory (default: `data`).

### `orbitsim package`
Validates and packages all **raw data** in `<data-dir>/runs/` into a zip archive ready to upload to GitHub Release.

```bash
orbitsim package [--data-dir DATA_DIR] [-o OUTPUT | --output OUTPUT]
```
- `--data-dir`: Root data directory (default: `data`).
- `-o`, `--output`: Output zip archive file path (default: `dataset.zip`).

### `orbitsim all`
Runs a full reproduction from scratch sequentially: `run` (all `*.yaml`) → `analyze all` → `plot all` (report & `--poster` modes) → `animate all` → `package` → artifact integrity verification.

```bash
orbitsim all [--experiments-dir EXPERIMENTS_DIR] [--data-dir DATA_DIR] [--figures-dir FIGURES_DIR] [-o OUTPUT | --output OUTPUT] [--frames FRAMES] [--fps FPS] [--format {auto,mp4,gif}] [--animations-dir ANIMATIONS_DIR]
```
- `--experiments-dir`: Directory of YAML **experiment** configurations (default: `experiments`).
- `--data-dir`: Root data directory (default: `data`).
- `--figures-dir`: Output directory for figures (default: `figures`).
- `-o`, `--output`: Path for the **raw data** zip archive (default: `dataset.zip`).
- `--frames` (`300`), `--fps` (`30`), `--format` (`auto`), `--animations-dir` (`animations`): Animation clip rendering options.

---

## Map of Experiments, Figures, and Animation Clips

### 1. Experiment Map (`experiments/e1a.yaml` – `experiments/e3d.yaml`)

| ID | Config File | Investigation Goal | Scenario & Key Parameters | Derived Data / Clips |
|---|---|---|---|---|
| `E1a` | [`experiments/e1a.yaml`](experiments/e1a.yaml) | Trajectory type gallery (**circular orbit**, **elliptical orbit**, **parabolic trajectory**, **hyperbolic trajectory**, and LEO **impact**) | `sun_earth` (`k ∈ {0.7, 1.0, 1.2}` `3 T_orbit`; `k ∈ {√2, 1.6}` until `escaped`) & `earth_leo` (`k ∈ {1.0, 0.95}` `3 T_orbit`; `k = 1.5` until `escaped`), `verlet`, `N = 2000` | `F1.csv`, `gallery` clip |
| `E1b` | [`experiments/e1b.yaml`](experiments/e1b.yaml) | Visual comparison of four **integrators** at a coarse **time step** | `sun_earth`, `k = 1.2`, `N = 100`, `10 T_orbit`, `euler`, `euler_cromer`, `verlet`, `rk4` | `F2.csv`, `euler_vs_verlet` clip |
| `E2a` | [`experiments/e2a.yaml`](experiments/e2a.yaml) | Conservation of `ε` and `h` and long-term position error | `sun_earth`, `k = 1.2`, `N = 200`, `100 T_orbit`, 4 **integrators** | `F3.csv`, `F10.csv` |
| `E2b` | [`experiments/e2b.yaml`](experiments/e2b.yaml) | Validation of Kepler's First Law (conic-shape **residual** `Δr(θ)/p` and **osculating elements**) | `sun_earth` (`k ∈ {0.5, 0.7, 0.9, 1.0, 1.1, 1.2, 1.3}`) & `earth_leo` (`k = 1.0`), `verlet`, `N = 2000`, `3 T_orbit` | `F4.csv` |
| `E2c` | [`experiments/e2c.yaml`](experiments/e2c.yaml) | Validation of Kepler's Second Law (**areal velocity** `dA/dt` with `output_stride = 1` & 12 sectors `T_orbit/12`) | `sun_earth`, `k = 1.2`, `N = 2000`, `1 T_orbit`, 4 **integrators** | `F5.csv` |
| `E2d` | [`experiments/e2d.yaml`](experiments/e2d.yaml) | Validation of Kepler's Third Law (`log T_orbit` vs `log a` regression & `GM` measurement) | `sun_earth` (`k ∈ {0.5..1.3}`, 7 values) & `earth_leo` (`k ∈ {1.0..1.3}`, 4 values), `verlet`, `N ∈ {2000, 4000}`, `5 T_orbit` | `F6.csv` |
| `E3a` | [`experiments/e3a.yaml`](experiments/e3a.yaml) | Variation across 10 values of **velocity ratio** `k` (theory vs numerical for `e`, `1/a`, `r_p`, `r_a`, `T_orbit`, `ε`) | `sun_earth`, `k ∈ {0.5, 0.7, 0.9, 1.0, 1.1, 1.2, 1.3, √2, 1.5, 1.8}`, `verlet`, `N = 2000` | `F7.csv` |
| `E3b` | [`experiments/e3b.yaml`](experiments/e3b.yaml) | Numerical search for `k_circ` (*golden-section*) and **measured escape threshold** `k*` (*bisection* vs `N` & vs `r_max`) | `sun_earth`, `verlet`; `e3b_1` (`k ∈ [0.9, 1.1]`, `N ∈ {250..2000}`), `e3b_2` (`r_max = 50 r₀`, `N ∈ {250..2000}`), `e3b_3` (`N = 1000`, `r_max ∈ {10..200} r₀`) | `F8.csv` (from `e3b__searches.json`) |
| `E3c` | [`experiments/e3c.yaml`](experiments/e3c.yaml) | **Global error** convergence test against **time step** on an **elliptical orbit** | `sun_earth`, `k = 1.2`, `1 T_orbit`, 4 **integrators**, `N ∈ {25, 50, 100, 200, 400, 800, 1600, 3200, 6400}` | `F9.csv` |
| `E3d` | [`experiments/e3d.yaml`](experiments/e3d.yaml) | **Global error** convergence test against **time step** on a **hyperbolic trajectory** | `sun_earth`, `k = 1.6`, `2 T_ref`, 4 **integrators**, `N ∈ {25, 50, 100, 200, 400, 800, 1600, 3200, 6400}` | `F9.csv` |

In addition to `F1.csv`–`F10.csv`, running `orbitsim analyze summary` (or `orbitsim analyze all`) generates `data/derived/summary.json` and `data/derived/summary.md` containing a summary of the **observed order** `p ± σ_p`, Kepler's Third Law slope and measured `GM`, search results for `k_circ` and `k*`, as well as the maximum values of `|δε|` and `|δh|`.

### 2. Figure Map (`F1` – `F10`)

Each figure is exported in two formats: vector PDF and `300 dpi` PNG. The `--poster` flag is supported by the CLI across all `F1`–`F10` (producing `<ID>_poster.pdf` and `<ID>_poster.png`), with six primary figures curated for the scientific poster layout in [`docs/PRD.md`](docs/PRD.md).

| ID | CSV Source (`Experiment`) | Visualization Content | Report Mode (`figures/`) | `--poster` Mode (`figures/`) | Featured in PRD Poster |
|---|---|---|---|---|---|
| `F1` | `F1.csv` (`E1a`) | Trajectory type gallery for `sun_earth` (AU, 1:1 aspect) + `earth_leo` panel (km, Earth circle & **impact** marker) | `F1.pdf`, `F1.png` | `F1_poster.pdf`, `F1_poster.png` | Yes |
| `F2` | `F2.csv` (`E1b`) | Trajectory comparison of 4 **integrators** at `N = 100` against the **analytical benchmark** | `F2.pdf`, `F2.png` | `F2_poster.pdf`, `F2_poster.png` | — |
| `F3` | `F3.csv` (`E2a`) | Time series of relative errors `\|δε(t)\|` and `\|δh(t)\|` over `100 T_orbit` (logarithmic scale) | `F3.pdf`, `F3.png` | `F3_poster.pdf`, `F3_poster.png` | Yes |
| `F4` | `F4.csv` (`E2b`) | Kepler's First Law validation: conic-shape **residual** `Δr(θ)/p` on bound orbits | `F4.pdf`, `F4.png` | `F4_poster.pdf`, `F4_poster.png` | — |
| `F5` | `F5.csv` (`E2c`) | Kepler's Second Law validation: 12 equal-time sectors `T_orbit/12` + **areal velocity** `dA/dt` curve | `F5.pdf`, `F5.png` | `F5_poster.pdf`, `F5_poster.png` | Yes |
| `F6` | `F6.csv` (`E2d`) | Kepler's Third Law validation: `log T_orbit` vs `log a` regression for `sun_earth` and `earth_leo` | `F6.pdf`, `F6.png` | `F6_poster.pdf`, `F6_poster.png` | Yes |
| `F7` | `F7.csv` (`E3a`) | Analytical curves vs numerical points against **velocity ratio** `k` with **residual** panel | `F7.pdf`, `F7.png` | `F7_poster.pdf`, `F7_poster.png` | Yes |
| `F8` | `F8.csv` (`E3b`) | Convergence of `k_circ` search and separation of criterion bias vs numerical error in the **measured escape threshold** `k*` | `F8.pdf`, `F8.png` | `F8_poster.pdf`, `F8_poster.png` | — |
| `F9` | `F9.csv` (`E3c`, `E3d`) | Log-log convergence of **global error** `e_glob` vs `Δt` + reference slope lines of order 1, 2, and 4 | `F9.pdf`, `F9.png` | `F9_poster.pdf`, `F9_poster.png` | Yes |
| `F10` | `F10.csv` (`E2a`) | Growth of normalized position error `\|r_num(t) − r_ana(t)\| / \|a\|` over time per **integrator** | `F10.pdf`, `F10.png` | `F10_poster.pdf`, `F10_poster.png` | — |

### 3. Animation Clip Map (`animations/`)

| Clip Name | Raw Data Source | Animation Content | Default Output (`300` frames, `30` fps) |
|---|---|---|---|
| `gallery` | `data/runs/` from `E1a` (`sun_earth`, `verlet`, `N = 2000`) | Five simultaneous trajectories (`k ∈ {0.7, 1.0, 1.2, √2, 1.6}`) with orbital trails, time counter, and live `ε` readout | `animations/gallery.mp4` (or `.gif` without `ffmpeg`) |
| `euler_vs_verlet` | `data/runs/` from `E1b` (`sun_earth`, `k = 1.2`, `N = 100`) | Side-by-side panels on the same scale: expanding `euler` spiral due to numerical energy gain vs stable `verlet` **elliptical orbit** | `animations/euler_vs_verlet.mp4` (or `.gif` without `ffmpeg`) |

---

## Directory Structure & Documentation Index

```text
Orbitsim/
├── .github/workflows/
│   └── test.yml                  # GitHub Actions CI ("Tests" workflow, Python 3.11 & 3.12)
├── docs/
│   ├── README.md                 # Navigation index for documentation in docs/
│   ├── PRD.md                    # Product, physics, experiment, and deliverable specifications
│   ├── adr/                      # Architecture Decision Records (0001–0006)
│   ├── calibration-e2b.md        # Calibration notes for E2b target criteria (Kepler I)
│   ├── calibration-e3a.md        # Calibration notes for E3a target criteria (k variation)
│   └── calibration-e3c-e3d.md    # Calibration notes for E3c & E3d convergence tests
├── experiments/
│   └── e1a.yaml .. e3d.yaml      # 10 declarative experiment configurations
├── src/orbitsim/
│   ├── __init__.py               # orbitsim package version
│   ├── __main__.py               # CLI entrypoint (run, analyze, plot, animate, package, all)
│   ├── constants.py              # SI constants (IAU/IERS/WGS84) & sun_earth, earth_leo scenarios
│   ├── physics.py                # Gravitational acceleration, ε, h, and osculating elements
│   ├── initial_conditions.py     # k <-> v0 mapping, trajectory classification, analytical quantities
│   ├── integrators.py            # euler, euler_cromer, verlet, rk4 integrators
│   ├── simulate.py               # Integration loop & stopping-condition detection
│   ├── kepler.py                 # Time-based Kepler's equation solver r_ana(t) & conic r(θ)
│   ├── io.py                     # Raw data I/O (CSV %.17g, meta.json) & dataset.zip packaging
│   ├── experiment.py             # YAML executor & golden-section / bisection searches (E3b)
│   ├── analysis.py               # Validation metrics, regressions, F1–F10 CSVs, & summary
│   ├── plotting.py               # Okabe–Ito visual style & F1–F10 figure generator
│   └── animate.py                # gallery & euler_vs_verlet animation clip generator (MP4/GIF)
├── tests/
│   └── test_*.py                 # Unit and integration test suites per module + CLI
├── GLOSSARY.md                   # Project standard terminology glossary
├── LICENSE                       # Apache 2.0 License
├── pyproject.toml                # Package metadata, dependencies, pytest, mypy, & ruff config
└── README.md                     # This document
```

Directories generated when the pipeline runs (`data/runs/`, `animations/`, `dataset.zip` are excluded in `.gitignore`):
- `data/runs/`: **raw data** per **run** (`trajectory.csv`, `meta.json`) and `e3b__searches.json` search results.
- `data/derived/`: **derived data** (`F1.csv`–`F10.csv`, `summary.json`, `summary.md`).
- `figures/`: `.pdf` and `.png` figures (report and `--poster` modes).
- `animations/`: `.mp4` or `.gif` animation clips.
- `dataset.zip`: release-ready archive of all **raw data**.

### Documentation Index

- **`docs/` Folder Index**: [`docs/README.md`](docs/README.md)
- **Core Specification & Glossary**:
  - [`docs/PRD.md`](docs/PRD.md) — `orbitsim` *Product Requirements Document*
  - [`GLOSSARY.md`](GLOSSARY.md) — Standard glossary of physical system, initial condition, numerical, and validation terms
- **Architecture Decision Records (`docs/adr/`)**:
  - [`docs/adr/0001-benda-pusat-tetap-tanpa-n-body.md`](docs/adr/0001-benda-pusat-tetap-tanpa-n-body.md) — Fixed **central body**; no N-body
  - [`docs/adr/0002-velocity-verlet-langkah-tetap.md`](docs/adr/0002-velocity-verlet-langkah-tetap.md) — Velocity Verlet as default **integrator** with fixed **time step**
  - [`docs/adr/0003-pipeline-simulasi-data-grafik.md`](docs/adr/0003-pipeline-simulasi-data-grafik.md) — Separated pipeline: simulation → **raw data** → **derived data** → figures
  - [`docs/adr/0004-kondisi-awal-apsis-rasio-k.md`](docs/adr/0004-kondisi-awal-apsis-rasio-k.md) — Initial conditions at **apsis** parameterized by **velocity ratio** `k`
  - [`docs/adr/0005-tolok-ukur-kepler-berbasis-waktu.md`](docs/adr/0005-tolok-ukur-kepler-berbasis-waktu.md) — Time-based **analytical benchmark** from Kepler's equation without `scipy`
  - [`docs/adr/0006-data-mentah-di-release-bukan-git.md`](docs/adr/0006-data-mentah-di-release-bukan-git.md) — **Raw data** archived in GitHub Release (`dataset.zip`), not in Git
- **Calibration Notes**:
  - [`docs/calibration-e2b.md`](docs/calibration-e2b.md) — Calibration of `E2b` target criteria (Kepler's First Law & **apsis** precession at `k = 0.5`)
  - [`docs/calibration-e3a.md`](docs/calibration-e3a.md) — Calibration of `E3a` target criteria (variation of 10 `k` values & boundary-condition normalization)
  - [`docs/calibration-e3c-e3d.md`](docs/calibration-e3c-e3d.md) — Calibration of `E3c` & `E3d` convergence tests (**observed order** `p` & regression-point filtering)

---

## Development & Verification

Install the package along with testing, static type-checking, and linting tools:

```bash
pip install -e ".[dev]" ruff mypy types-PyYAML
```

Run checks before opening a *pull request*:

```bash
# 1. Unit & integration test suite (configured in pyproject.toml & .github/workflows/test.yml)
pytest -q

# 2. Code style & lint check (target Python 3.11, max line length 100)
ruff check src tests

# 3. Strict static type check (strict = true in pyproject.toml)
mypy src tests
```

---

## License

Distributed under the **Apache License 2.0**. See the [`LICENSE`](LICENSE) file for full terms.
