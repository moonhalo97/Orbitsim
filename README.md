# Orbitsim — Simulasi Orbit Gaya Sentral 2D

**Proyek 09 Fisika Dasar: *Computational Planetary System***

[![Tests](https://github.com/moonhalo97/Orbitsim/actions/workflows/test.yml/badge.svg)](https://github.com/moonhalo97/Orbitsim/actions/workflows/test.yml)
![Python >= 3.11](https://img.shields.io/badge/python-%3E%3D3.11-blue)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

`orbitsim` adalah paket dan CLI Python (`>= 3.11`) untuk menyimulasikan gerak 2D sebuah **benda uji** dalam medan gravitasi satu **benda pusat** yang diam di titik asal, lalu memvalidasi ketelitian numeriknya secara kuantitatif terhadap **tolok ukur analitik** persamaan Kepler, kekekalan besaran fisis, dan Hukum Kepler I–III. Seluruh peristilahan teknis mengikuti [`GLOSSARY.md`](GLOSSARY.md).

---

## Ringkasan Model Fisika & Numerik

Persamaan gerak dalam satuan SI (`float64`) dengan vektor posisi $\mathbf{r} = (x, y)$ relatif terhadap **benda pusat**:

$$\frac{\mathrm{d}^2\mathbf{r}}{\mathrm{d}t^2} = -GM\,\frac{\mathbf{r}}{|\mathbf{r}|^3}$$

Setiap **run** dimulai di **apsis** pada sumbu-$x$ positif, $\mathbf{r}(0) = (r_0, 0)$, dengan kecepatan awal tegak lurus $\mathbf{v}(0) = (0, k \, v_{\text{lingkar}})$, di mana $v_{\text{lingkar}} = \sqrt{GM / r_0}$ dan $k = v_0 / v_{\text{lingkar}}$ adalah **rasio kecepatan**:
- $k = 1$: **orbit lingkaran** ($e = 0$)
- $k < \sqrt{2}$ ($k \neq 1$): **orbit elips** ($0 < e < 1$, $\varepsilon < 0$)
- $k = \sqrt{2}$: **lintasan parabola** (**ambang lepas** tepat, $e = 1$, $\varepsilon = 0$)
- $k > \sqrt{2}$: **lintasan hiperbola** ($e > 1$, $\varepsilon > 0$)

Besaran kekal yang dipantau sepanjang **run** adalah **energi mekanik spesifik** $\varepsilon = v^2/2 - GM/r$ dan **momentum sudut spesifik** $h = x v_y - y v_x$.

### Skenario Baku (`src/orbitsim/constants.py`)

| ID Skenario | Benda Pusat & Uji | Parameter Gravitasi (`GM`) | Jarak Awal (`r₀`) | Jari-Jari Benda Pusat | Periode Acuan (`T_acuan`) |
|---|---|---|---|---|---|
| `sun_earth` | Matahari–Bumi | `1,32712440018 × 10²⁰ m³ s⁻²` (IAU 2015) | `1 AU` (`1,495978707 × 10¹¹ m`) | `6,957 × 10⁸ m` | `≈ 365,26 hari` |
| `earth_leo` | Bumi–satelit LEO | `3,986004418 × 10¹⁴ m³ s⁻²` (IERS/WGS84) | `R⊕ + 400 km` (`6,7781 × 10⁶ m`) | `6,3781 × 10⁶ m` | `≈ 92,6 menit` |

### Integrator Langkah Waktu Tetap (`src/orbitsim/integrators.py`)

Seluruh **integrator** memakai **langkah waktu** tetap $\Delta t = T_{\text{acuan}} / N$ dengan $N$ adalah **langkah per periode**:

| ID Integrator | Nama | Orde Teoretis | Simplektik | Mengekalkan `h` Tepat (hingga *round-off*)? | Peran |
|---|---|---:|---|---|---|
| `euler` | Euler eksplisit | 1 | Tidak | Tidak | Pembanding orde 1 non-simplektik |
| `euler_cromer` | Euler–Cromer | 1 | Ya | Ya | Pembanding orde 1 simplektik |
| `verlet` | Velocity Verlet | 2 | Ya | Ya | **Integrator bawaan** ([ADR 0002](docs/adr/0002-velocity-verlet-langkah-tetap.md)) |
| `rk4` | Runge–Kutta klasik orde 4 | 4 | Tidak | Tidak | Pembanding orde tinggi non-simplektik |

---

## Alur Pipeline ([ADR 0003](docs/adr/0003-pipeline-simulasi-data-grafik.md))

Simulasi, analisis, dan pembuatan visualisasi dipisahkan secara ketat agar setiap angka pada laporan IMRAD, poster ilmiah, dan video demo dapat dilacak kembali ke **data mentah** serta commit kode pembangkitnya:

```mermaid
flowchart LR
    YAML["experiments/*.yaml"] --> RUN["orbitsim run"]
    RUN --> RAW["data/runs/<br/>(trajectory.csv %.17g,<br/>meta.json, *__searches.json)"]
    RAW --> ANALYZE["orbitsim analyze"]
    ANALYZE --> DERIVED["data/derived/<br/>(F1.csv–F10.csv,<br/>summary.json, summary.md)"]
    DERIVED --> PLOT["orbitsim plot [--poster]"]
    PLOT --> FIG["figures/<br/>(*.pdf vektor & *.png 300 dpi)"]
    RAW --> ANIM["orbitsim animate"]
    ANIM --> CLIPS["animations/<br/>(gallery, euler_vs_verlet)"]
    RAW --> PKG["orbitsim package"]
    PKG --> ZIP["dataset.zip<br/>(arsip GitHub Release)"]
```

- `orbitsim plot` membaca **hanya** berkas CSV **data turunan** di `data/derived/`, tidak pernah menjalankan simulasi di memori.
- Direktori `data/runs/` tidak disimpan di Git ([ADR 0006](docs/adr/0006-data-mentah-di-release-bukan-git.md)); seluruh **data mentah** dikemas menjadi `dataset.zip` melalui `orbitsim package` dan dapat diregenerasi identik melalui `orbitsim all`.

---

## Instalasi & Quick Start

### Prasyarat
- **Python `>= 3.11`** (diuji di CI pada Python `3.11` dan `3.12`).
- **Opsional — `ffmpeg`**: diperlukan apabila ingin mengekspor klip animasi dalam format `.mp4` (H.264 `yuv420p`).

### 1. Instalasi Lokal

```bash
git clone https://github.com/moonhalo97/Orbitsim.git
cd Orbitsim

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Setelah terpasang, CLI dapat dipanggil langsung dengan `orbitsim ...` maupun `python -m orbitsim ...`.

### 2. Menjalankan Satu Eksperimen

Contoh menjalankan uji konvergensi **orbit elips** (`E3c`) hingga menjadi grafik `F9` (mode laporan dan poster):

```bash
orbitsim run experiments/e3c.yaml
orbitsim analyze e3c
orbitsim plot F9
orbitsim plot F9 --poster
```

Berkas yang dihasilkan:
- **Data mentah**: `data/runs/e3c__sun_earth__k1.2__<integrator>__N<N>/{trajectory.csv,meta.json}`
- **Data turunan**: `data/derived/F9.csv`
- **Grafik**: `figures/F9.pdf`, `figures/F9.png`, `figures/F9_poster.pdf`, `figures/F9_poster.png`

### 3. Reproduksi Penuh dari Nol

Satu perintah berikut menjalankan seluruh **eksperimen** `E1a`–`E3d`, menghasilkan seluruh **data turunan** beserta `summary.json` dan `summary.md`, merender `F1`–`F10` (mode laporan dan `--poster`), merender kedua klip animasi (`gallery` dan `euler_vs_verlet`), mengemas `dataset.zip`, serta memverifikasi tidak ada artefak yang hilang atau kosong:

```bash
orbitsim all
```

### Catatan Penggunaan `ffmpeg`

- Subperintah `animate` dan `all` memakai opsi bawaan `--format auto`: apabila biner `ffmpeg` tersedia di `PATH`, klip dirender ke `.mp4` (`libx264`, `yuv420p`); apabila `ffmpeg` tidak ditemukan, program otomatis beralih ke cadangan `.gif` (melalui Pillow).
- Pemasangan `ffmpeg` (opsional):
  - Ubuntu / Debian: `sudo apt-get update && sudo apt-get install -y ffmpeg`
  - macOS (Homebrew): `brew install ffmpeg`
- Untuk memaksa keluaran GIF tanpa `ffmpeg`, tambahkan `--format gif`.

### Menjalankan di Google Colab

Lingkungan Google Colab sudah menyertakan Python `>= 3.11` dan `ffmpeg`. Jalankan sel berikut:

```python
!git clone https://github.com/moonhalo97/Orbitsim.git
%cd Orbitsim
!pip install -q -e .

# Contoh satu eksperimen cepat (atau ganti dengan `!orbitsim all` untuk reproduksi penuh)
!orbitsim run experiments/e1a.yaml
!orbitsim analyze e1a
!orbitsim plot F1
!orbitsim animate gallery --frames 150

from IPython.display import Image, display
display(Image("figures/F1.png"))
```

Jika menjalankan `!orbitsim all` di Colab, arsip `dataset.zip` dapat diunduh melalui `from google.colab import files; files.download("dataset.zip")`.

---

## Referensi Subperintah CLI

Seluruh subperintah dan opsi di bawah diverifikasi dari [`src/orbitsim/__main__.py`](src/orbitsim/__main__.py).

### `orbitsim run`
Menjalankan satu berkas konfigurasi **eksperimen** YAML dan menulis **data mentah** ke `<data-dir>/runs/`.

```bash
orbitsim run <config> [--data-dir DATA_DIR]
```
- `config`: Path menuju berkas konfigurasi YAML (mis. `experiments/e3c.yaml`).
- `--data-dir`: Direktori akar data (bawaan: `data`).

### `orbitsim analyze`
Menganalisis **data mentah** di `<data-dir>/runs/` untuk menghasilkan berkas CSV **data turunan** serta ringkasan di `<data-dir>/derived/`.

```bash
orbitsim analyze <experiment> [--data-dir DATA_DIR]
```
- `experiment`: ID **eksperimen** (`e1a`, `e1b`, `e2a`, `e2b`, `e2c`, `e2d`, `e3a`, `e3b`, `e3c`, `e3d`), `summary`, atau `all`.
- `--data-dir`: Direktori akar data (bawaan: `data`).

### `orbitsim plot`
Menghasilkan grafik PDF vektor dan PNG 300 dpi murni dari **data turunan** CSV.

```bash
orbitsim plot <figure> [--poster] [--derived-dir DERIVED_DIR] [--figures-dir FIGURES_DIR]
```
- `figure`: ID grafik (`F1`..`F10`) atau `all`.
- `--poster`: Aktifkan varian gaya poster (`<ID>_poster.pdf` dan `<ID>_poster.png`) dengan ukuran huruf dan ketebalan garis lebih besar.
- `--derived-dir`: Direktori berkas CSV **data turunan** (bawaan: `data/derived`).
- `--figures-dir`: Direktori keluaran grafik PDF dan PNG (bawaan: `figures`).

### `orbitsim animate`
Merender klip animasi lintasan orbit dari **data mentah** `E1a` / `E1b`.

```bash
orbitsim animate <clip> [--frames FRAMES] [--fps FPS] [--format {auto,mp4,gif}] [--animations-dir ANIMATIONS_DIR] [--data-dir DATA_DIR]
```
- `clip`: Nama klip yang dirender (`gallery`, `euler_vs_verlet`, atau `all`).
- `--frames`: Jumlah frame per klip, bilangan bulat `>= 2` (bawaan: `300`).
- `--fps`: Frame per detik (bawaan: `30`).
- `--format`: Format berkas animasi: `auto` (MP4 bila `ffmpeg` tersedia, selain itu GIF), `mp4`, atau `gif` (bawaan: `auto`).
- `--animations-dir`: Direktori keluaran klip animasi (bawaan: `animations`).
- `--data-dir`: Direktori akar data (bawaan: `data`).

### `orbitsim package`
Memvalidasi dan mengemas seluruh **data mentah** di `<data-dir>/runs/` menjadi arsip zip siap unggah ke GitHub Release.

```bash
orbitsim package [--data-dir DATA_DIR] [-o OUTPUT | --output OUTPUT]
```
- `--data-dir`: Direktori akar data (bawaan: `data`).
- `-o`, `--output`: Path berkas arsip zip keluaran (bawaan: `dataset.zip`).

### `orbitsim all`
Menjalankan reproduksi penuh dari nol secara berurutan: `run` (seluruh `*.yaml`) → `analyze all` → `plot all` (mode laporan & `--poster`) → `animate all` → `package` → verifikasi keutuhan artefak.

```bash
orbitsim all [--experiments-dir EXPERIMENTS_DIR] [--data-dir DATA_DIR] [--figures-dir FIGURES_DIR] [-o OUTPUT | --output OUTPUT] [--frames FRAMES] [--fps FPS] [--format {auto,mp4,gif}] [--animations-dir ANIMATIONS_DIR]
```
- `--experiments-dir`: Direktori konfigurasi **eksperimen** YAML (bawaan: `experiments`).
- `--data-dir`: Direktori akar data (bawaan: `data`).
- `--figures-dir`: Direktori keluaran grafik (bawaan: `figures`).
- `-o`, `--output`: Path arsip zip **data mentah** (bawaan: `dataset.zip`).
- `--frames` (`300`), `--fps` (`30`), `--format` (`auto`), `--animations-dir` (`animations`): Opsi render klip animasi.

---

## Peta Eksperimen, Grafik, dan Klip Animasi

### 1. Peta Eksperimen (`experiments/e1a.yaml` – `experiments/e3d.yaml`)

| ID | Berkas Konfigurasi | Tujuan Investigasi | Skenario & Parameter Utama | Data Turunan / Klip |
|---|---|---|---|---|
| `E1a` | [`experiments/e1a.yaml`](experiments/e1a.yaml) | Galeri jenis lintasan (**orbit lingkaran**, **orbit elips**, **lintasan parabola**, **lintasan hiperbola**, dan **tumbukan** LEO) | `sun_earth` (`k ∈ {0,7; 1,0; 1,2}` `3 T_orbit`; `k ∈ {√2; 1,6}` hingga `escaped`) & `earth_leo` (`k ∈ {1,0; 0,95}` `3 T_orbit`; `k = 1,5` hingga `escaped`), `verlet`, `N = 2000` | `F1.csv`, klip `gallery` |
| `E1b` | [`experiments/e1b.yaml`](experiments/e1b.yaml) | Perbandingan visual empat **integrator** pada **langkah waktu** kasar | `sun_earth`, `k = 1,2`, `N = 100`, `10 T_orbit`, `euler`, `euler_cromer`, `verlet`, `rk4` | `F2.csv`, klip `euler_vs_verlet` |
| `E2a` | [`experiments/e2a.yaml`](experiments/e2a.yaml) | Kekekalan `ε` dan `h` serta galat posisi jangka panjang | `sun_earth`, `k = 1,2`, `N = 200`, `100 T_orbit`, 4 **integrator** | `F3.csv`, `F10.csv` |
| `E2b` | [`experiments/e2b.yaml`](experiments/e2b.yaml) | Validasi Hukum Kepler I (**residual** bentuk konik `Δr(θ)/p` dan **elemen oskulasi**) | `sun_earth` (`k ∈ {0,5; 0,7; 0,9; 1,0; 1,1; 1,2; 1,3}`) & `earth_leo` (`k = 1,0`), `verlet`, `N = 2000`, `3 T_orbit` | `F4.csv` |
| `E2c` | [`experiments/e2c.yaml`](experiments/e2c.yaml) | Validasi Hukum Kepler II (**kecepatan sektor** `dA/dt` dengan `output_stride = 1` & 12 juring `T_orbit/12`) | `sun_earth`, `k = 1,2`, `N = 2000`, `1 T_orbit`, 4 **integrator** | `F5.csv` |
| `E2d` | [`experiments/e2d.yaml`](experiments/e2d.yaml) | Validasi Hukum Kepler III (regresi `log T_orbit` terhadap `log a` & pengukuran `GM`) | `sun_earth` (`k ∈ {0,5..1,3}`, 7 nilai) & `earth_leo` (`k ∈ {1,0..1,3}`, 4 nilai), `verlet`, `N ∈ {2000, 4000}`, `5 T_orbit` | `F6.csv` |
| `E3a` | [`experiments/e3a.yaml`](experiments/e3a.yaml) | Variasi 10 nilai **rasio kecepatan** `k` (teori vs numerik untuk `e`, `1/a`, `r_p`, `r_a`, `T_orbit`, `ε`) | `sun_earth`, `k ∈ {0,5; 0,7; 0,9; 1,0; 1,1; 1,2; 1,3; √2; 1,5; 1,8}`, `verlet`, `N = 2000` | `F7.csv` |
| `E3b` | [`experiments/e3b.yaml`](experiments/e3b.yaml) | Pencarian numerik `k_lingkar` (*golden-section*) dan **ambang lepas terukur** `k*` (*bisection* vs `N` & vs `r_maks`) | `sun_earth`, `verlet`; `e3b_1` (`k ∈ [0,9; 1,1]`, `N ∈ {250..2000}`), `e3b_2` (`r_maks = 50 r₀`, `N ∈ {250..2000}`), `e3b_3` (`N = 1000`, `r_maks ∈ {10..200} r₀`) | `F8.csv` (dari `e3b__searches.json`) |
| `E3c` | [`experiments/e3c.yaml`](experiments/e3c.yaml) | Uji konvergensi **galat global** terhadap **langkah waktu** pada **orbit elips** | `sun_earth`, `k = 1,2`, `1 T_orbit`, 4 **integrator**, `N ∈ {25, 50, 100, 200, 400, 800, 1600, 3200, 6400}` | `F9.csv` |
| `E3d` | [`experiments/e3d.yaml`](experiments/e3d.yaml) | Uji konvergensi **galat global** terhadap **langkah waktu** pada **lintasan hiperbola** | `sun_earth`, `k = 1,6`, `2 T_acuan`, 4 **integrator**, `N ∈ {25, 50, 100, 200, 400, 800, 1600, 3200, 6400}` | `F9.csv` |

Selain `F1.csv`–`F10.csv`, perintah `orbitsim analyze summary` (atau `orbitsim analyze all`) menghasilkan `data/derived/summary.json` dan `data/derived/summary.md` berisi rangkuman **orde teramati** `p ± σ_p`, kemiringan Kepler III dan `GM` terukur, hasil pencarian `k_lingkar` dan `k*`, serta nilai maksimum `|δε|` dan `|δh|`.

### 2. Peta Grafik (`F1` – `F10`)

Setiap grafik diekspor dalam dua format: PDF vektor dan PNG `300 dpi`. Flag `--poster` didukung oleh CLI pada seluruh `F1`–`F10` (menghasilkan `<ID>_poster.pdf` dan `<ID>_poster.png`), dengan enam grafik utama yang dikurasi untuk tata letak poster ilmiah di [`docs/PRD.md`](docs/PRD.md).

| ID | Sumber CSV (`Eksperimen`) | Isi Visualisasi | Mode Laporan (`figures/`) | Mode `--poster` (`figures/`) | Utama di Poster PRD |
|---|---|---|---|---|---|
| `F1` | `F1.csv` (`E1a`) | Galeri jenis lintasan `sun_earth` (AU, aspek 1:1) + panel `earth_leo` (km, lingkaran Bumi & penanda **tumbukan**) | `F1.pdf`, `F1.png` | `F1_poster.pdf`, `F1_poster.png` | Ya |
| `F2` | `F2.csv` (`E1b`) | Perbandingan lintasan 4 **integrator** pada `N = 100` terhadap **tolok ukur analitik** | `F2.pdf`, `F2.png` | `F2_poster.pdf`, `F2_poster.png` | — |
| `F3` | `F3.csv` (`E2a`) | Deret waktu galat relatif `\|δε(t)\|` dan `\|δh(t)\|` selama `100 T_orbit` (skala logaritmik) | `F3.pdf`, `F3.png` | `F3_poster.pdf`, `F3_poster.png` | Ya |
| `F4` | `F4.csv` (`E2b`) | Validasi Hukum Kepler I: **residual** bentuk konik `Δr(θ)/p` pada orbit terikat | `F4.pdf`, `F4.png` | `F4_poster.pdf`, `F4_poster.png` | — |
| `F5` | `F5.csv` (`E2c`) | Validasi Hukum Kepler II: 12 juring sama waktu `T_orbit/12` + kurva **kecepatan sektor** `dA/dt` | `F5.pdf`, `F5.png` | `F5_poster.pdf`, `F5_poster.png` | Ya |
| `F6` | `F6.csv` (`E2d`) | Validasi Hukum Kepler III: regresi `log T_orbit` vs `log a` pada `sun_earth` dan `earth_leo` | `F6.pdf`, `F6.png` | `F6_poster.pdf`, `F6_poster.png` | Ya |
| `F7` | `F7.csv` (`E3a`) | Kurva analitik vs titik numerik terhadap **rasio kecepatan** `k` beserta panel **residual** | `F7.pdf`, `F7.png` | `F7_poster.pdf`, `F7_poster.png` | Ya |
| `F8` | `F8.csv` (`E3b`) | Konvergensi pencarian `k_lingkar` dan pemisahan bias kriteria vs galat numerik pada **ambang lepas terukur** `k*` | `F8.pdf`, `F8.png` | `F8_poster.pdf`, `F8_poster.png` | — |
| `F9` | `F9.csv` (`E3c`, `E3d`) | Konvergensi log-log **galat global** `e_glob` vs `Δt` + garis acuan kemiringan orde 1, 2, dan 4 | `F9.pdf`, `F9.png` | `F9_poster.pdf`, `F9_poster.png` | Ya |
| `F10` | `F10.csv` (`E2a`) | Pertumbuhan galat posisi ternormalisasi `\|r_num(t) − r_ana(t)\| / \|a\|` terhadap waktu per **integrator** | `F10.pdf`, `F10.png` | `F10_poster.pdf`, `F10_poster.png` | — |

### 3. Peta Klip Animasi (`animations/`)

| Nama Klip | Sumber Data Mentah | Isi Animasi | Keluaran Bawaan (`300` frame, `30` fps) |
|---|---|---|---|
| `gallery` | `data/runs/` dari `E1a` (`sun_earth`, `verlet`, `N = 2000`) | Lima lintasan serentak (`k ∈ {0,7; 1,0; 1,2; √2; 1,6}`) dengan jejak orbit, penghitung waktu, dan nilai `ε` langsung | `animations/gallery.mp4` (atau `.gif` tanpa `ffmpeg`) |
| `euler_vs_verlet` | `data/runs/` dari `E1b` (`sun_earth`, `k = 1,2`, `N = 100`) | Panel berdampingan berskala sama: spiral `euler` yang terus membesar karena penambahan energi numerik vs **orbit elips** `verlet` yang stabil | `animations/euler_vs_verlet.mp4` (atau `.gif` tanpa `ffmpeg`) |

---

## Struktur Direktori & Indeks Dokumentasi

```text
Orbitsim/
├── .github/workflows/
│   └── test.yml                  # CI GitHub Actions (workflow "Tests", Python 3.11 & 3.12)
├── docs/
│   ├── README.md                 # Indeks navigasi dokumentasi di folder docs/
│   ├── PRD.md                    # Spesifikasi produk, fisika, eksperimen, dan luaran
│   ├── adr/                      # Architecture Decision Records (0001–0006)
│   ├── calibration-e2b.md        # Catatan kalibrasi kriteria target E2b (Kepler I)
│   ├── calibration-e3a.md        # Catatan kalibrasi kriteria target E3a (variasi k)
│   └── calibration-e3c-e3d.md    # Catatan kalibrasi uji konvergensi E3c & E3d
├── experiments/
│   └── e1a.yaml .. e3d.yaml      # 10 konfigurasi eksperimen deklaratif
├── src/orbitsim/
│   ├── __init__.py               # Versi paket orbitsim
│   ├── __main__.py               # Entrypoint CLI (run, analyze, plot, animate, package, all)
│   ├── constants.py              # Konstanta SI (IAU/IERS/WGS84) & skenario sun_earth, earth_leo
│   ├── physics.py                # Percepatan gravitasi, ε, h, dan elemen oskulasi
│   ├── initial_conditions.py     # Pemetaan k <-> v0, klasifikasi lintasan, besaran analitik
│   ├── integrators.py            # Integrator euler, euler_cromer, verlet, rk4
│   ├── simulate.py               # Loop integrasi & deteksi kondisi berhenti
│   ├── kepler.py                 # Solusi persamaan Kepler berbasis waktu r_ana(t) & konik r(θ)
│   ├── io.py                     # I/O data mentah (CSV %.17g, meta.json) & pengemasan dataset.zip
│   ├── experiment.py             # Eksekutor YAML & pencarian golden-section / bisection (E3b)
│   ├── analysis.py               # Perhitungan metrik validasi, regresi, F1–F10 CSV, & summary
│   ├── plotting.py               # Gaya visual Okabe–Ito & generator grafik F1–F10
│   └── animate.py                # Generator klip animasi gallery & euler_vs_verlet (MP4/GIF)
├── tests/
│   └── test_*.py                 # Rangkaian uji unit dan integrasi per modul + CLI
├── GLOSSARY.md                   # Kamus istilah baku proyek
├── LICENSE                       # Lisensi Apache 2.0
├── pyproject.toml                # Metadata paket, dependensi, konfigurasi pytest, mypy, & ruff
└── README.md                     # Dokumen ini
```

Direktori yang dibangkitkan saat pipeline dijalankan (`data/runs/`, `animations/`, `dataset.zip` dikecualikan di `.gitignore`):
- `data/runs/`: **data mentah** per **run** (`trajectory.csv`, `meta.json`) dan hasil pencarian `e3b__searches.json`.
- `data/derived/`: **data turunan** (`F1.csv`–`F10.csv`, `summary.json`, `summary.md`).
- `figures/`: grafik `.pdf` dan `.png` (mode laporan dan `--poster`).
- `animations/`: klip animasi `.mp4` atau `.gif`.
- `dataset.zip`: arsip seluruh **data mentah** siap rilis.

### Indeks Dokumentasi

- **Indeks Folder `docs/`**: [`docs/README.md`](docs/README.md)
- **Spesifikasi Utama & Kamus Istilah**:
  - [`docs/PRD.md`](docs/PRD.md) — *Product Requirements Document* `orbitsim`
  - [`GLOSSARY.md`](GLOSSARY.md) — Kamus istilah baku sistem fisis, kondisi awal, numerik, dan validasi
- **Architecture Decision Records (`docs/adr/`)**:
  - [`docs/adr/0001-benda-pusat-tetap-tanpa-n-body.md`](docs/adr/0001-benda-pusat-tetap-tanpa-n-body.md) — **Benda pusat** tetap; tanpa multi-benda
  - [`docs/adr/0002-velocity-verlet-langkah-tetap.md`](docs/adr/0002-velocity-verlet-langkah-tetap.md) — Velocity Verlet sebagai **integrator** bawaan dengan **langkah waktu** tetap
  - [`docs/adr/0003-pipeline-simulasi-data-grafik.md`](docs/adr/0003-pipeline-simulasi-data-grafik.md) — Pipeline terpisah: simulasi → **data mentah** → **data turunan** → grafik
  - [`docs/adr/0004-kondisi-awal-apsis-rasio-k.md`](docs/adr/0004-kondisi-awal-apsis-rasio-k.md) — Kondisi awal di **apsis** dengan parameter **rasio kecepatan** `k`
  - [`docs/adr/0005-tolok-ukur-kepler-berbasis-waktu.md`](docs/adr/0005-tolok-ukur-kepler-berbasis-waktu.md) — **Tolok ukur analitik** berbasis waktu dari persamaan Kepler tanpa `scipy`
  - [`docs/adr/0006-data-mentah-di-release-bukan-git.md`](docs/adr/0006-data-mentah-di-release-bukan-git.md) — **Data mentah** diarsipkan di GitHub Release (`dataset.zip`), bukan di Git
- **Catatan Kalibrasi**:
  - [`docs/calibration-e2b.md`](docs/calibration-e2b.md) — Kalibrasi kriteria target `E2b` (Hukum Kepler I & presesi **apsis** pada `k = 0,5`)
  - [`docs/calibration-e3a.md`](docs/calibration-e3a.md) — Kalibrasi kriteria target `E3a` (variasi 10 nilai `k` & normalisasi kondisi batas)
  - [`docs/calibration-e3c-e3d.md`](docs/calibration-e3c-e3d.md) — Kalibrasi uji konvergensi `E3c` & `E3d` (**orde teramati** `p` & penapisan titik regresi)

---

## Pengembangan & Verifikasi

Pasang paket beserta perkakas pengujian, pemeriksa tipe statis, dan *linter*:

```bash
pip install -e ".[dev]" ruff mypy types-PyYAML
```

Jalankan pemeriksaan sebelum membuka *pull request*:

```bash
# 1. Rangkaian uji unit & integrasi (konfigurasi di pyproject.toml & .github/workflows/test.yml)
pytest -q

# 2. Pemeriksaan gaya kode & lint (target Python 3.11, panjang baris maks. 100)
ruff check src tests

# 3. Pemeriksaan tipe statis ketat (strict = true di pyproject.toml)
mypy src tests
```

---

## Lisensi

Didistribusikan di bawah lisensi **Apache License 2.0**. Lihat berkas [`LICENSE`](LICENSE) untuk ketentuan lengkap.
