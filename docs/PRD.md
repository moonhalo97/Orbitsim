# PRD: Simulasi Orbit Gaya Sentral (`orbitsim`)

> **Status**: terkunci, 2026-12-10 · **Pemilik**: moonhalo97 (individu) · **Tenggat**: 2026-12-24
> Istilah ditulis **tebal** sesuai [GLOSSARY.md](../GLOSSARY.md). Alasan keputusan penting ada di [docs/adr/](adr/).

## 1. Tujuan dan pernyataan masalah

Membangun program Python yang menyimulasikan gerak **benda uji** di sekitar **benda pusat**, mengekspor **data mentah** yang dapat dilacak, dan menghasilkan grafik validasi terhadap **tolok ukur analitik**. Program ini menjadi sumber semua angka, grafik, dan klip untuk laporan IMRAD, poster ilmiah, dan video demo 3–5 menit.

Tantangan inti: menemukan kondisi awal untuk **orbit lingkaran**, **orbit elips**, dan **lintasan lepas**, lalu membuktikan secara kuantitatif seberapa baik simulasi mereproduksi fisikanya.

Prioritas (mengikuti rubrik, 60% pada konsep, model, dan analisis galat): **akurasi fisika > keterlacakan data > kualitas grafik validasi > antarmuka**.

## 2. Ruang lingkup

**Termasuk**
- Satu **benda uji** dalam medan **benda pusat** yang diam, gerak 2D dalam bidang orbit ([ADR 0001](adr/0001-benda-pusat-tetap-tanpa-n-body.md)).
- Dua **skenario**: Matahari–Bumi dan Bumi–satelit LEO.
- Empat **integrator** dengan **langkah waktu** tetap ([ADR 0002](adr/0002-velocity-verlet-langkah-tetap.md)).
- Tiga investigasi wajib (E1–E3, §7), grafik F1–F10, tabel ringkasan, dan dua klip animasi.

**Tidak termasuk** (keputusan sadar)
- Multi-benda / N-body; dua benda yang sama-sama bergerak cukup dibahas di laporan (GM → G(M+m)).
- Gerak 3D, gangguan (J2, hambatan atmosfer), relativitas.
- Variasi sudut kecepatan awal yang tidak tegak lurus ([ADR 0004](adr/0004-kondisi-awal-apsis-rasio-k.md)).
- Integrator adaptif, `scipy`, `pandas`, `numba`, GUI, notebook sebagai antarmuka utama ([ADR 0003](adr/0003-pipeline-simulasi-data-grafik.md)).

## 3. Model fisika dan matematis

Persamaan gerak (SI, posisi r = (x, y) relatif terhadap **benda pusat**):

$$\ddot{\mathbf r} = -\,GM\,\frac{\mathbf r}{|\mathbf r|^3}$$

Besaran kekal:
- **Energi mekanik spesifik**: ε = v²/2 − GM/r
- **Momentum sudut spesifik**: h = x·v_y − y·v_x

Elemen orbit dari keadaan (dipakai juga sebagai **elemen oskulasi**): a = −GM/(2ε), e = √(1 + 2εh²/(GM)²), p = h²/GM.

Konstanta (`constants.py`):

| Besaran | Nilai | Sumber |
|---|---|---|
| GM☉ | 1,32712440018 × 10²⁰ m³ s⁻² | IAU 2015 |
| GM⊕ | 3,986004418 × 10¹⁴ m³ s⁻² | IERS / WGS84 |
| AU | 1,495978707 × 10¹¹ m | IAU 2012 |
| R☉ (nominal) | 6,957 × 10⁸ m | IAU 2015 B3 |
| R⊕ (nominal, ekuator) | 6,3781 × 10⁶ m | IAU 2015 B3 |

Skenario:

| Skenario | GM | r₀ | R_pusat | T_acuan |
|---|---|---|---|---|
| `sun_earth` | GM☉ | 1 AU | R☉ | ≈ 365,26 hari |
| `earth_leo` | GM⊕ | R⊕ + 400 km | R⊕ | ≈ 92,6 menit |

Perhitungan internal selalu dalam SI dengan `float64`. Satuan turunan (AU, km, hari, menit) hanya dipakai pada label grafik.

## 4. Kondisi awal

Setiap **run** dimulai di r(0) = (r₀, 0) dan v(0) = (0, k·v_lingkar), dengan v_lingkar = √(GM/r₀). Geraknya berlawanan arah jarum jam. Konfigurasi boleh memberi `k` atau `v0` (m/s); metadata selalu mencatat keduanya.

Hasil analitik dari k:

| Besaran | Rumus |
|---|---|
| ε₀ | (k²/2 − 1) · GM/r₀ |
| h₀ | k · √(GM r₀) |
| e | \|k² − 1\| |
| p | k² r₀ |
| a | r₀ / (2 − k²)  (negatif untuk hiperbola) |
| perisentrum / aposentrum | k < 1: r_p = r₀k²/(2−k²), r_a = r₀ · k ≥ 1: r_p = r₀, r_a = r₀k²/(2−k²) (untuk k < √2) |
| T_orbit | 2π√(a³/GM) (hanya orbit terikat) |
| T_acuan | 2π√(r₀³/GM) |

Klasifikasi: |k − 1| < 10⁻¹² → **orbit lingkaran**; |k² − 2| < 10⁻¹² → **lintasan parabola**; k < √2 → **orbit elips**; k > √2 → **lintasan hiperbola**.

Fakta turunan yang dipakai di desain eksperimen:
- LEO: perisentrum < R⊕ untuk k < 0,985, sehingga run berhenti karena **tumbukan**.
- Matahari–Bumi: **tumbukan** hanya terjadi untuk k < 0,096.

## 5. Integrator

Signature seragam: `step(x, v, dt, accel) -> (x_new, v_new)`. Orde yang tercantum adalah orde galat global.

| Nama (`id`) | Skema | Orde | Simplektik | Mengekalkan h tepat? |
|---|---|---|---|---|
| Euler eksplisit (`euler`) | x' = x + vΔt; v' = v + a(x)Δt | 1 | tidak | tidak |
| Euler–Cromer (`euler_cromer`) | v' = v + a(x)Δt; x' = x + v'Δt | 1 | ya | **ya** |
| Velocity Verlet (`verlet`, **bawaan**) | v½ = v + a(x)Δt/2; x' = x + v½Δt; v' = v½ + a(x')Δt/2 | 2 | ya | **ya** |
| RK4 (`rk4`) | Runge–Kutta klasik orde 4 pada (x, v) | 4 | tidak | tidak |

"Mengekalkan h tepat" berarti hingga round-off, karena setiap kenaikan kecepatan sejajar r dan setiap kenaikan posisi sejajar kecepatan yang dipakai. Turunannya ditulis di bagian Metode laporan. Ini prediksi yang diuji di E2a dan E2c.

**Langkah waktu**: Δt = T_acuan / N, dengan N = **langkah per periode**. Metadata mencatat Δt (s) dan N.

### Kondisi berhenti

Run berhenti pada kondisi pertama yang terpenuhi. Kode alasannya dicatat sebagai `termination_reason`.

| Kode | Kondisi | Dipakai di |
|---|---|---|
| `t_end` | t ≥ t_akhir | semua |
| `escaped` | r > r_maks (bawaan 50 r₀) | semua |
| `collision` | r < R_pusat | semua |
| `apocenter_reached` | v_r berubah dari + ke − sebelum r > r_maks | hanya E3b (deteksi dini orbit terikat) |

## 6. Tolok ukur analitik dan metrik galat

### 6.1 Posisi analitik r_ana(t) (`kepler.py`, [ADR 0005](adr/0005-tolok-ukur-kepler-berbasis-waktu.md))

- **Elips/lingkaran** (k < √2): n = √(GM/a³). Perisentrum berada di +x jika k ≥ 1 (ω = 0, M = n t), dan di −x jika k < 1 (ω = π, M = π + n t). Selesaikan E − e sin E = M dengan Newton (tebakan awal E = M, atau π jika e > 0,8; toleransi 10⁻¹⁴). Lalu ξ = a(cos E − e), η = a√(1−e²) sin E, dan (x, y) = (ξ, η) diputar sebesar ω.
- **Hiperbola** (k > √2): n = √(GM/|a|³), e sinh H − H = n t (Newton), ξ = |a|(e − cosh H), η = |a|√(e²−1) sinh H.
- **Parabola** (k = √2, p = 2r₀): persamaan Barker t = ½√(p³/GM)(D + D³/3) dengan D = tan(ν/2), diselesaikan dalam bentuk tertutup (Cardano). Lalu x = p(1 − D²)/2, y = pD.

### 6.2 Metrik

| Metrik | Definisi |
|---|---|
| Galat energi relatif | δε(t) = (ε(t) − ε₀)/\|ε₀\|; untuk parabola (ε₀ = 0) dibagi GM/r₀ |
| Galat momentum sudut relatif | δh(t) = (h(t) − h₀)/h₀ |
| **Galat global** | e_glob = \|r_num(t_akhir) − r_ana(t_akhir)\| / \|a\| |
| Galat posisi vs waktu | \|r_num(t) − r_ana(t)\| / \|a\| |
| Residual Kepler I | Δr(θ)/p = [r − p/(1 + e cos(θ − ω))]/p |
| **Kecepatan sektor** | dA/dt ≈ ½\|x_i y_{i+1} − x_{i+1} y_i\| / Δt, dibandingkan dengan h₀/2 (butuh stride = 1) |
| T_orbit terukur | rata-rata selisih waktu perlintasan sumbu +x ke atas (y: − → +, x > 0), diinterpolasi linear |

### 6.3 Ketidakpastian

1. **Galat numerik**: **residual** terhadap **tolok ukur analitik**.
2. **Besaran terukur** (T, e, k_lingkar, k\*): u = \|q(N) − q(2N)\| (estimasi gaya Richardson).
3. **Hasil regresi** (p, kemiringan Kepler III, GM terukur): galat baku dari kovarians `numpy.polyfit(..., cov=True)`.
4. **Konstanta**: ketidakpastian relatif GM ~10⁻¹⁰, disebutkan dan diabaikan.

**Orde teramati p**: kemiringan regresi log₁₀ e_glob terhadap log₁₀ Δt. Titik **dikeluarkan otomatis** bila e_glob > 10⁻¹ (non-asimtotik/divergen, atau run berhenti lebih awal) atau e_glob < 10⁻¹¹ (**lantai round-off**). Minimal 3 titik tersisa; bila kurang, laporkan "tidak cukup". Titik yang dikeluarkan tetap digambar dengan penanda berbeda.

## 7. Eksperimen dan kriteria penerimaan

Semua eksperimen didefinisikan di `experiments/<id>.yaml`. Integrator bawaannya `verlet`. Kriteria bertanda *target* dikalibrasi pada hari ke-5. Bila target tidak tercapai, telusuri penyebabnya dan dokumentasikan; jangan diam-diam menaikkan N.

### Investigasi 1: algoritma numerik dan visualisasi lintasan

| ID | Parameter | Kriteria penerimaan |
|---|---|---|
| **E1a** galeri jenis lintasan | `sun_earth`, N = 2000, k ∈ {0,7; 1,0; 1,2; √2; 1,6}; terikat: 3 T_orbit, lepas: sampai `escaped`. Ditambah `earth_leo`: k = 1,0 (3 T_orbit), k = 1,5 (lepas), k = 0,95 (tumbukan) | Jenis lintasan numerik cocok dengan klasifikasi analitik (parabola ditandai sensitif). Orbit terikat: \|r(T_orbit) − r(0)\|/r₀ < 10⁻³. LEO k = 0,95 berakhir `collision` |
| **E1b** integrator secara visual | `sun_earth`, k = 1,2, N = 100, 10 T_orbit, 4 integrator | Euler: δε akhir > 0 dan > 10× maks \|δε\| Verlet; Verlet/Euler–Cromer tertutup (berpresesi); RK4 menyerupai analitik |

### Investigasi 2: kekekalan dan Hukum Kepler

| ID | Parameter | Kriteria penerimaan |
|---|---|---|
| **E2a** ε dan h jangka panjang | `sun_earth`, k = 1,2, N = 200, 100 T_orbit, 4 integrator | Verlet dan Euler–Cromer: maks \|δh\| < 10⁻¹². Verlet: maks \|δε\| pada 10 T_orbit terakhir ≤ 2× maks pada 10 T_orbit pertama (tanpa drift sekuler). RK4: kemiringan regresi \|δε\|(t) > 0 (drift). Euler boleh berakhir `escaped`; kurvanya dihentikan dan diberi anotasi "lepas pada t = …" sebagai temuan |
| **E2b** Kepler I | data E1a (terikat) + E3a | *Target*: maks \|Δr/p\| < 10⁻³; e dan a oskulasi rata-rata dalam 10⁻³ relatif dari nilai analitik |
| **E2c** Kepler II | `sun_earth`, k = 1,2, N = 2000, 1 T_orbit, stride = 1, 4 integrator | Verlet dan Euler–Cromer: \|dA/dt − h₀/2\|/(h₀/2) < 10⁻¹². Poster: 12 juring dengan selang T_orbit/12 diarsir, luasnya dicantumkan |
| **E2d** Kepler III | Terikat dari sapuan: `sun_earth` k ∈ {0,5; 0,7; 0,9; 1,0; 1,1; 1,2; 1,3}; `earth_leo` k ∈ {1,0; 1,1; 1,2; 1,3}; masing-masing 5 T_orbit, N = 2000 dan 4000 (untuk u) | Regresi log T = s·log a + b per skenario: \|s − 1,5\| < 10⁻³ dan 1,5 berada dalam ±3σ_s. GM terukur (regresi dengan s = 1,5 tetap): GM = 4π²/10^{2b}, σ_GM/GM = 2 ln10 · σ_b, relatif terhadap acuan < 10⁻⁴ |

### Investigasi 3: pengaruh v₀ dan Δt

| ID | Parameter | Kriteria penerimaan |
|---|---|---|
| **E3a** sapuan k (10 variasi) | `sun_earth`, N = 2000, k ∈ {0,5; 0,7; 0,9; 1,0; 1,1; 1,2; 1,3; √2; 1,5; 1,8}; terikat 3 T_orbit, lepas sampai `escaped` | Grafik teori vs simulasi untuk e, 1/a, r_p, r_a, T_orbit, dan ε terhadap k, dengan panel residual. *Target*: residual relatif < 10⁻³ (kecuali terdokumentasi untuk e besar). ε berganti tanda di k = √2 |
| **E3b-1** mencari orbit lingkaran | `sun_earth`, golden-section pada k ∈ [0,9; 1,1], fungsi objektif (r_maks,run − r_min,run)/r₀ selama 2 T_acuan, toleransi 10⁻⁸; N ∈ {250, 500, 1000, 2000} | \|k_lingkar − 1\| < 10⁻⁴ pada N = 2000 dan mengecil seiring N bertambah |
| **E3b-2** ambang lepas terukur vs N | `sun_earth`, r_maks = 50 r₀, bisection k ∈ [1,3; 1,5], toleransi 10⁻⁷, N ∈ {250, 500, 1000, 2000}, t_akhir = 1,2 × ½T_orbit pada ambang | \|k\*_num − k\*_ana(r_maks)\| < 10⁻⁴ pada N = 2000 dan mengecil seiring N; dengan k\*_ana(r_maks) = √(2 r_maks/(r_maks + r₀)) (= 1,40028 untuk 50 r₀) |
| **E3b-3** ambang lepas terukur vs r_maks | N = 1000, r_maks ∈ {10, 20, 50, 100, 200} r₀ | k\*_num mengikuti kurva k\*_ana(r_maks) dan mendekati √2. Laporan memisahkan **bias kriteria** (k\*_ana − √2) dari **galat numerik** (k\*_num − k\*_ana) |
| **E3c** konvergensi orbit elips | `sun_earth`, k = 1,2, N ∈ {25, 50, 100, 200, 400, 800, 1600, 3200, 6400}, 4 integrator, tepat 1 T_orbit | Orde teramati p dalam ±0,15 dari {1, 1, 2, 4} |
| **E3d** konvergensi lintasan hiperbola | `sun_earth`, k = 1,6, N seperti E3c, t_akhir = 2 T_acuan | Sama dengan E3c |

## 8. Grafik

Satu berkas gaya matplotlib dengan warna tetap per integrator. Ekspor `figures/<id>.pdf` (vektor) + `.png` (300 dpi); varian `--poster` memakai font lebih besar. Label dalam bahasa Indonesia, lengkap dengan satuan. Setiap grafik membaca **hanya** dari `data/derived/<id>.csv`.

| ID | Isi | Sumber | Laporan | Poster |
|---|---|---|---|---|
| F1 | Galeri jenis lintasan (AU, aspek 1:1) + panel LEO (km, lingkaran Bumi) | E1a | ✓ | ✓ |
| F2 | Lintasan 4 integrator, N kasar | E1b | ✓ | |
| F3 | \|δε(t)\| dan \|δh(t)\|, sumbu y logaritmik | E2a | ✓ | ✓ |
| F4 | Kepler I: residual r(θ) | E2b | ✓ | |
| F5 | Kepler II: juring + dA/dt(t) | E2c | ✓ | ✓ |
| F6 | Kepler III: log T vs log a, dua skenario, garis regresi | E2d | ✓ | ✓ |
| F7 | Teori (garis) vs simulasi (titik) terhadap k + panel residual | E3a | ✓ | ✓ |
| F8 | Pencarian k_lingkar dan ambang lepas terukur (vs N dan vs r_maks) | E3b | ✓ | |
| F9 | Konvergensi log-log + garis acuan kemiringan 1/2/4 | E3c, E3d | ✓ | ✓ |
| F10 | Galat posisi vs waktu per integrator | E2a | ✓ | |

Tabel ringkasan: `data/derived/summary.json` + `summary.md` (p ± σ per integrator, s dan GM terukur, k_lingkar, k\* vs N dan r_maks, maks \|δε\|, maks \|δh\|), siap disalin ke bagian Hasil.

## 9. Skema data ([ADR 0003](adr/0003-pipeline-simulasi-data-grafik.md), [ADR 0006](adr/0006-data-mentah-di-release-bukan-git.md))

```
data/runs/<run_id>/trajectory.csv   # data mentah: t,x,y,vx,vy (SI, format %.17g)
data/runs/<run_id>/meta.json        # keterangan run
data/derived/<figure_id>.csv        # data turunan per grafik
data/derived/summary.json|md
```

- `run_id` deterministik: `<experiment>__<scenario>__k<k>__<integrator>__N<N>`.
- Format `%.17g` **wajib**: tanpa itu, klaim δh < 10⁻¹² tidak bisa diverifikasi dari data mentah.
- `output_stride` dipilih otomatis supaya ≤ ~5000 baris per run, kecuali eksperimen yang mensyaratkan stride = 1 (E2c). Baris terakhir selalu ditulis.
- `meta.json` memuat: `experiment, scenario, GM, r0, R_central, k, v0, integrator, N, dt_s, t_end_s, r_max, n_steps, output_stride, termination_reason, t_stop_s, analytic{eps0, h0, e, a, p, T_orbit, T_ref, orbit_class}, git_commit, git_dirty, created_at, orbitsim_version`.
- `data/runs/` masuk `.gitignore`. Dataset final dikemas `dataset.zip` untuk GitHub Release dan berkas pengumpulan.

## 10. Struktur modul dan CLI

```
pyproject.toml            # Python ≥ 3.11; numpy, matplotlib, pyyaml; [dev]: pytest
src/orbitsim/
  constants.py            # konstanta + definisi skenario
  physics.py              # percepatan, ε, h, elemen oskulasi
  initial_conditions.py   # k ↔ v0, klasifikasi, besaran analitik
  integrators.py          # euler, euler_cromer, verlet, rk4
  simulate.py             # loop + kondisi berhenti
  kepler.py               # r_ana(t), r(θ)
  io.py                   # trajectory.csv & meta.json
  experiment.py           # YAML → daftar run; pencarian (golden-section, bisection)
  analysis.py             # metrik, regresi, summary
  plotting.py             # F1–F10 dari data/derived
  animate.py              # klip MP4/GIF
  __main__.py             # CLI
experiments/*.yaml
data/{runs,derived}/  figures/  notebooks/  tests/  docs/{adr,PRD.md}
.github/workflows/test.yml   # pytest setiap push (tes cepat saja)
```

CLI:

```
python -m orbitsim run experiments/e3c.yaml      # jalankan run → data/runs
python -m orbitsim analyze e3c                   # data/runs → data/derived
python -m orbitsim plot F9 [--poster] | all      # data/derived → figures
python -m orbitsim animate gallery | euler_vs_verlet
python -m orbitsim all                           # reproduksi penuh dari nol
python -m orbitsim package                       # dataset.zip
```

Contoh konfigurasi:

```yaml
id: e3c
description: Konvergensi galat global terhadap Δt, orbit elips
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: [25, 50, 100, 200, 400, 800, 1600, 3200, 6400]
t_end: {orbits: 1}        # atau {ref_periods: 2} / {seconds: ...}
r_max_factor: 50
```

Anggaran kinerja: `python -m orbitsim all` < 15 menit di laptop biasa. Loop simulasi memakai skalar `float` (bukan array numpy kecil) bila perlu demi kecepatan.

## 11. Strategi pengujian

Kode inti ditulis test-first (`kepler`, `integrators`, `initial_conditions`).

| Modul | Tes |
|---|---|
| `initial_conditions` | Tabel k → (jenis lintasan, e, a, r_p, r_a); konversi k ↔ v₀ bolak-balik |
| `kepler` | Nilai uji persamaan Kepler; r_ana(t) mengekalkan ε dan h (< 10⁻¹²); r_ana(T_orbit) = r₀; kontinuitas di sekitar e → 1; arah putar berlawanan jarum jam |
| `integrators` | Orde teramati dalam ±0,15 dari teori (E3c versi mini, N ≤ 800); Verlet dan Euler–Cromer mengekalkan h < 10⁻¹² |
| `simulate` | Tiap `termination_reason` terpicu dengan benar, termasuk tumbukan LEO k = 0,95 |
| `io` | Tulis → baca ulang identik bit-demi-bit |
| `analysis` | Aturan pengecualian titik regresi; interpolasi perlintasan untuk T terukur |

## 12. Rencana kerja 2 minggu

| Hari | Target |
|---|---|
| 1–2 | `constants`, `initial_conditions`, `integrators`, `kepler` + tes |
| 3–4 | `simulate`, `io`, `experiment`, CLI `run`, CI |
| 5–7 | `analysis`, F1–F10, summary; kalibrasi kriteria *target* |
| 8 | Animasi + rekam video |
| 9–12 | Laporan IMRAD + poster |
| 13–14 | Penyangga dan revisi; `dataset.zip` + GitHub Release |

**Urutan pengorbanan bila terlambat**: E3d → varian poster → klip animasi (ii) → elemen oskulasi di E2b.

## 13. Keterkaitan dengan luaran

**Laporan IMRAD**
- *Pendahuluan*: hukum Newton, gravitasi, Kepler.
- *Metode*: §3–§6 (persamaan, kondisi awal, integrator, turunan kekekalan h, tolok ukur, metrik, ketidakpastian).
- *Hasil*: F1–F10 + `summary.md`.
- *Diskusi*: simplektik vs orde tinggi, galat fase, bias kriteria lepas vs galat numerik, sensitivitas parabola, Euler yang mengubah jenis lintasan.
- *Lampiran*: tautan `dataset.zip` + commit.

**Poster**: F1, F3, F5, F6, F7, F9 (varian `--poster`) + tabel orde p.

**Video 3–5 menit** (panduan, tidak mengikat):

| Waktu | Isi |
|---|---|
| 0:00 | Masalah dan persamaan |
| 0:40 | Kondisi awal dan k, animasi galeri |
| 1:30 | Euler vs Verlet, animasi berdampingan |
| 2:15 | Kekekalan dan Kepler (F3, F5, F6) |
| 3:00 | Konvergensi dan ambang lepas (F8, F9) |
| 3:45 | Kesimpulan |

Animasi: satu fungsi generik (titik + jejak, penghitung waktu, ε langsung), klip (i) galeri E1a dan (ii) Euler vs Verlet E1b, ekspor MP4 (ffmpeg) dengan cadangan GIF.
