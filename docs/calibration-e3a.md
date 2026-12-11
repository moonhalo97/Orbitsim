# Kalibrasi Kriteria Target Investigasi 3a — E3a (Sapuan Rasio Kecepatan `k`)

> Dokumen kalibrasi hari ke-5 sesuai [PRD §7](PRD.md#L139) dan [PRD §7 E3a](PRD.md#L161). Seluruh istilah mengikuti [GLOSSARY.md](../GLOSSARY.md).

## Ringkasan hasil kalibrasi (`sun_earth`, `verlet`, `N = 2000`)

Data dievaluasi murni dari **data mentah** eksperimen `experiments/e3a.yaml` (`orbitsim analyze e3a` → `data/derived/F7.csv`):

| `k` | Kelas orbit | Terminasi | Galat rel. `e` | Galat rel. `1/a` | Galat rel. `r_p` | Galat rel. `r_a` | Galat rel. `T_orbit` | Galat rel. `ε` | Maks `|res_rel|` | Status target `< 10⁻³` |
|---|---|---|---|---|---|---|---|---|---|---|
| `0,5` | `elliptic` | `t_end` | `-1,740 × 10⁻⁵` | `+4,472 × 10⁻⁵` | `+4,725 × 10⁻⁴` | `0` | `+8,252 × 10⁻⁴` | `-4,472 × 10⁻⁵` | `8,252 × 10⁻⁴` | **Lolos** |
| `0,7` | `elliptic` | `t_end` | `-9,675 × 10⁻⁶` | `+6,802 × 10⁻⁶` | `+4,801 × 10⁻⁵` | `0` | `+5,696 × 10⁻⁵` | `-6,802 × 10⁻⁶` | `5,696 × 10⁻⁵` | **Lolos** |
| `0,9` | `elliptic` | `t_end` | `-1,492 × 10⁻⁵` | `+1,118 × 10⁻⁶` | `+8,558 × 10⁻⁶` | `0` | `+6,668 × 10⁻⁶` | `-1,118 × 10⁻⁶` | `1,492 × 10⁻⁵` | **Lolos** |
| `1,0` | `circular` | `t_end` | `3,141 × 10⁻⁶` (abs) | `-1,218 × 10⁻¹¹` | `0` | `+4,935 × 10⁻⁶` | `+3,290 × 10⁻⁶` | `+1,218 × 10⁻¹¹` | `4,935 × 10⁻⁶` | **Lolos** |
| `1,1` | `elliptic` | `t_end` | `+1,099 × 10⁻⁵` | `-1,014 × 10⁻⁶` | `0` | `+3,935 × 10⁻⁶` | `+2,899 × 10⁻⁶` | `+1,014 × 10⁻⁶` | `1,099 × 10⁻⁵` | **Lolos** |
| `1,2` | `elliptic` | `t_end` | `+5,184 × 10⁻⁶` | `-2,489 × 10⁻⁶` | `0` | `+4,496 × 10⁻⁶` | `+4,344 × 10⁻⁶` | `+2,489 × 10⁻⁶` | `5,184 × 10⁻⁶` | **Lolos** |
| `1,3` | `elliptic` | `t_end` | `+3,389 × 10⁻⁶` | `-6,159 × 10⁻⁶` | `0` | `+7,732 × 10⁻⁶` | `+9,515 × 10⁻⁶` | `+6,159 × 10⁻⁶` | `9,515 × 10⁻⁶` | **Lolos** |
| `√2` | `parabolic` | `escaped` | `+2,463 × 10⁻⁶` | `-2,463 × 10⁻⁶` | `0` | `—` | `—` | `+1,232 × 10⁻⁶` | `2,463 × 10⁻⁶` | **Lolos** (sensitif) |
| `1,5` | `hyperbolic` | `escaped` | `+2,067 × 10⁻⁶` | `-1,148 × 10⁻⁵` | `0` | `—` | `—` | `+1,148 × 10⁻⁵` | `1,148 × 10⁻⁵` | **Lolos** |
| `1,8` | `hyperbolic` | `escaped` | `+1,451 × 10⁻⁶` | `-3,624 × 10⁻⁶` | `0` | `—` | `—` | `+3,624 × 10⁻⁶` | `3,624 × 10⁻⁶` | **Lolos** |

Catatan normalisasi kasus batas:
- **Orbit lingkaran** (`k = 1,0`, `e = 0`): penyebut relatif nol sehingga galat `e` dievaluasi sebagai galat absolut `|⟨e_osk⟩ − 0| = 3,141 × 10⁻⁶ < 10⁻³`.
- **Lintasan parabola** (`k = √2`, `ε₀ = 0`, `1/a = 0`): **residual** `ε` dinormalisasi oleh `GM / r₀` (sesuai [PRD §6.2](PRD.md#L120)) dan `1/a` dinormalisasi oleh `1 / r₀`. Pada data simulasi, `ε_sim` berganti tanda tepat di `k = √2` (negatif untuk semua `k < √2`, positif untuk semua `k > √2`, dan `ε_sim/(GM/r₀) = +1,232 × 10⁻⁶` pada `k = √2`).

## Analisis fisik dan numerik terhadap variasi `e` tinggi (`k = 0,5`)

1. **Seluruh 10 variasi `k` lolos target `< 10⁻³` secara kuantitatif**: galat relatif terbesar terjadi pada `k = 0,5` (`e = 0,75`), yaitu `T_rel = +8,252 × 10⁻⁴` dan `r_p_rel = +4,725 × 10⁻⁴`, sementara seluruh `k ≥ 0,7` memiliki galat relatif `< 6 × 10⁻⁵`.
2. **Mengapa `k = 0,5` mendekati batas `10⁻³`?**
   - Sama seperti temuan kalibrasi [E2b](calibration-e2b.md), **jarak awal** `r₀` untuk `k < 1` adalah **aposentrum**, sehingga **perisentrum** menyusut menjadi `r_p = r₀/7 ≈ 0,1429 r₀`.
   - Karena **langkah waktu** `Δt = T_acuan / 2000` tetap, pencuplikan di sekitar **perisentrum** (`r_p_sim = min r`) dan galat fase Velocity Verlet (`T_sim` vs `T_orbit`) membesar seiring `r₀/r_p` membesar, menghasilkan margin tipis `8,252 × 10⁻⁴ < 10⁻³`.
   - Meskipun demikian, karena `e` dan `1/a` oskulasi masih akurat hingga orde `10⁻⁵` dan bentuk elips terjaga tanpa drift energi sekuler, seluruh metrik E3a pada `N = 2000` tetap memenuhi kriteria penerimaan PRD tanpa perlu mengubah resolusi.
3. **Sensitivitas parabola (`k = √2`)**: nilai `ε_sim/(GM/r₀) = +1,232 × 10⁻⁶` bernilai positif kecil akibat osilasi energi Hamiltonian termodifikasi Verlet di sekitar **perisentrum** `r₀`; nilai ini masih tiga orde di bawah `10⁻³` dan menegaskan sensitivitas batas parabola sesuai [GLOSSARY.md](../GLOSSARY.md).

## Keputusan kalibrasi

- **Nilai `N = 2000` dipertahankan apa adanya** sesuai [PRD §7](PRD.md#L139) dan konfigurasi `experiments/e3a.yaml`.
- Kriteria *target* residual relatif `< 10⁻³` dinyatakan **terpenuhi pada seluruh 10 variasi `k`**, dengan catatan khusus pada `k = 0,5` (`T_rel = 8,252 × 10⁻⁴`) akibat penyusutan **perisentrum** `r_p = r₀/7` dan status batas sensitif pada `k = √2`.
