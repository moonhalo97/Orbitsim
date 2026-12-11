# Kalibrasi Kriteria Target Investigasi 2 — E2b (Hukum Kepler I)

> Dokumen kalibrasi hari ke-5 sesuai [PRD §7](PRD.md#L139) dan [PRD §7 E2b](PRD.md#L153). Seluruh istilah mengikuti [GLOSSARY.md](../GLOSSARY.md).

## Ringkasan hasil kalibrasi (`verlet`, `N = 2000`, 3 `T_orbit`)

Data dievaluasi murni dari **data mentah** eksperimen `experiments/e2b.yaml` (`orbitsim analyze e2b` → `data/derived/F4.csv`):

| Skenario | `k` | `e` analitik | `r_p / r₀` | Maks `\|Δr(θ)/p\|` (`ω` tetap) | Maks `\|Δr(θ)/p\|` (`ω` oskulasi) | Galat `e` oskulasi rata-rata | Galat `a` oskulasi rata-rata | Presesi apsis `Δω` (3 `T_orbit`) | Status target `< 10⁻³` |
|---|---|---|---|---|---|---|---|---|---|
| `sun_earth` | `0,5` | `0,75` | `0,1429` | `1,051 × 10⁻²` | `2,686 × 10⁻⁴` | `1,740 × 10⁻⁵` (relatif) | `4,461 × 10⁻⁵` | `-3,392 × 10⁻³ rad` | **Oskulasi lolos; konik `ω` tetap melampaui** |
| `sun_earth` | `0,7` | `0,51` | `0,3245` | `3,758 × 10⁻⁴` | `3,157 × 10⁻⁵` | `9,675 × 10⁻⁶` (relatif) | `6,802 × 10⁻⁶` | `-4,210 × 10⁻⁴ rad` | **Lolos** |
| `sun_earth` | `0,9` | `0,19` | `0,6807` | `2,065 × 10⁻⁵` | `7,191 × 10⁻⁶` | `1,492 × 10⁻⁵` (relatif) | `1,118 × 10⁻⁶` | `-8,827 × 10⁻⁵ rad` | **Lolos** |
| `sun_earth` | `1,0` | `0,00` | `1,0000` | `4,935 × 10⁻⁶` | `4,935 × 10⁻⁶` | `3,141 × 10⁻⁶` (absolut) | `1,218 × 10⁻¹¹` | `—` | **Lolos** |
| `sun_earth` | `1,1` | `0,21` | `1,0000` | `7,928 × 10⁻⁶` | `4,991 × 10⁻⁶` | `1,099 × 10⁻⁵` (relatif) | `1,014 × 10⁻⁶` | `-2,654 × 10⁻⁵ rad` | **Lolos** |
| `sun_earth` | `1,2` | `0,44` | `1,0000` | `1,362 × 10⁻⁵` | `8,057 × 10⁻⁶` | `5,184 × 10⁻⁶` (relatif) | `2,489 × 10⁻⁶` | `-1,634 × 10⁻⁵ rad` | **Lolos** |
| `sun_earth` | `1,3` | `0,69` | `1,0000` | `3,552 × 10⁻⁵` | `2,495 × 10⁻⁵` | `3,389 × 10⁻⁶` (relatif) | `6,159 × 10⁻⁶` | `-1,079 × 10⁻⁵ rad` | **Lolos** |
| `earth_leo` | `1,0` | `0,00` | `1,0000` | `4,935 × 10⁻⁶` | `4,935 × 10⁻⁶` | `3,141 × 10⁻⁶` (absolut) | `1,219 × 10⁻¹¹` | `—` | **Lolos** |

Catatan untuk **orbit lingkaran** (`k = 1,0`, `e_analitik = 0`): karena penyebut galat relatif bernilai nol, kualitas **elemen oskulasi** `e` diukur sebagai galat absolut `|⟨e_osk⟩ − 0| = 3,141 × 10⁻⁶ < 10⁻³`.

## Analisis akar penyebab penyimpangan pada `sun_earth`, `k = 0,5`

1. **Bentuk konik sesaat tetap sangat akurat (`< 3 × 10⁻⁴`)**: rata-rata **elemen oskulasi** (`rel_mean_e_osc_err = 1,740 × 10⁻⁵`, `rel_mean_a_osc_err = 4,461 × 10⁻⁵`) dan **residual** bentuk konik terhadap orientasi apsis oskulasi sesaat (`maks |Δr(θ)/p| = 2,686 × 10⁻⁴`) seluruhnya memenuhi ambang `< 10⁻³`. Ini membuktikan bahwa **benda uji** tetap menempuh bentuk elips ber-eksentrisitas `0,75`.
2. **Mengapa residual terhadap `ω` awal (`ω = π`) mencapai `1,051 × 10⁻²`?**
   - **Langkah waktu** ditetapkan relatif terhadap **periode acuan** (`Δt = T_acuan / N`), bukan skala waktu lokal di **perisentrum**.
   - Untuk `k = 0,5`, **jarak awal** `r₀` adalah **aposentrum**, sehingga **perisentrum** menyusut ke `r_p = r₀ k² / (2 − k²) = r₀ / 7 ≈ 0,1429 r₀`. Di titik tersebut laju sudut sesaat meningkat sekitar `(r₀ / r_p)² · k = 24,5×` dibanding orbit acuan, dan percepatan gravitasi meningkat `49×`.
   - Sebagai **integrator simplektik** dengan Hamiltonian termodifikasi, `verlet` mengonservasi bentuk dan energi berosilasi secara stabil, namun menyisipkan **presesi apsis numerik** retrograd sebesar `Δω ≈ −1,131 × 10⁻³ rad` per **periode orbit** (`−3,392 × 10⁻³ rad` selama 3 `T_orbit`, tumbuh linear per putaran: `3,506 × 10⁻³`, `7,006 × 10⁻³`, `1,051 × 10⁻²`).
   - Sebaliknya, pada `k = 1,3` (`e = 0,69`, eksentrisitas hampir setinggi `k = 0,5`), **jarak awal** `r₀` adalah **perisentrum** (`r_p = r₀`), sehingga resolusi di **perisentrum** 7 kali lebih halus secara spasial dan **residual** tetap `3,552 × 10⁻⁵ < 10⁻³`.

## Keputusan kalibrasi

- **Nilai `N = 2000` dipertahankan apa adanya** (sesuai aturan [PRD §7](PRD.md#L139): jangan diam-diam menaikkan `N` ketika kriteria *target* tidak tercapai).
- Untuk laporan IMRAD dan grafik `F4`, kriteria target `< 10⁻³` dinyatakan terpenuhi pada:
  1. seluruh **orbit lingkaran** dan **orbit elips** dengan `k ≥ 0,7` (baik **residual** konik berorientasi tetap maupun **elemen oskulasi**), serta
  2. **elemen oskulasi** dan bentuk konik sesaat (`ω_osk`) pada seluruh rentang `k ∈ [0,5; 1,3]`,
  dengan penyimpangan `maks |Δr(θ)/p| = 1,051 × 10⁻²` pada `k = 0,5` didokumentasikan secara eksplisit di `F4.csv` (`calibration_note`, `apsidal_precession_rad`, `conic_residual_osc_omega_over_p`) sebagai temuan fisis-numerik mengenai **presesi apsis** akibat **langkah waktu** tetap di **perisentrum** kecil.
