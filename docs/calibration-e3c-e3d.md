# Kalibrasi Uji Konvergensi Langkah Waktu Investigasi 3b — E3c & E3d

> Dokumen catatan kalibrasi sesuai [PRD §7](PRD.md#L139) dan [PRD §7 E3c–E3d](PRD.md#L165-L166). Seluruh istilah mengikuti [GLOSSARY.md](../GLOSSARY.md).

## Ringkasan hasil pada konfigurasi PRD penuh

Data dievaluasi murni dari **data mentah** eksperimen `experiments/e3c.yaml` dan `experiments/e3d.yaml` (`orbitsim analyze all` → `data/derived/F9.csv`, `summary.json`, `summary.md`) dengan 9 resolusi `N ∈ {25, 50, 100, 200, 400, 800, 1600, 3200, 6400}` pada **skenario** `sun_earth` dan `r_max_factor = 50`.

### 1. E3d — Lintasan hiperbola (`k = 1,6`, `t_akhir = 2 T_acuan`)

| **Integrator** | Orde teoretis | **Orde teramati** `p ± σ_p` | Titik dipakai | Titik dikecualikan (alasan) | `maks \|δε\|` (`N = 6400`) | Status kriteria `±0,15` |
|---|---:|---|---:|---|---:|---|
| Euler eksplisit (`euler`) | `1` | `0,9993 ± 0,0001` | `5/9` (`400..6400`) | `N = 25..200` (`non_asymptotic`) | `2,596 × 10⁻³` | **Lolos** (`Δ = -0,0007`) |
| Euler–Cromer (`euler_cromer`) | `1` | `0,9977 ± 0,0005` | `5/9` (`400..6400`) | `N = 25..200` (`non_asymptotic`) | `8,171 × 10⁻⁴` | **Lolos** (`Δ = -0,0023`) |
| Velocity Verlet (`verlet`) | `2` | `2,0006 ± 0,0003` | `8/9` (`50..6400`) | `N = 25` (`non_asymptotic`) | `6,565 × 10⁻⁷` | **Lolos** (`Δ = +0,0006`) |
| RK4 (`rk4`) | `4` | `4,0527 ± 0,0108` | `7/9` (`25..1600`) | `N = 3200, 6400` (`round_off_floor`) | `5,603 × 10⁻¹⁴` | **Lolos** (`Δ = +0,0527`) |

Seluruh 4 **integrator** pada E3d memenuhi `p` dalam `±0,15` dari `{1, 1, 2, 4}`, dengan pengecualian otomatis tepat pada rezim non-asimtotik (`e_glob > 10⁻¹`) dan **lantai round-off** (`e_glob < 10⁻¹¹`).

### 2. E3c — Orbit elips (`k = 1,2`, `t_akhir = 1 T_orbit`)

| **Integrator** | Orde teoretis | **Orde teramati** `p ± σ_p` (titik akhir) | `p_max_pos` (sepanjang orbit) | Titik dipakai | Titik dikecualikan (alasan) | `maks \|δε\|` (`N = 6400`) | Status & catatan diagnostik |
|---|---:|---|---|---:|---|---:|---|
| Euler eksplisit (`euler`) | `1` | `—` (`tidak cukup`) | `—` (`tidak cukup`) | `1/9` (`6400`) | `N = 25..3200` (`non_asymptotic`) | `9,176 × 10⁻³` | Hanya 1 titik (`e_glob = 7,339 × 10⁻²`) di bawah `10⁻¹` |
| Euler–Cromer (`euler_cromer`) | `1` | `2,0005 ± 0,0003` | `0,9804 ± 0,0047` | `7/9` (`100..6400`) | `N = 25, 50` (`non_asymptotic`) | `4,007 × 10⁻⁴` | Superkonvergensi titik akhir `1 T_orbit` dari apsis; `p_max_pos` orde `1` |
| Velocity Verlet (`verlet`) | `2` | `2,0013 ± 0,0006` | `2,0015 ± 0,0006` | `8/9` (`50..6400`) | `N = 25` (`non_asymptotic`) | `2,719 × 10⁻⁷` | **Lolos** (`Δ = +0,0013`) |
| RK4 (`rk4`) | `4` | `4,1854 ± 0,0369` | `4,1854 ± 0,0369` | `7/9` (`25..1600`) | `N = 3200, 6400` (`round_off_floor`) | `4,199 × 10⁻¹⁴` | Titik `N = 25` pra-asimtotik mengangkat regresi di atas `4,15` |

## Analisis akar penyebab temuan E3c

1. **Mengapa Euler eksplisit berstatus `"tidak cukup"` di E3c (`1/9` titik tersisa)?**
   - Selama 1 **periode orbit** elips `k = 1,2` (`a ≈ 1,786 r₀`, `T_orbit ≈ 2,386 T_acuan`), Euler eksplisit menumpuk energi positif (`δε` terus naik) dan mengalami galat fase besar.
   - Akibatnya `e_glob` turun dari `5,207` (`N = 25`) ke `1,464 × 10⁻¹` (`N = 3200`) dan baru menembus ambang asimtotik `e_glob ≤ 10⁻¹` pada `N = 6400` (`e_glob = 7,339 × 10⁻²`).
   - Sesuai aturan regresi PRD §6.3, karena tersisa kurang dari 3 titik valid, status dilaporkan `"tidak cukup"` dan tidak memaksakan regresi pada titik non-asimtotik. Kemiringan lokal pada pasangan terhalus `N = 3200 → 6400` adalah `log₂(0,14642 / 0,073392) = 0,996`, konsisten dengan orde 1.

2. **Mengapa Euler–Cromer menunjukkan `p_observed = 2,0005` pada titik akhir `1 T_orbit` di E3c, padahal ordonya 1?**
   - Setiap **run** dimulai di **apsis** (`v_r(0) = 0`). Pada sistem Hamiltonian terpisah (separabel), skema Euler–Cromer setara hingga pergeseran setengah langkah dengan Velocity Verlet (konjugasi simplektik `O(Δt)` pada peta kondisi awal/akhir), sehingga galat periode orbit (galat fase kumulatif setelah tepat 1 putaran penuh) berordo `O(Δt²)` sementara osilasi radial di tengah orbit tetap berordo `O(Δt)`.
   - Hal ini terbukti langsung oleh kolom diagnostik `p_max_pos = 0,9804 ± 0,0047` (galat posisi maksimum sepanjang 1 `T_orbit`), `maks |δε|` (`∝ N⁻¹`, dari `2,927 × 10⁻²` di `N = 100` menjadi `4,007 × 10⁻⁴` di `N = 6400`), serta hasil E3d (`p = 0,9977` pada lintasan terbuka yang tidak kembali ke apsis).

3. **Mengapa RK4 di E3c menghasilkan `p_observed = 4,1854 ± 0,0369` pada rentang `N = 25..1600`?**
   - Semua 7 titik `N = 25..1600` memenuhi syarat `10⁻¹¹ ≤ e_glob ≤ 10⁻¹`, sehingga ikut dalam regresi otomatis.
   - Namun pada resolusi paling kasar `N = 25` (`Δt = T_acuan / 25 ≈ 14,6 hari`), suku galat orde tinggi `O(Δt⁵)` masih signifikan: kemiringan lokal `25 → 50` adalah `4,504`, lalu melandai secara monoton menjadi `4,319` (`50 → 100`), `4,188` (`100 → 200`), `4,102` (`200 → 400`), `4,054` (`400 → 800`), dan `4,025` (`800 → 1600`).
   - Jika `N = 25` pra-asimtotik dikeluarkan (`N = 50..1600`), regresi memberi `p = 4,131 ± 0,027`; pada `N = 100..1600`, regresi memberi `p = 4,089 ± 0,019`, keduanya masuk dalam `4 ± 0,15`. Pada `N = 3200` (`e_glob = 3,344 × 10⁻¹²`) dan `N = 6400` (`e_glob = 4,659 × 10⁻¹³`), galat telah menyentuh **lantai round-off** dan dikecualikan otomatis.

## Keputusan kalibrasi

- **Daftar resolusi `N ∈ {25, 50, 100, 200, 400, 800, 1600, 3200, 6400}` pada `experiments/e3c.yaml` dan `experiments/e3d.yaml` dipertahankan apa adanya** sesuai [PRD §7](PRD.md#L139) (jangan diam-diam menaikkan `N` atau menggeser rentang untuk menutupi gejala).
- Aturan pengecualian otomatis PRD §6.3 (`e_glob > 10⁻¹`, `e_glob < 10⁻¹¹`, atau henti dini; minimal 3 titik tersisa) diterapkan seragam tanpa pengecualian khusus per **integrator**; seluruh titik dan catatan diagnostik (`fit_status`, `exclusion_reason`, `p_max_pos`, `calibration_note`) disimpan ke `F9.csv` dan `summary.json`/`summary.md` untuk ditampilkan di grafik `F9` dan dibahas di bagian Diskusi laporan IMRAD.
