# Indeks Dokumentasi Orbitsim

Halaman ini merangkum seluruh dokumen spesifikasi, kamus istilah, keputusan arsitektur (ADR), dan catatan kalibrasi untuk proyek **Simulasi Orbit Gaya Sentral 2D (`orbitsim`)**. Panduan instalasi, penggunaan CLI, dan reproduksi penuh tersedia di [`README.md` utama](../README.md).

## Spesifikasi & Kamus Istilah

| Dokumen | Ringkasan |
|---|---|
| [`PRD.md`](PRD.md) | Spesifikasi lengkap proyek: model fisika (`d²r/dt² = −GM r/\|r\|³`), kondisi awal di **apsis**, empat **integrator**, **tolok ukur analitik** Kepler, matriks **eksperimen** `E1a`–`E3d`, spesifikasi grafik `F1`–`F10`, skema berkas, dan pemetaan luaran (laporan IMRAD, poster ilmiah, video demo). |
| [`../GLOSSARY.md`](../GLOSSARY.md) | Kamus istilah teknis baku bahasa Indonesia yang digunakan secara konsisten di seluruh kode, konfigurasi, grafik, dan dokumen. |

## Catatan Keputusan Arsitektur (ADR)

| ADR | Keputusan Utama |
|---|---|
| [`adr/0001-benda-pusat-tetap-tanpa-n-body.md`](adr/0001-benda-pusat-tetap-tanpa-n-body.md) | Membatasi model pada satu **benda uji** dalam medan satu **benda pusat** yang diam di titik asal (tanpa multi-benda / *N-body*) agar setiap **run** memiliki **tolok ukur analitik** Kepler yang lengkap. |
| [`adr/0002-velocity-verlet-langkah-tetap.md`](adr/0002-velocity-verlet-langkah-tetap.md) | Menetapkan Velocity Verlet (`verlet`, **integrator simplektik** orde 2) sebagai **integrator** bawaan dengan **langkah waktu** tetap `Δt = T_acuan / N`, didampingi `euler`, `euler_cromer`, dan `rk4` sebagai pembanding. |
| [`adr/0003-pipeline-simulasi-data-grafik.md`](adr/0003-pipeline-simulasi-data-grafik.md) | Memisahkan pipeline berbasis CLI: simulasi menulis **data mentah** (`data/runs/`), tahap analisis menghitung **data turunan** (`data/derived/`), dan generator grafik hanya membaca **data turunan** (`figures/`). |
| [`adr/0004-kondisi-awal-apsis-rasio-k.md`](adr/0004-kondisi-awal-apsis-rasio-k.md) | Memulai setiap **run** di **apsis** `(r₀, 0)` dengan kecepatan tegak lurus `(0, k · v_lingkar)` sehingga jenis lintasan ditentukan tunggal oleh **rasio kecepatan** `k`; variasi `k` lebar dijalankan pada **skenario** `sun_earth`. |
| [`adr/0005-tolok-ukur-kepler-berbasis-waktu.md`](adr/0005-tolok-ukur-kepler-berbasis-waktu.md) | Memvalidasi posisi terhadap waktu `r_ana(t)` dengan penyelesaian persamaan Kepler sendiri (elips, parabola Barker, hiperbola) tanpa `scipy` untuk menangkap galat fase dan **galat global**. |
| [`adr/0006-data-mentah-di-release-bukan-git.md`](adr/0006-data-mentah-di-release-bukan-git.md) | Mengecualikan `data/runs/` dari riwayat Git dan mengemas **data mentah** tervalidasi sebagai `dataset.zip` untuk GitHub Release, yang dapat diregenerasi secara deterministik lewat `orbitsim all`. |

## Catatan Kalibrasi Kriteria Target

| Dokumen | Cakupan Kalibrasi |
|---|---|
| [`calibration-e2b.md`](calibration-e2b.md) | Kalibrasi `E2b` (Hukum Kepler I, `F4`): evaluasi **residual** bentuk konik `Δr(θ)/p`, ketelitian **elemen oskulasi**, serta dokumentasi presesi **apsis** numerik pada `k = 0,5` dengan mempertahankan `N = 2000`. |
| [`calibration-e3a.md`](calibration-e3a.md) | Kalibrasi `E3a` (variasi 10 nilai **rasio kecepatan** `k`, `F7`): verifikasi kriteria **residual** relatif `< 10⁻³` serta aturan normalisasi pada kondisi batas **orbit lingkaran** (`k = 1,0`) dan **lintasan parabola** (`k = √2`). |
| [`calibration-e3c-e3d.md`](calibration-e3c-e3d.md) | Kalibrasi `E3c` & `E3d` (uji konvergensi **langkah waktu**, `F9`): evaluasi **orde teramati** `p`, penapisan otomatis titik non-asimtotik (`e_glob > 10⁻¹`) dan **lantai round-off** (`e_glob < 10⁻¹¹`), serta analisis superkonvergensi `1 T_orbit` pada Euler–Cromer. |
