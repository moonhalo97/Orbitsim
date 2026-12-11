# Benda pusat tetap; tanpa multi-benda

Model dibatasi pada satu benda uji dalam medan benda pusat yang diam (M ≫ m), sesuai persamaan d²r/dt² = −GM r/|r|³. Model ini punya solusi analitik Kepler yang lengkap, sehingga setiap run bisa divalidasi dengan residual terhadap teori. Rubrik memberi bobot 60% pada pemodelan dan analisis galat, bukan pada kompleksitas sistem.

## Considered Options

- **Dua benda sejati (kedua benda bergerak)**: secara matematis setara dengan model ini, yaitu koordinat relatif dengan GM diganti G(M+m). Cukup dibahas di laporan, tanpa kode tambahan.
- **Multi-benda (N-body)**: ditolak. Tidak ada tolok ukur analitik umum, jadi validasi hanya bisa lewat besaran kekal. Biayanya juga tidak sepadan dengan tenggat 2 minggu untuk satu orang.
