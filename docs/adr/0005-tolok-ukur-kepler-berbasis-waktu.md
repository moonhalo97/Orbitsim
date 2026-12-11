# Tolok ukur analitik berbasis waktu dari persamaan Kepler, ditulis sendiri

Setiap run divalidasi terhadap posisi analitik r_ana(t), yang diperoleh dengan menyelesaikan persamaan Kepler (elips: M = E − e sin E; hiperbola: M = e sinh H − H; parabola: persamaan Barker) memakai iterasi Newton yang kita tulis sendiri, tanpa `scipy`. Hanya residual terhadap waktu yang menangkap galat fase (kelemahan utama Velocity Verlet) dan memberi galat global untuk uji konvergensi orde metode. Pembanding besaran kekal atau bentuk konik r(θ) saja tidak bisa mendeteksi benda yang berada di orbit yang benar tetapi di posisi yang salah.

## Considered Options

- **Hanya besaran kekal (ε, h)**: tidak mendeteksi galat fase.
- **Bentuk konik r(θ)**: tetap dipakai sebagai uji Hukum Kepler I, tetapi tidak cukup untuk uji konvergensi.
- **Solusi referensi numerik beresolusi tinggi (`scipy.solve_ivp`, DOP853)**: ditolak. Solusi analitik tersedia, dan validasi numerik terhadap numerik bersifat sirkular.
