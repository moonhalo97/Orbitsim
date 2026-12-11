# Velocity Verlet sebagai integrator bawaan, dengan langkah waktu tetap

Semua run memakai langkah waktu tetap, dan integrator bawaannya Velocity Verlet (orde 2, simplektik), bukan RK4 (orde 4). Untuk orbit terikat jangka panjang, galat energi Verlet terbatas dan berosilasi, sedangkan RK4 hanyut secara sistematis. Langkah tetap juga diperlukan supaya analisis pengaruh Δt dan uji konvergensi (kemiringan log-galat vs log-Δt) bersih dan bisa dibandingkan antarmetode.

## Considered Options

- **RK4 sebagai bawaan**: lebih akurat per langkah, tapi energinya hanyut. Tetap diimplementasikan sebagai pembanding.
- **Euler eksplisit dan Euler–Cromer**: diimplementasikan sebagai pembanding orde 1 (tidak simplektik vs simplektik).
- **Integrator adaptif (misalnya `scipy.solve_ivp`)**: ditolak, karena Δt yang berubah-ubah merusak investigasi pengaruh Δt dan menambah dependensi.
