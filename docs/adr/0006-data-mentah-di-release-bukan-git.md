# Data mentah tidak di-commit; diarsipkan di GitHub Release dan dapat diregenerasi

Meskipun keterlacakan data mentah menjadi prioritas, folder `data/runs/` sengaja masuk `.gitignore`. Ukurannya bisa mencapai ratusan MB, terlalu besar untuk riwayat git. Yang di-commit adalah konfigurasi eksperimen, data turunan, dan grafik. Dataset mentah final dikemas sebagai `dataset.zip` di GitHub Release dan di berkas pengumpulan tugas. Selain itu, dataset dapat diregenerasi persis dengan `python -m orbitsim all`, karena simulasinya deterministik dan setiap metadata run mencatat commit kode.

## Considered Options

- **Commit semua data mentah**: ditolak, karena membengkakkan repositori secara permanen.
- **Git LFS**: ditolak, karena menambah ketergantungan dan kuota tanpa manfaat dibanding Release.
