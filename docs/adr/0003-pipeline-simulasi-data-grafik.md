# Pipeline terpisah: simulasi → data mentah → grafik, digerakkan CLI

Program berupa pustaka Python dengan CLI yang menjalankan eksperimen dari berkas konfigurasi. Setiap run menulis data mentah ke berkas, dan grafik hanya boleh dibuat dengan membaca berkas tersebut, tidak pernah dari memori proses simulasi. Dengan begitu setiap grafik dan angka di laporan, poster, dan video bisa dilacak ke data mentah dan direproduksi. Keterlacakan ini adalah prioritas rubrik, di atas UI.

## Considered Options

- **Notebook Jupyter sebagai antarmuka utama**: ditolak, karena urutan eksekusi sel tidak terlacak. Notebook hanya dipakai sebagai showcase yang memanggil pustaka yang sama.
- **GUI (Tkinter/Streamlit)**: ditolak, karena biayanya tinggi dan tidak menambah nilai di rubrik.

## Consequences

Data mentah hanya memuat keadaan hasil simulasi (t, x, y, vx, vy) dan metadata run, tanpa nilai analitik. Energi, momentum sudut, dan residual dihitung di tahap analisis, lalu ditulis sebagai data turunan, satu berkas per grafik. Rantai lacaknya: grafik → data turunan → data mentah → metadata → commit.
