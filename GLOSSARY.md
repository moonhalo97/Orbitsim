# Simulasi Orbit Gaya Sentral

Simulasi numerik gerak sebuah benda dalam medan gravitasi satu benda pusat yang diam, d²r/dt² = −GM r/|r|³, beserta validasinya terhadap solusi analitik Kepler.

## Sistem fisis

**Benda pusat**:
Benda bermassa besar yang diam di titik asal dan menjadi satu-satunya sumber gravitasi; pengaruhnya diwakili sepenuhnya oleh **parameter gravitasi**.
_Hindari_: primer, massa pusat, bintang induk

**Benda uji**:
Benda yang bergerak dalam medan gravitasi **benda pusat** dan massanya diabaikan; bisa berupa planet atau satelit.
_Hindari_: partikel, proyektil, sekunder

**Parameter gravitasi (GM)**:
Hasil kali konstanta gravitasi dan massa **benda pusat**, diperlakukan sebagai satu besaran.
_Hindari_: μ (bentrok dengan massa tereduksi), menulis G dan M terpisah

**Skenario**:
Pasangan **benda pusat** dan **jarak awal** acuan yang sudah ditetapkan: Matahari–Bumi atau Bumi–satelit LEO.
_Hindari_: kasus, preset, sistem

**Tumbukan**:
Keadaan ketika jarak **benda uji** ke pusat menjadi lebih kecil dari jari-jari fisik **benda pusat**.
_Hindari_: crash, jatuh

## Kondisi awal

**Jarak awal (r₀)**:
Jarak **benda uji** ke **benda pusat** saat t = 0; benda selalu dimulai di sumbu x positif.

**Kecepatan lingkar (v_lingkar)**:
Kelajuan yang membuat **benda uji** mengorbit melingkar pada **jarak awal**, yaitu √(GM/r₀).
_Hindari_: kecepatan orbit (ambigu)

**Kecepatan lepas (v_lepas)**:
Kelajuan minimum pada **jarak awal** agar **benda uji** menempuh **lintasan lepas**, yaitu √2 · **v_lingkar**.

**Rasio kecepatan (k)**:
Perbandingan kelajuan awal terhadap **kecepatan lingkar**, k = v₀ / v_lingkar, dengan kecepatan awal selalu tegak lurus terhadap vektor posisi awal. Nilai k saja sudah menentukan jenis lintasan.
_Hindari_: faktor kecepatan, v-ratio

**Apsis**:
Titik lintasan dengan jarak ekstrem ke **benda pusat**; **perisentrum** adalah yang terdekat dan **aposentrum** yang terjauh. **Jarak awal** selalu berupa apsis.
_Hindari_: perihelion/perigee (khusus benda pusat tertentu)

## Jenis lintasan

**Orbit lingkaran**:
Lintasan terikat dengan eksentrisitas nol (k = 1).
_Hindari_: orbit melingkar

**Orbit elips**:
Lintasan terikat dengan eksentrisitas antara 0 dan 1 (k < 1 atau 1 < k < √2).

**Lintasan lepas**:
Lintasan dengan **energi mekanik spesifik** ε ≥ 0 sehingga **benda uji** tidak kembali; mencakup **lintasan parabola** dan **lintasan hiperbola**.
_Hindari_: escape trajectory, orbit lepas, orbit terbuka

**Lintasan parabola**:
**Lintasan lepas** batas dengan ε = 0 tepat (k = √2); secara numerik klasifikasinya sensitif terhadap galat sekecil apa pun.

**Lintasan hiperbola**:
**Lintasan lepas** dengan ε > 0 (k > √2).

## Besaran kekal

**Energi mekanik spesifik (ε)**:
Energi mekanik per satuan massa **benda uji**, ε = v²/2 − GM/r.
_Hindari_: energi total (tanpa "spesifik"), E (bentrok dengan anomali eksentrik)

**Momentum sudut spesifik (h)**:
Momentum sudut per satuan massa **benda uji**, h = x·v_y − y·v_x.
_Hindari_: L (mengimplikasikan massa ikut dihitung)

## Numerik

**Integrator**:
Aturan numerik yang memajukan keadaan **benda uji** (posisi dan kecepatan) sejauh satu **langkah waktu**.
_Hindari_: solver, metode (terlalu umum)

**Integrator simplektik**:
**Integrator** yang mempertahankan struktur ruang fase, sehingga galat energinya terbatas dan berosilasi alih-alih menumpuk.

**Langkah waktu (Δt)**:
Selang waktu tetap antara dua langkah **integrator**, dinyatakan sebagai **periode acuan** dibagi **langkah per periode**.
_Hindari_: step size, resolusi waktu

**Periode acuan (T_acuan)**:
Periode **orbit lingkaran** pada **jarak awal**, 2π√(r₀³/GM), yang dipakai sebagai satuan waktu untuk semua jenis lintasan, termasuk **lintasan lepas**.
_Hindari_: periode (tanpa keterangan), T

**Langkah per periode (N)**:
Banyaknya **langkah waktu** dalam satu **periode acuan**; ukuran resolusi yang setara di semua **skenario**.

## Validasi

**Tolok ukur analitik**:
Posisi **benda uji** sebagai fungsi waktu menurut solusi persamaan Kepler, dihitung dari kondisi awal yang sama dengan **run**.
_Hindari_: solusi eksak, ground truth

**Residual**:
Selisih antara nilai dari **run** dan nilai **tolok ukur analitik** pada waktu yang sama.

**Periode orbit (T_orbit)**:
Waktu satu putaran penuh sebuah **orbit lingkaran** atau **orbit elips**, 2π√(a³/GM); berbeda dari **periode acuan** kecuali saat k = 1.
_Hindari_: periode (tanpa keterangan), T

**Ambang lepas**:
**Rasio kecepatan** terkecil yang menghasilkan **lintasan lepas**; nilainya tepat √2 dan tidak bergantung pada apa pun.
_Hindari_: escape threshold, batas lepas

**Jarak batas lepas (r_maks)**:
Jarak **benda uji** ke **benda pusat** yang, bila dilampaui, membuat **run** dihentikan dan dinilai lepas.
_Hindari_: radius lepas, horizon

**Ambang lepas terukur (k\*)**:
**Rasio kecepatan** terkecil yang membuat **run** melampaui **jarak batas lepas**; nilainya bergeser dari **ambang lepas** karena bias kriteria (bergantung pada r_maks) dan galat numerik (bergantung pada **langkah waktu**).
_Hindari_: ambang lepas numerik, ambang lepas (tanpa "terukur")

**Galat global**:
Besar **residual** posisi pada akhir **run**, dinormalisasi dengan setengah sumbu panjang; ukuran utama untuk uji konvergensi.
_Hindari_: error, galat lokal (itu galat per langkah)

**Orde teramati (p)**:
Kemiringan garis **galat global** terhadap **langkah waktu** pada skala log-log, diukur dari data; dibandingkan dengan orde teoretis **integrator**.
_Hindari_: laju konvergensi, orde empiris

**Lantai round-off**:
Tingkat galat minimum yang tidak bisa diturunkan lagi dengan memperkecil **langkah waktu** karena keterbatasan presisi bilangan titik-mengambang.
_Hindari_: noise floor, machine error

**Elemen oskulasi**:
Eksentrisitas dan setengah sumbu panjang yang dihitung dari keadaan sesaat **benda uji**, seolah-olah lintasannya Kepler sempurna sejak saat itu.
_Hindari_: elemen sesaat

**Kecepatan sektor (dA/dt)**:
Luas yang disapu vektor posisi per satuan waktu; menurut Hukum Kepler II bernilai tetap h/2.
_Hindari_: kecepatan areal, laju luas

## Eksperimen dan data

**Run**:
Satu kali simulasi dengan satu kombinasi **skenario**, kondisi awal, **integrator**, dan **langkah waktu**.
_Hindari_: percobaan, simulasi (sebagai kata benda hitung)

**Eksperimen**:
Kumpulan **run** yang sengaja memvariasikan satu parameter untuk menjawab satu pertanyaan investigasi.
_Hindari_: sweep, batch

**Data mentah**:
Keadaan **benda uji** (waktu, posisi, kecepatan) yang dihasilkan sebuah **run**, beserta keterangan kondisinya; tidak memuat nilai analitik maupun hasil olahan.
_Hindari_: hasil, output

**Data turunan**:
Besaran hasil olahan **data mentah** (besaran kekal, **residual**, galat) yang menjadi dasar satu grafik atau tabel tertentu.
_Hindari_: processed data, hasil analisis
