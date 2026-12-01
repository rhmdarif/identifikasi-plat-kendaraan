# Desain: Identifikasi Kendaraan dan Plat Nomor di Gerbang Parkir

Tanggal: 2026-11-23

## Tujuan dan alasan
Tugas mata kuliah Analisis Citra. Untuk setiap foto kendaraan yang melewati gerbang parkir, sistem
menyebutkan **jenis kendaraan**, **warna kendaraan**, dan **nomor plat** (format Indonesia).
Demo dilakukan pada kumpulan foto, bukan kamera langsung. Seluruh proyek dibuat dengan **Python**,
tidak memakai Orange.

## Sasaran
- Satu foto masuk, keluar tiga jawaban:
  - Jenis: **Mobil / Motor / Bus / Truk**.
  - Warna: satu nama warna dari daftar tetap (mis. hitam, putih, abu-abu/silver, merah, biru,
    hijau, kuning, coklat; daftar final ditentukan pembuat).
  - Nomor plat dalam format baku, mis. `B 1234 XYZ`.
- Aplikasi web lokal **Gradio**: pengguna mengunggah foto atau memilih foto contoh, lalu aplikasi
  menampilkan foto dengan kotak kendaraan dan plat, ketiga jawaban beserta tingkat keyakinan,
  serta gambar setiap tahap pengolahan plat dan warna.
- Evaluasi dengan angka nyata pada data uji yang tidak dipakai untuk melatih:
  akurasi jenis, akurasi warna (dengan confusion matrix), kinerja deteksi plat, dan akurasi
  pembacaan plat.
- **Perbandingan pengolahan klasik** (bagian inti laporan): akurasi pembacaan plat tanpa
  pengolahan, lalu setiap tahap pengolahan ditambahkan satu per satu.

## Bukan sasaran
- Video atau kamera langsung, pemrosesan real-time.
- Merek atau model kendaraan.
- Plat selain plat Indonesia.
- Basis data parkir, pembuka palang, atau sistem tiket.
- Melatih ulang detektor kendaraan (dipakai model COCO siap pakai).
- Laporan kuliah (.docx/PDF). Proyek ini hanya menyediakan bahannya: tabel dan gambar di `hasil/`
  serta README.

## Anti-tujuan
- Aplikasi tampak yakin padahal salah. Bila keyakinan rendah atau teks plat tidak cocok dengan
  format plat Indonesia, aplikasi menulis bahwa hasilnya tidak yakin dan tetap menampilkan
  bacaan mentahnya.
- Angka akurasi yang dihitung dari data latih atau dari salinan augmentasi data latih.

## Batasan
- Lingkungan: `.venv` dengan **Python 3.12** (`/usr/bin/python3.12`) di folder proyek, karena
  `python3` bawaan adalah 3.15 dan belum tentu didukung PyTorch. Proyek sebelumnya juga memakai 3.12.
- Perangkat: GPU NVIDIA GTX 1660 Super (6 GB), RAM 16 GB. Model kecil (YOLO "n") cukup.
- Saat demo, aplikasi berjalan offline: semua bobot model diunduh sebelumnya.
- Dataset publik dengan lisensi yang mengizinkan pemakaian (CC BY 4.0 atau sejenis), dengan atribusi.
- Kode, antarmuka, dan dokumen berbahasa Indonesia, mengikuti proyek telur
  (`../project`): folder `scripts/`, `tests/` (pytest), `hasil/`, `docs/`, README.

## Pendekatan yang dipertimbangkan
Jenis kendaraan (YOLO siap pakai) dan warna (HSV + k-means) sama untuk ketiga pendekatan.
Yang berbeda adalah cara membaca plat.

| | Pendekatan | Kelebihan | Kekurangan |
|---|---|---|---|
| A | Klasik penuh: plat dicari dari tepi dan morfologi, huruf dipisah dengan kontur, pencocokan template | Semua langkah dapat dijelaskan | Rapuh pada foto publik yang beragam, akurasi bisa sangat rendah |
| B | Deep learning: YOLO plat dilatih ulang + EasyOCR + perapian format | Paling akurat | Sedikit materi analisis citra |
| **C (dipilih)** | Detektor plat dari B, potongan plat diolah secara klasik sebelum OCR, lalu hasil dengan dan tanpa pengolahan dibandingkan | Akurasi mendekati B, laporan punya bagian analisis citra yang terukur | Sedikit lebih banyak kerja |

Pengguna memilih **C**. Pilihan B untuk informasi kendaraan (jenis + warna) juga dipilih pengguna,
di atas A (jenis saja) dan C (merek/model, ditolak karena butuh dataset khusus).

## Rancangan

### 1. Data
- Pilih **satu** dataset plat Indonesia dari Roboflow Universe (kandidat: ITERA "Plat nomor
  kendaraan Indonesia" CC BY 4.0, "License-Plate-Indonesia", "vehicle and license plate", dan
  dataset plat motor). Syarat:
  - foto kendaraan utuh atau setengah badan, **bukan** potongan plat saja (warna dan jenis harus
    terlihat);
  - berisi mobil **dan** motor;
  - lisensi jelas, ekspor format YOLO;
  - tanpa augmentasi, atau hanya split aslinya yang dipakai, agar data uji tidak berisi salinan
    data latih.
- Bila tidak ada satu dataset yang memenuhi semua syarat, boleh **menggabungkan** dataset mobil
  dan dataset motor. Syarat "berisi motor" tidak dilepas karena motor adalah kendaraan terbanyak
  di gerbang parkir Indonesia.
- **Buang duplikat**: seperti di proyek telur, ekspor Roboflow bisa berisi beberapa salinan satu
  foto asli (nama sama sebelum `.rf.`) meski disebut tanpa augmentasi. Hanya satu salinan per foto
  asli yang dipakai, dan pembagian latih/uji dilakukan per foto asli.
- **Dataset terpilih** (diperiksa lewat Chrome, 2026-11-23). Dipakai dua dataset, masing-masing
  untuk hal yang cocok dengannya:
  - **D1 "Plat nomor kendaraan Indonesia" v2** oleh Denny
    (<https://universe.roboflow.com/denny-pmzkg/plat-nomor-kendaraan-indonesia>), CC BY 4.0,
    587 foto, kelas `plat_nomor`, 640×640 (fit), tanpa augmentasi, split 411/117/59.
    Mayoritas close-up plat motor dari belakang, sisanya mobil. Plat besar dan terbaca.
    Dipakai untuk **melatih detektor plat** dan **evaluasi pembacaan plat** (tabel OCR).
  - **D2 "License-Plate-Indonesia" v2** oleh ali-mustofa-cxrgi
    (<https://universe.roboflow.com/ali-mustofa-cxrgi/license-plate-indonesia>), CC BY 4.0,
    kamera CCTV tetap seperti gerbang, satu kendaraan utuh per foto (mobil, truk, bus; tanpa motor),
    416×416 (stretch), split latih diaugmentasi ×3. Plat terlalu kecil untuk OCR.
    Hanya split **uji dan validasi** (tanpa augmentasi) yang dipakai, untuk **evaluasi jenis dan
    warna** serta foto contoh demo suasana gerbang. Duplikat tetap diperiksa.
  - **DM "indonesian motorcycle plate" v1** oleh habib robbani
    (<https://universe.roboflow.com/habib-robbani/indonesian-motorcycle-plate>), CC BY 4.0,
    162 foto motor asli (×3 augmentasi, hanya split latih), 1932×1286, kelas `motor` dan `plate`.
    Dipakai untuk **evaluasi jenis dan warna motor** (40 foto, satu salinan per foto asli).
  - *Pembaruan 2026-11-23 (disetujui pengguna):* split **latih dan validasi D2** juga dipakai untuk
    melatih detektor plat, agar plat kecil di foto gerbang terdeteksi (0/59 → 59/59). Uji plat tetap
    D1 saja; uji D2 hanya untuk jenis dan warna.
  - *Pembaruan setelah unduh:* D2 yang diunduh adalah **v1** (test 59 dan valid 117 tanpa augmentasi);
    hanya test yang dipakai. Foto close-up D1 yang kendaraannya tidak terlihat diberi tanda dan tidak
    dihitung untuk jenis/warna.
- **Pengguna mengunduh sendiri** dataset yang dipilih (format YOLOv8) ke `dataset/`, karena
  Roboflow butuh login. Claude memilihkan dataset dan memberi tautannya; tidak ada API key di proyek.
- Dataset asli disimpan di `dataset/` dan tidak diubah.
- Pembagian latih/validasi/uji mengikuti dataset. Bila dataset tidak punya split uji, sisihkan
  sekitar 15% sebagai data uji dengan seed tetap.
- **Label uji manual** `data/label_uji.csv` (kolom: `file, jenis, warna, plat`) untuk sekitar
  100 foto uji, karena dataset hanya menandai *letak* plat, tidak menyimpan teksnya, jenis, atau
  warna. Claude menyusun draf label dengan melihat setiap foto; pengguna memeriksa dan
  membetulkannya sebelum dipakai untuk angka di laporan. Foto yang platnya tidak terbaca oleh
  manusia diberi tanda dan dikeluarkan dari hitungan akurasi plat.
- **Aturan label jenis**: pikap dan mobil boks → Truk (sesuai cara COCO memperlakukannya);
  angkot, minibus, dan MPV → Mobil. Bila data uji hampir tidak berisi Bus/Truk, evaluasi jenis
  praktis hanya Mobil vs Motor, dan hal ini ditulis sebagai keterbatasan (tidak menambah foto dari
  sumber lain).
- **Label warna motor**: warna bodi motor, bukan pakaian pengendara. Akurasi warna dilaporkan
  terpisah untuk mobil dan motor, karena pada motor area tengah kotak sering tertutup pengendara.

### 2. Alur analisis (satu foto)
```
foto ─► deteksi kendaraan (YOLO COCO) ─► kendaraan utama ─┬─► jenis
                                                          ├─► warna (HSV + k-means)
                                                          └─► deteksi plat (YOLO dilatih) ─► potongan plat
                                                                 ─► pengolahan klasik ─► EasyOCR ─► perapian format ─► nomor plat
```
- **Jenis** (`scripts/deteksi_kendaraan.py`): YOLO pretrained COCO; kelas car → Mobil,
  motorcycle → Motor, bus → Bus, truck → Truk. Bila ada beberapa kendaraan, kendaraan utama adalah
  yang kotaknya terbesar. Bila tidak ada kendaraan, plat tetap dicari di seluruh foto dan jenis
  ditulis "tidak terdeteksi".
- **Warna** (`scripts/warna.py`): potong kotak kendaraan, ambil bagian tengahnya (kotak diperkecil
  agar latar, kaca, dan ban berkurang), ubah ke HSV, k-means (k≈3), ambil klaster terbesar, lalu
  petakan ke nama warna dengan aturan H/S/V (saturasi rendah → hitam/putih/abu-abu menurut V).
  Gambar tahapan: area sampel, hasil klaster, contoh warna.
- **Deteksi plat** (`scripts/deteksi_plat.py`): YOLO "n" dilatih ulang pada dataset dengan satu kelas
  `plat`, di GPU. Bobot disimpan di `model/plat.pt`. Plat yang dipakai adalah plat di dalam kotak
  kendaraan utama dengan keyakinan tertinggi; bila tidak ada, plat dengan keyakinan tertinggi di
  seluruh foto.
- **Pengolahan klasik** (`scripts/olah_plat.py`), setiap tahap bisa dinyalakan/dimatikan:
  1. grayscale, 2. perbesar ke tinggi tetap, 3. CLAHE, 4. pelurusan kemiringan,
  5. thresholding (Otsu atau adaptif), 6. buang baris masa berlaku di bagian bawah plat
  (bila berguna). Urutan final ditentukan pembuat.
- **Pembacaan** (`scripts/baca_plat.py`): EasyOCR dengan karakter A–Z dan 0–9 saja.
  **Perapian format**: cocokkan pola plat Indonesia (1–2 huruf kode wilayah, 1–4 angka, 0–3 huruf),
  betulkan huruf/angka yang tertukar menurut posisi (0↔O, 1↔I, 8↔B, 5↔S, 2↔Z, 6↔G), lalu
  tulis dengan spasi baku. Bila tidak cocok pola, keluarkan bacaan mentah dan tandai tidak yakin.
- **Inti tanpa UI** (`scripts/pipeline.py`): `analisis(rgb) -> Hasil` berisi ketiga jawaban,
  keyakinan, kotak, dan semua gambar tahapan. Dipakai bersama oleh aplikasi dan evaluasi.

### 3. Aplikasi (`scripts/aplikasi.py`, Gradio)
Unggah foto atau pilih foto contoh dari data uji, tombol "Analisis". Keluaran: foto berkotak,
kartu hasil (jenis, warna + contoh warna, nomor plat, keyakinan), galeri tahapan pengolahan plat,
dan galeri tahapan warna.

### 4. Evaluasi (`scripts/evaluasi.py`, menulis ke `hasil/` dalam .md dan .csv)
- Jenis: akurasi + confusion matrix terhadap `label_uji.csv`.
- Warna: akurasi + confusion matrix.
- Deteksi plat: precision, recall, mAP50 pada split uji (dari validasi YOLO).
- Pembacaan plat: akurasi plat persis sama dan akurasi per karakter (1 − CER), dihitung
  untuk: tanpa pengolahan → tambah tiap tahap secara bertahap → semua tahap; dengan dan tanpa
  perapian format. Ini tabel utama laporan.
  - Tabel utama memakai potongan plat dari **kotak label dataset**, agar perbandingan pengolahan
    tidak tercampur kesalahan detektor. Tabel kedua mengukur alur penuh (potongan dari detektor);
    plat yang tidak terdeteksi dihitung salah.
  - Hasil dilaporkan apa adanya. Bila pengolahan klasik tidak membantu atau malah menurunkan
    akurasi EasyOCR (hal ini mungkin, karena EasyOCR dilatih pada foto alami), itu ditulis sebagai
    temuan beserta penjelasannya. Aplikasi memakai konfigurasi dengan skor terbaik, tetapi tetap
    menampilkan gambar setiap tahap.
- Contoh kegagalan disimpan sebagai gambar untuk dibahas di laporan.

### 5. Pendukung
- `scripts/latih_plat.py`: melatih detektor plat, dapat diulang.
- `tests/`: pytest untuk fungsi murni (pemetaan warna, perapian format plat, tahapan pengolahan,
  metrik CER).
- `README.md` berbahasa Indonesia: cara kerja, struktur folder, cara menjalankan, tabel hasil,
  keterbatasan, atribusi dataset dan model.

## Keputusan yang diambil Claude
- Gradio dan `.venv` Python 3.12, mengikuti proyek telur.
- Ultralytics YOLO (versi "n") untuk deteksi kendaraan dan plat; EasyOCR untuk OCR.
- Warna dengan HSV + k-means (analisis citra klasik), bukan model.
- Kendaraan utama = kotak terbesar.
- Draf label uji dibuat Claude, diperiksa pengguna.
- Tidak ada notebook; laporan memakai tabel dan gambar di `hasil/`.
- Boleh menggabungkan dataset mobil dan motor; duplikat Roboflow dibuang.
- Tabel OCR utama memakai kotak label dataset; alur penuh dilaporkan terpisah.
- Hasil pengolahan klasik dilaporkan apa adanya, termasuk bila tidak membantu.
- Aturan label: pikap/boks → Truk, angkot/minibus → Mobil; warna motor = warna bodi.
- Test memakai pytest (proyek telur memakai unittest).

## Diserahkan ke pembuat
Dataset mana di antara kandidat yang memenuhi syarat, versi YOLO dan jumlah epoch, daftar warna
dan ambang H/S/V, urutan dan parameter tahap pengolahan plat, tata letak Gradio, dan pengganti
EasyOCR bila hasilnya sangat buruk (mis. PaddleOCR), dengan alasan dicatat di README.
