# Identifikasi Kendaraan dan Plat Nomor di Gerbang Parkir

Proyek Analisis Citra: dari satu foto kendaraan yang melewati gerbang parkir, aplikasi menyebutkan
**jenis kendaraan** (Mobil, Motor, Bus, Truk), **warna kendaraan** (8 warna), dan **nomor plat**
dalam format Indonesia (mis. `B 1234 XYZ`). Seluruhnya dibuat dengan Python, dengan aplikasi demo
Gradio yang berjalan lokal tanpa internet.

## Cara kerja

```
foto ─► deteksi kendaraan (YOLO11n COCO) ─► kendaraan utama (kotak terluas) ─┬─► jenis
                                                                            ├─► warna (CLIP ViT-L/14 zero-shot)
                                                                            └─► deteksi plat (YOLO11n dilatih ulang)
                                                                                  ─► potongan plat
                                                                                  ─► pengolahan klasik
                                                                                  ─► OCR khusus plat (fast-plate-ocr)
                                                                                  ─► perapian format plat Indonesia
```

1. **Jenis.** YOLO11n yang sudah dilatih pada COCO mendeteksi kendaraan (kelas car, motorcycle, bus,
   truck → Mobil, Motor, Bus, Truk). Bila ada beberapa kendaraan, yang dipakai adalah kotak terluas.
   Foto kecil tidak diperbesar sebelum deteksi (ukuran inferensi = sisi terpanjang, maksimum 640 px),
   karena pembesaran foto 416 px ke 640 px menurunkan deteksi dari 56 menjadi 50 dari 59 foto gerbang.
   Bila tidak ada kendaraan sama sekali, foto dicari lagi pada **ukuran inferensi 320 px** (kendaraan
   close-up yang memenuhi foto sering dikira objek lain pada 640 px, mis. skuter tampak depan dikira
   "parking meter"). Bila masih tidak ada (mis. foto malam), foto **dicerahkan dengan CLAHE** pada kanal
   L (ruang warna Lab) lalu dicari lagi dengan ambang keyakinan 0,10.
2. **Warna.** Potongan kendaraan dicocokkan dengan kalimat "a photo of a {warna} {kendaraan}" untuk
   8 warna memakai **CLIP ViT-L/14** (OpenCLIP, LAION-2B) secara *zero-shot*: model tidak dilatih
   maupun disetel pada data proyek ini; warna dengan kemiripan tertinggi dipakai. Cara klasik lama
   (white balance gray-world → area sampel di tengah kotak → k-means k = 3 → aturan HSV) tetap ada
   sebagai pembanding di evaluasi dan sebagai cadangan bila bobot CLIP tidak tersedia.
3. **Plat.** YOLO11n dilatih ulang untuk satu kelas `plat` (D1 + latih/validasi D2). Plat yang
   dipakai adalah plat berskor tertinggi di dalam kotak kendaraan utama; bila tidak ada, plat berskor
   tertinggi di seluruh foto.
4. **Pengolahan klasik** pada potongan plat, setiap langkah bisa dinyalakan/dimatikan:
   grayscale → perbesar potongan kecil ke tinggi 96 px → CLAHE → pelurusan kemiringan (`minAreaRect`) →
   threshold Otsu → buang 25 % bawah (baris masa berlaku).
5. **OCR dan perapian.** Potongan plat dibaca oleh **fast-plate-ocr** (model `cct-s-v2-global`,
   ONNX, dilatih pada plat dari ±65 negara termasuk Indonesia), yang membaca seluruh plat sekaligus
   sehingga baris masa berlaku tidak ikut terbaca. Hasilnya dicocokkan ke pola plat Indonesia
   (1–2 huruf, 1–4 angka, 0–3 huruf) dengan membetulkan huruf/angka yang mirip menurut posisinya
   (0↔O, 1↔I, 8↔B, 5↔S, 2↔Z, 6↔G, ...). Bila tidak cocok pola atau keyakinan < 0,5, aplikasi menulis
   **Tidak yakin** dan menampilkan bacaan mentahnya. EasyOCR (OCR umum) tetap tersedia dan dipakai
   sebagai pembanding di evaluasi.
6. **Plat kecil atau miring.** Bila tidak ada plat yang ditemukan di foto, detektor dijalankan ulang
   pada potongan kendaraan utama yang diperbesar (sisi terpanjang 640 px). Bila masih tidak ada,
   potongan itu diputar ±15° dan ±30° (tepi kanvas diisi abu-abu polos) dan plat berskor tertinggi
   dipakai. Potongan plat untuk OCR diambil dari gambar yang sudah diputar (jadi plat sudah lurus), dan
   kotaknya dikembalikan ke koordinat foto asli. Ini diperlukan karena detektor plat dilatih tanpa
   augmentasi rotasi (`degrees=0`), sehingga plat yang miring lebih dari ±15° tidak dikenali.

## Struktur folder

```
scripts/kotak.py              kotak pembatas, pemilihan kendaraan utama
scripts/format_plat.py        perapian format plat Indonesia
scripts/metrik.py             CER, akurasi, matriks kebingungan
scripts/warna.py              warna kendaraan (HSV + k-means)
scripts/olah_plat.py          pengolahan klasik potongan plat
scripts/deteksi_kendaraan.py  YOLO11n COCO
scripts/deteksi_plat.py       YOLO11n plat + pemilihan plat
scripts/baca_plat.py          OCR: fast-plate-ocr (utama) dan EasyOCR (pembanding)
scripts/pipeline.py           alur analisis satu foto (dipakai aplikasi dan evaluasi)
scripts/siapkan_data.py       menyusun data/ dari dataset/
scripts/latih_plat.py         melatih detektor plat
scripts/evaluasi.py           evaluasi dan tabel ablasi → hasil/
scripts/aplikasi.py           aplikasi demo Gradio
dataset/                      tiga dataset asli dari Roboflow (tidak diubah; diunduh terpisah)
data/                         data turunan + data/label_uji.csv (label uji buatan tangan, ada di repositori)
model/                        bobot YOLO, fast-plate-ocr, EasyOCR, dan CLIP (±1,9 GB; untuk berjalan offline;
                              hanya model/plat.pt yang ada di repositori, sisanya diunduh terpisah)
contoh/                       foto contoh untuk aplikasi
hasil/                        tabel (.md/.csv), contoh gagal, tangkapan layar aplikasi
tests/                        test pytest
docs/superpowers/             dokumen desain dan rencana kerja
```

## Mengunduh dataset dan model

Dataset (±500 MB) dan bobot model pihak ketiga (±1,7 GB) tidak disimpan di repositori ini karena
terlalu besar. Yang sudah ada di repositori: `model/plat.pt` (detektor plat hasil latihan proyek ini)
dan `data/label_uji.csv` (label uji buatan tangan).

Yang perlu diunduh tergantung tujuannya:

| Tujuan | Perlu dataset | Perlu model |
|---|---|---|
| Menjalankan aplikasi demo saja | tidak | YOLO11n, fast-plate-ocr, CLIP |
| Evaluasi (`evaluasi.py`) | ya | semua, termasuk EasyOCR |
| Melatih ulang detektor plat (`latih_plat.py`) | ya | YOLO11n |

### Dataset

Ketiga dataset ada di Roboflow Universe (lisensi CC BY 4.0; perlu akun Roboflow gratis). Untuk
masing-masing: buka tautannya, klik **Download Dataset**, pilih format **YOLOv8** dan
**Download zip to computer**, lalu ekstrak ke dalam `dataset/` dengan nama folder persis seperti di
tabel (dipakai oleh `scripts/siapkan_data.py`).

| Kode | Halaman unduh (versi harus sama) | Folder tujuan |
|---|---|---|
| D1 | <https://universe.roboflow.com/denny-pmzkg/plat-nomor-kendaraan-indonesia/dataset/2> | `dataset/Plat nomor kendaraan Indonesia.v2i.yolov8/` |
| D2 | <https://universe.roboflow.com/ali-mustofa-cxrgi/license-plate-indonesia/dataset/1> | `dataset/License-Plate-Indonesia.v1i.yolov8/` |
| DM | <https://universe.roboflow.com/habib-robbani/indonesian-motorcycle-plate/dataset/1> | `dataset/indonesian motorcycle plate.v1-plat.yolov8/` |

Setiap folder berisi `data.yaml` dan folder `train/` (D1 dan D2 juga `valid/` dan `test/`). Pakai
versi yang tertulis di tautan: `data/label_uji.csv` merujuk nama file foto dari versi tersebut,
sehingga versi lain tidak akan cocok dengan label uji.

#### Dataset tambahan (opsional, tidak dipakai skrip)

Folder `archive/` berisi dataset Kaggle yang ikut dikumpulkan saat memilih data, tetapi tidak
dipakai oleh skrip mana pun. Dataset ini salah satu sumber gabungan D1, jadi sebagian fotonya sudah
ada di D1. Isinya foto plat motor yang dinamai sesuai nomornya (mis. `AA4795BE.jpg`) dan
`DatasetCharacter/` berupa potongan karakter per folder 0–9 dan A–Z (±37 ribu foto, 1,1 GB).

| Dataset | Sumber | Lisensi | Folder tujuan |
|---|---|---|---|
| *dataset plat nomor motor indonesia* (haarcascadeplatenumber) v10, CaasperART | <https://www.kaggle.com/datasets/caasperart/haarcascadeplatenumber> | tidak dicantumkan pembuatnya | `archive/` |

Cara unduh: masuk ke Kaggle, buka tautannya, klik **Download** (berkas `archive.zip`), lalu ekstrak
isinya ke `archive/`. Bisa juga lewat Kaggle CLI (`pip install kaggle`, lalu simpan token API dari
pengaturan akun Kaggle di `~/.kaggle/kaggle.json`):

```bash
kaggle datasets download -d caasperart/haarcascadeplatenumber -p archive --unzip
```

### Model

Jalankan dari folder proyek (Linux/macOS). Di Windows, unduh tiap URL lewat browser lalu simpan
dengan nama dan lokasi seperti daftar "Hasil akhirnya" di bawah (berkas zip EasyOCR diekstrak dulu).

```bash
mkdir -p model/fast_plate_ocr model/easyocr model/clip

# YOLO11n COCO: deteksi kendaraan dan titik awal latihan detektor plat (5,6 MB)
curl -L -o model/yolo11n.pt \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt

# fast-plate-ocr cct-s-v2-global: OCR plat yang dipakai aplikasi (5,3 MB)
curl -L -o model/fast_plate_ocr/cct_s_v2_global.onnx \
  https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_v2_global.onnx
curl -L -o model/fast_plate_ocr/cct_s_v2_global_plate_config.yaml \
  https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_v2_global_plate_config.yaml

# CLIP ViT-L/14 LAION-2B: warna kendaraan (1,7 GB). Tanpa berkas ini aplikasi tetap berjalan,
# tetapi warna ditentukan dengan aturan HSV yang jauh kurang akurat.
curl -L -o model/clip/vit_l_14_laion2b.bin \
  https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K/resolve/main/open_clip_pytorch_model.bin

# EasyOCR: hanya untuk pembanding di evaluasi (98 MB setelah diekstrak)
curl -L -o model/easyocr/craft.zip \
  https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip
curl -L -o model/easyocr/english_g2.zip \
  https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip
unzip -o model/easyocr/craft.zip -d model/easyocr && unzip -o model/easyocr/english_g2.zip -d model/easyocr
rm model/easyocr/*.zip
```

Hasil akhirnya:

```
model/plat.pt                                         (dari repositori)
model/yolo11n.pt
model/fast_plate_ocr/cct_s_v2_global.onnx
model/fast_plate_ocr/cct_s_v2_global_plate_config.yaml
model/clip/vit_l_14_laion2b.bin
model/easyocr/craft_mlt_25k.pth
model/easyocr/english_g2.pth
```

Semua model dimuat dari berkas lokal ini, jadi setelah diunduh aplikasi tidak butuh internet.

## Cara menjalankan

Semua perintah dijalankan dari folder proyek. Unduh dulu dataset dan model yang diperlukan
(lihat bagian sebelumnya).

1. Lingkungan (sekali saja; butuh Python 3.12):
   ```bash
   /usr/bin/python3.12 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   # EasyOCR dan fast-plate-ocr ikut memasang opencv-python-headless yang bentrok dengan opencv-python:
   .venv/bin/pip uninstall -y opencv-python-headless opencv-python && .venv/bin/pip install opencv-python==5.1.0.95
   ```
2. Susun data dari `dataset/` (tidak menimpa `data/label_uji.csv`):
   ```bash
   .venv/bin/python scripts/siapkan_data.py
   ```
3. Latih detektor plat (opsional, karena `model/plat.pt` sudah ada di repositori dan langkah ini
   menimpanya; GPU, ±40 menit pada GTX 1660 Super; hasil uji ke `hasil/deteksi_plat.md`):
   ```bash
   .venv/bin/python scripts/latih_plat.py
   ```
4. Evaluasi dan tabel hasil (menulis `hasil/` dan `hasil/konfigurasi_terbaik.json` yang dipakai aplikasi):
   ```bash
   .venv/bin/python scripts/evaluasi.py
   ```
5. Aplikasi demo, lalu buka <http://127.0.0.1:7860>:
   ```bash
   .venv/bin/python scripts/aplikasi.py
   ```
   Unggah foto atau klik salah satu foto contoh, lalu tekan **🔍 Analisis**. Bagian atas menampilkan
   ringkasan: nomor plat (digambar seperti plat; bingkai putus-putus kuning bila tidak yakin), jenis,
   warna (perkiraan), dan status bacaan berwarna (hijau = bacaan otomatis yang tetap perlu diperiksa,
   kuning = tidak yakin, merah = plat tidak ditemukan). Bagian **Tahapan analisis** di bawahnya
   menjelaskan empat langkah dengan gambar dan kalimat yang diisi dari hasil foto itu: ① deteksi
   kendaraan, ② mencari plat (termasuk bila plat baru ditemukan setelah diputar), ③ membaca plat,
   ④ warna. Contoh tampilan: `hasil/tangkapan_aplikasi.png`.
6. Test:
   ```bash
   .venv/bin/python -m pytest -q
   ```

## Dataset

Tiga dataset Roboflow Universe (format YOLOv8, lisensi CC BY 4.0), masing-masing dipakai untuk hal
yang cocok dengannya. Isi `dataset/` tidak diubah; `scripts/siapkan_data.py` menyusun `data/`.

| Kode | Dataset | Isi | Dipakai untuk |
|---|---|---|---|
| D1 | *Plat nomor kendaraan Indonesia* v2 | 587 foto (411/117/59), kebanyakan close-up plat motor dari belakang, sisanya mobil; label **poligon** | melatih detektor plat; uji pembacaan plat |
| D2 | *License-Plate-Indonesia* v1 | foto CCTV jalan masuk/gerbang, satu kendaraan utuh per foto (mobil, truk, bus), 416×416; latih = 411 foto ×3 augmentasi | latih/validasi: tambahan detektor plat; **uji (59 foto)**: jenis & warna, foto contoh |
| DM | *indonesian motorcycle plate* v1 | 162 foto motor asli dari depan (×3 augmentasi), foto **malam hari**, 1932×1286 | 40 foto acak (satu salinan per foto asli): jenis & warna motor |

Temuan dan penanganannya:

| Temuan | Penanganan |
|---|---|
| Label D1 berupa poligon, bukan kotak | Diubah ke kotak pembatas (`poligon_ke_kotak`) |
| D2 dan DM berisi 3 salinan augmentasi per foto | DM: satu salinan per foto asli (nama sebelum `.rf.`). D2: split uji tanpa augmentasi dan tidak ada nama foto uji yang muncul di split latih |
| Kemungkinan foto yang sama di D1 dan D2 | Diperiksa dengan *average hash*: satu pasangan mirip, setelah dilihat ternyata foto berbeda |
| Dataset hanya menandai letak plat, tanpa teks, jenis, atau warna | Label uji ditulis tangan di `data/label_uji.csv` (158 foto): draf dibuat Claude dengan melihat setiap foto, lalu diperiksa pengguna |

Aturan label: pikap dan mobil boks → Truk; angkot, minibus, MPV → Mobil; warna truk = warna kabin;
warna motor = warna bodi. Foto close-up yang kendaraannya tidak terlihat, foto malam yang terlalu
gelap, dan kendaraan oranye (tidak ada di daftar 8 warna) diberi `-` dan tidak dihitung.

## Hasil

Semua angka dihasilkan `scripts/evaluasi.py` (detail di `hasil/`).

| Bagian | Ukuran | Nilai | n |
|---|---|---|---|
| Deteksi plat (uji D1) | mAP50 / recall | 0,986 / 1,000 | 59 |
| Jenis kendaraan | akurasi | 0,917 | 109 |
| ↳ foto gerbang D2 / close-up D1 / motor malam DM | akurasi | 0,966 / 1,000 / 0,750 | 59 / 22 / 28 |
| Warna mobil, bus, truk — **CLIP ViT-L/14** (aturan HSV) | akurasi | **0,836** (0,397) | 73 |
| Warna motor — **CLIP ViT-L/14** (aturan HSV) | akurasi | **0,739** (0,435) | 23 |
| Plat, EasyOCR terbaik (grayscale + perbesar), potongan label | persis sama / akurasi karakter | 0,466 / 0,822 | 58 |
| Plat, **fast-plate-ocr + grayscale (dipakai aplikasi)**, potongan label | persis sama / akurasi karakter | **0,897** / 0,976 | 58 |
| Plat, alur penuh (deteksi → grayscale → fast-plate-ocr) | persis sama / akurasi karakter | **0,879** / 0,970 | 58 |

Uji tambahan pada 18 foto dari internet (`gambar-uji/`, tidak dipakai melatih apa pun, tetapi dipakai
untuk mencari penyebab kesalahan): sebelum pergantian OCR hanya 2 dari 17 plat yang terbaca manusia
terbaca benar; sesudahnya 16 dari 18 (semua plat ditemukan; dua salah satu huruf: `B`→`D` pada plat
buram dan `D`→`O`). Satu motor di gerbang yang platnya miring ±25° baru terdeteksi setelah pencarian
dengan rotasi ditambahkan.

### Tabel utama: pengolahan klasik sebelum OCR

Potongan plat diambil dari kotak label dataset agar kesalahan detektor tidak tercampur; langkah
ditambahkan satu per satu (`hasil/ocr_ablasi.md`), untuk dua mesin OCR. Angka = plat persis sama
(dengan perapian format). Langkah *perbesar* hanya memperbesar potongan yang tingginya di bawah
96 px (17 dari 58 potongan D1).

| Konfigurasi | EasyOCR | fast-plate-ocr |
|---|---|---|
| Tanpa pengolahan | 0,397 | 0,879 |
| + grayscale | 0,431 | **0,897** |
| + perbesar potongan kecil ke tinggi 96 px | **0,466** | 0,897 |
| + CLAHE | 0,397 | 0,793 |
| + pelurusan kemiringan | 0,362 | 0,776 |
| + threshold Otsu | 0,190 | 0,517 |
| + buang baris masa berlaku | 0,190 | 0,431 |

### Pembahasan

- **Mesin OCR adalah faktor terbesar.** EasyOCR adalah OCR umum: ia membaca bingkai plat sebagai
  `1`/`I`, membuang huruf wilayah tunggal, ikut membaca baris masa berlaku, dan sering salah membaca
  angka 4 pada huruf plat Indonesia sebagai `L`. fast-plate-ocr, yang dilatih khusus pada plat
  nomor, menaikkan pembacaan persis dari 0,466 ke 0,897 pada data uji yang sama. Pergantian ini
  diputuskan setelah pengujian pada foto internet menunjukkan banyak kesalahan; perbaikan aturan
  (membuang karakter bingkai, membatasi kode wilayah) hanya menaikkan 2 → 5 dari 16, sehingga tidak
  dipasang.
- **Pengolahan klasik: hanya yang ringan yang membantu, dan polanya sama di kedua mesin.**
  Grayscale (dan untuk EasyOCR, memperbesar plat kecil) sedikit menaikkan hasil. CLAHE, pelurusan,
  threshold Otsu, dan membuang baris bawah menurunkannya; threshold Otsu paling merusak (EasyOCR:
  0,362 → 0,190; fast-plate-ocr: 0,776 → 0,517). Kedua model dilatih pada foto alami; binerisasi
  membuang gradasi tepi huruf dan mempertebal baut, stiker, dan bingkai, sedangkan membuang 25 %
  bawah kemungkinan ikut memotong huruf pada plat yang miring. Langkah dinilai secara bertumpuk sesuai rencana,
  jadi pengaruh tiap langkah diukur di atas langkah-langkah sebelumnya.
- **Perapian format** membantu EasyOCR (0,362 → 0,397) dan sedikit membantu fast-plate-ocr
  (0,879 → 0,897 dengan grayscale), karena huruf/angka yang tertukar dibetulkan sesuai posisinya.
- **Alur penuh (0,879) hampir sama dengan potongan label (0,897)**: semua plat uji terdeteksi dan
  fast-plate-ocr tidak peka terhadap kotak yang sedikit kurang rapat.
- **Keyakinan.** Dengan fast-plate-ocr semua bacaan uji D1 berskor ≥ 0,5 dan 88 % di antaranya tepat
  (`hasil/alur_penuh.md`). Kesalahan yang tersisa biasanya satu huruf yang mirip (`B`↔`D`, `D`↔`O`).
  Aplikasi tetap menandai bacaan plat sebagai bacaan otomatis yang perlu diperiksa visual, dan teks
  plat di gambar diberi tanda `(?)` bila tidak yakin.
- **Jenis kendaraan baik pada foto gerbang (0,966).** Kesalahan utama adalah motor malam yang tidak
  terdeteksi. Mencerahkan foto dengan CLAHE lalu mencari ulang dengan ambang 0,10 (hanya bila tidak
  ada kendaraan sama sekali) menaikkan akurasi jenis dari 0,807 ke 0,872 (motor malam DM 0,464 → 0,607);
  deteksi ini biasanya berskor rendah dan ditandai "model ragu" di aplikasi. Mencoba ukuran 320 px
  lebih dulu (sebelum dicerahkan) menaikkan lagi ke 0,917 (DM 0,750, close-up D1 1,000) dan ikut
  menaikkan akurasi warna motor (0,652 → 0,739) karena lebih banyak motor yang terdeteksi.
- **Warna: aturan buatan tangan gagal, CLIP zero-shot berhasil.** Riwayat percobaan (akurasi pada
  kendaraan berlabel warna):

  | Cara | Akurasi |
  |---|---|
  | Aturan HSV + k-means pada area sampel (awal) | 0,29 mobil |
  | + white balance gray-world, ambang saturasi 45 → 75 | 0,38 mobil, 0,30 motor |
  | Segmentasi kendaraan (YOLO11n-seg) sebagai area sampel | turun (31 vs 35 dari 96) |
  | Fitur klasik (histogram HSV, klaster, kecerahan relatif) + kNN, *cross-validation* 5-fold | 0,57 |
  | CLIP ViT-B/32 zero-shot | 0,79 |
  | **CLIP ViT-L/14 zero-shot (dipakai)** | **0,84 mobil, 0,65 motor** |

  Penyebab kegagalan aturan HSV terlihat pada data: klaster terbesar di dalam kotak (bahkan di dalam
  topeng segmentasi) biasanya ban, gril, kaca, atau bayangan, bukan cat; dan ambang HSV absolut tidak
  berlaku lintas kamera (mobil hitam di CCTV berkabut punya V ≈ 85–100 sehingga terbaca abu-abu, truk
  kuning pucat bersaturasi 51 terbaca abu-abu). CLIP menilai seluruh potongan kendaraan beserta
  konteksnya; membuang latar dengan topeng segmentasi justru menurunkan akurasi CLIP (0,87 → 0,77).
  Pada motor, yang terdeteksi hampir selalu benar warnanya (15 dari 17); sisa kesalahan adalah motor
  malam yang tidak terdeteksi. Kesalahan lain: motor dua warna, dan kendaraan lain berwarna mencolok
  yang ikut masuk kotak kendaraan.

### Keterbatasan

- Mesin OCR dipilih setelah melihat kesalahan pada `gambar-uji/`, lalu dibandingkan pada uji D1.
- Pemilihan CLIP ViT-L/14 atas ViT-B/32, ambang deteksi cadangan 0,10, dan ukuran cadangan 320 px dilakukan dengan
  membandingkan hasil pada data uji. Teks prompt CLIP ditetapkan sebelum diuji dan tidak disetel.
- Ambang warna HSV (pembanding), konfigurasi OCR terbaik, dan ukuran inferensi detektor kendaraan (sisi terpanjang,
  maks. 640 px; dipilih karena mendeteksi 56 vs 50 dari 59 foto uji D2) ditentukan dengan melihat data
  uji yang sama dengan yang dilaporkan, sehingga angka-angka itu sedikit optimistis.
- Data uji kecil (58 plat, 73 mobil/bus/truk, 23 motor untuk warna); bus hanya 3 foto.
- D2 tidak berisi motor dan platnya terlalu kecil untuk dibaca manusia (416 px), sehingga pembacaan
  plat tidak diuji pada foto gerbang D2. D1 kebanyakan close-up, bukan sudut kamera gerbang. DM hanya foto malam.
- Detektor plat dilatih juga pada split latih/validasi D2 (perubahan dari rancangan awal yang hanya
  memakai D2 untuk uji; disetujui). Foto uji D2 hanya dipakai untuk jenis dan warna, yang tidak memakai model
  hasil latihan pada D2, dan tidak ada foto uji D1 yang mirip foto D2 (average hash).
- Label uji dibuat oleh Claude lalu diperiksa pengguna; beberapa label warna bersifat subjektif
  (silver vs putih, abu-abu gelap vs hitam, toska).
- Aplikasi diuji dengan `HF_HUB_OFFLINE=1` dan semua bobot di `model/`; koneksi internet tidak
  benar-benar diputus saat pengujian.

## Atribusi

- *Plat nomor kendaraan Indonesia* (D1), Denny, Roboflow Universe, CC BY 4.0 —
  <https://universe.roboflow.com/denny-pmzkg/plat-nomor-kendaraan-indonesia/dataset/2>
  (diekspor dari workspace `institut-teknologi-sumatera-di1xu`; halaman Universe kini mengarah ke
  `denny-pmzkg`). Dataset ini sendiri gabungan dari dataset Kaggle *haarcascadeplatenumber*
  (<https://www.kaggle.com/datasets/caasperart/haarcascadeplatenumber>, juga isi folder `archive/`),
  Kaggle *plat-nomor* (<https://www.kaggle.com/datasets/agungcahyo959/plat-nomor>), dan Roboflow
  *dataset-plat-nomor* (<https://universe.roboflow.com/ranias-workspace/dataset-plat-nomor>).
- *License-Plate-Indonesia* (D2), ali-mustofa-cxrgi, Roboflow Universe, CC BY 4.0 —
  <https://universe.roboflow.com/ali-mustofa-cxrgi/license-plate-indonesia/dataset/1>
- *indonesian motorcycle plate* (DM), habib robbani, Roboflow Universe, CC BY 4.0 —
  <https://universe.roboflow.com/habib-robbani/indonesian-motorcycle-plate/dataset/1>
- Ultralytics YOLO11 (AGPL-3.0), bobot COCO `yolo11n.pt`.
- fast-plate-ocr (MIT), <https://github.com/ankandrew/fast-plate-ocr>, model `cct-s-v2-global-model`.
- EasyOCR (Apache-2.0), model `craft_mlt_25k` dan `english_g2` (pembanding).
- OpenCLIP (MIT), model `ViT-L-14` dengan bobot `laion2b_s32b_b82k` (LAION-2B) untuk warna kendaraan.
