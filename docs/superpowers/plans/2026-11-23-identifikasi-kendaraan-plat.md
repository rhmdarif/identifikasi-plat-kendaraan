# Identifikasi Kendaraan dan Plat Nomor — Rencana Implementasi

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Aplikasi Python yang, dari satu foto kendaraan di gerbang parkir, menyebutkan jenis, warna, dan nomor plat Indonesia, beserta evaluasi akurasi dan tabel perbandingan pengolahan klasik plat.

**Architecture:** Modul kecil tanpa UI di `scripts/` (kotak, format plat, warna, olah plat, detektor, pembaca), dirangkai oleh `scripts/pipeline.py`. `scripts/evaluasi.py` dan `scripts/aplikasi.py` (Gradio) sama-sama memakai `pipeline.py`. Detektor kendaraan = YOLO COCO siap pakai; detektor plat = YOLO dilatih ulang pada D1; OCR = EasyOCR.

**Tech Stack:** Python 3.12 (`.venv`), ultralytics (YOLO11n), easyocr, opencv-python, numpy, scikit-learn (KMeans), pandas, gradio, pytest.

**Spec:** `docs/superpowers/specs/2026-11-23-identifikasi-kendaraan-plat-design.md`

**Catatan repo:** folder ini bukan repo git dan pengguna tidak meminta commit. Langkah "Commit" diganti **Checkpoint**: jalankan seluruh test, semuanya harus lulus.

## Global Constraints

- `.venv` dibuat dari `/usr/bin/python3.12` di root proyek; semua perintah memakai `.venv/bin/python`.
- Jalankan perintah dari root proyek `project02/`; modul diimpor sebagai `scripts.<modul>` (ada `scripts/__init__.py`, `tests/conftest.py` menambah root ke `sys.path`).
- Bahasa Indonesia untuk nama fungsi/variabel publik, teks UI, README, dan isi `hasil/`.
- Jenis: tepat salah satu dari `"Mobil"`, `"Motor"`, `"Bus"`, `"Truk"`, atau `"tidak terdeteksi"`.
- Warna: tepat salah satu dari `"Hitam"`, `"Putih"`, `"Abu-abu"`, `"Merah"`, `"Biru"`, `"Hijau"`, `"Kuning"`, `"Coklat"`.
- Format plat baku: `"<1–2 huruf> <1–4 angka> <0–3 huruf>"` dipisah satu spasi, tanpa spasi di ujung (mis. `"B 1234 XYZ"`, `"H 4637"`).
- Ambang yakin: `AMBANG_YAKIN = 0.5` (skor OCR rata-rata dan skor deteksi kendaraan).
- `dataset/` tidak pernah diubah. Semua turunan ditulis ke `data/`, model ke `model/`, keluaran ke `hasil/`.
- Saat demo aplikasi berjalan offline: bobot `model/yolo11n.pt`, `model/plat.pt`, dan model EasyOCR (`model/easyocr/`) sudah ada di disk.
- Gradio hanya mendengarkan `127.0.0.1`.
- Atribusi CC BY 4.0 untuk ketiga dataset di README.

Dataset di `dataset/` (sudah diunduh pengguna):

| Kode | Folder | Isi | Dipakai untuk |
|---|---|---|---|
| D1 | `dataset/Plat nomor kendaraan Indonesia.v2i.yolov8/` | train 411 / valid 117 / test 59, tanpa duplikat, kelas `plat_nomor`, **label poligon** (bukan kotak), ukuran foto beragam | latih detektor plat; evaluasi OCR |
| D2 | `dataset/License-Plate-Indonesia.v1i.yolov8/` | train 1233 (= 411 asli ×3 augmentasi) / valid 117 / test 59, kelas `plate`, kotak, 416×416 | **hanya test** untuk evaluasi jenis/warna; foto contoh demo |
| DM | `dataset/indonesian motorcycle plate.v1-plat.yolov8/` | train saja, 486 = 162 asli ×3, kelas `motor`(0), `plate`(1), 1932×1286 | evaluasi jenis/warna motor (satu salinan per foto asli) |

## Review Focus

1. **Foto close-up plat tanpa kendaraan terlihat** (banyak di D1) → jenis `"tidak terdeteksi"`, warna `None`, plat tetap dicari di seluruh foto. Test: Task 8 `test_analisis_tanpa_kendaraan`.
2. **Tidak ada plat terdeteksi** → `plat=None`, `plat_mentah=""`, `yakin_plat=False`, tidak error; aplikasi menulis "plat tidak terdeteksi". Test: Task 8 `test_analisis_tanpa_plat`.
3. **Unggahan grayscale (2D) atau RGBA (4 kanal)** → diubah ke RGB 3 kanal sebelum diproses. Test: Task 8 `test_ke_rgb`.
4. **Potongan plat sangat kecil** (D2: plat ±50×25 px, bisa sampai 10×4) → `olah` tidak error, `perbesar` tetap ke tinggi 96. Test: Task 4 `test_olah_plat_sangat_kecil`.
5. **Beberapa kendaraan dalam satu foto** → kendaraan utama = kotak terluas; plat dipilih di dalam kotak itu. Test: Task 1 `test_pilih_utama_terluas`, Task 6 `test_pilih_plat_di_dalam_kendaraan`.

---

### Task 1: Lingkungan, kerangka proyek, dan `Kotak`

**Files:**
- Create: `requirements.txt`, `scripts/__init__.py`, `tests/conftest.py`, `scripts/kotak.py`, `tests/test_kotak.py`, `.gitignore` (berisi `.venv/`, `model/`, `data/`, `__pycache__/`)

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) Kotak(x1: float, y1: float, x2: float, y2: float, skor: float, label: str)` dengan properti `luas -> float`, `tengah -> tuple[float, float]`, dan `potong(gambar: np.ndarray) -> np.ndarray` (koordinat dibulatkan dan dijepit ke batas gambar).
  - `pilih_utama(daftar: list[Kotak]) -> Kotak | None` — kotak dengan luas terbesar; `None` bila kosong.
  - `berisi(luar: Kotak, titik: tuple[float, float]) -> bool`.

- [ ] **Step 1: Buat lingkungan**

```bash
/usr/bin/python3.12 -m venv .venv
.venv/bin/pip install ultralytics easyocr opencv-python numpy scikit-learn pandas gradio pytest
# easyocr membawa opencv-python-headless yang bentrok dengan opencv-python:
.venv/bin/pip uninstall -y opencv-python-headless opencv-python && .venv/bin/pip install opencv-python
.venv/bin/pip freeze > requirements.txt
.venv/bin/python -c "import torch, cv2, ultralytics, easyocr, gradio; print(torch.cuda.is_available())"
```
Expected: `True` (GPU GTX 1660 Super terdeteksi). Bila `False`, lanjut tetap bisa, tetapi catat di laporan task.

- [ ] **Step 2: Unduh bobot untuk offline**

`model/yolo11n.pt` (via `YOLO("yolo11n.pt")` lalu pindahkan file ke `model/`) dan model EasyOCR bahasa `en` ke `model/easyocr/` (via `easyocr.Reader(["en"], model_storage_directory="model/easyocr")`).

- [ ] **Step 3: Tulis test yang gagal** di `tests/test_kotak.py`

```python
def test_luas_dan_tengah():
    k = Kotak(10, 20, 30, 60, 0.9, "Mobil")
    assert k.luas == 800 and k.tengah == (20, 40)

def test_pilih_utama_terluas():
    kecil = Kotak(0, 0, 10, 10, 0.99, "Mobil"); besar = Kotak(0, 0, 50, 50, 0.3, "Motor")
    assert pilih_utama([kecil, besar]) is besar
    assert pilih_utama([]) is None

def test_potong_dijepit():
    g = np.zeros((100, 200, 3), np.uint8)
    assert Kotak(-5, -5, 50.4, 300, 1, "x").potong(g).shape == (100, 50, 3)

def test_berisi():
    assert berisi(Kotak(0, 0, 10, 10, 1, "x"), (5, 5)) and not berisi(Kotak(0, 0, 10, 10, 1, "x"), (15, 5))
```

- [ ] **Step 4: Jalankan, pastikan gagal** — `.venv/bin/python -m pytest tests/test_kotak.py -v` → FAIL (ImportError).
- [ ] **Step 5: Implementasikan `scripts/kotak.py`**.
- [ ] **Step 6: Jalankan, pastikan lulus** — perintah sama → PASS.
- [ ] **Step 7: Checkpoint** — `.venv/bin/python -m pytest -q` lulus semua.

---

### Task 2: Perapian format plat dan metrik

**Files:**
- Create: `scripts/format_plat.py`, `scripts/metrik.py`, `tests/test_format_plat.py`, `tests/test_metrik.py`

**Interfaces:**
- Produces:
  - `scripts/format_plat.py`: `rapikan_plat(teks: str) -> str | None` — format baku atau `None` bila tidak bisa dicocokkan; `normalisasi(teks: str) -> str` — huruf besar, hanya A–Z0–9 (spasi dan tanda baca dibuang).
  - `scripts/metrik.py` (mengimpor `normalisasi`): `cer(prediksi: str, acuan: str) -> float` — jarak Levenshtein antara `normalisasi(prediksi)` dan `normalisasi(acuan)` dibagi panjang acuan ternormalisasi; acuan kosong → 0.0 bila prediksi kosong, 1.0 bila tidak.
  - `akurasi(prediksi: list, acuan: list) -> float`.
  - `matriks_kebingungan(prediksi: list[str], acuan: list[str], kelas: list[str]) -> pandas.DataFrame` (baris = acuan, kolom = prediksi).

Algoritma `rapikan_plat` (tidak ditentukan oleh signature): normalisasi, lalu coba **semua** pembagian `s = awal + angka + akhir` dengan `len(awal) ∈ {1,2}`, `len(angka) ∈ {1..4}`, `len(akhir) ∈ {0..3}`. Pada `awal`/`akhir`, angka diubah ke huruf dengan peta `{"0":"O","1":"I","2":"Z","4":"A","5":"S","6":"G","7":"T","8":"B"}`; pada `angka`, huruf diubah ke angka dengan peta `{"O":"0","D":"0","Q":"0","I":"1","L":"1","Z":"2","A":"4","S":"5","G":"6","T":"7","B":"8"}`. Pembagian sah bila setelah pengubahan `awal`/`akhir` semuanya huruf dan `angka` semuanya angka. Pilih pembagian dengan jumlah pengubahan paling sedikit; bila seri, pilih `angka` terpanjang. Angka tidak boleh diawali `0`.

- [ ] **Step 1: Tulis test yang gagal**

```python
@pytest.mark.parametrize("masuk,keluar", [
    ("B1234XYZ", "B 1234 XYZ"), ("b 1234 xyz", "B 1234 XYZ"), ("B-1234-XYZ", "B 1234 XYZ"),
    ("8 1234 XYZ", "B 1234 XYZ"), ("H4637ANC", "H 4637 ANC"), ("AB5O66VT", "AB 5066 VT"),
    ("H4637", "H 4637"), ("DK 12 A", "DK 12 A"),
])
def test_rapikan_plat(masuk, keluar): assert rapikan_plat(masuk) == keluar

@pytest.mark.parametrize("masuk", ["", "9999", "ABC1234XYZ", "B99999XYZ", "B1234WXYZ"])
def test_rapikan_plat_tidak_cocok(masuk): assert rapikan_plat(masuk) is None

def test_cer():
    assert cer("B 1234 XYZ", "B1234XYZ") == 0
    assert cer("B1234XY", "B1234XYZ") == pytest.approx(1 / 8)
    assert cer("", "AB") == 1.0 and cer("", "") == 0.0

def test_matriks_kebingungan():
    m = matriks_kebingungan(["Mobil", "Motor", "Mobil"], ["Mobil", "Mobil", "Mobil"], ["Mobil", "Motor"])
    assert m.loc["Mobil", "Mobil"] == 2 and m.loc["Mobil", "Motor"] == 1
```

- [ ] **Step 2: Jalankan, pastikan gagal** — `.venv/bin/python -m pytest tests/test_format_plat.py tests/test_metrik.py -v` → FAIL.
- [ ] **Step 3: Implementasikan** kedua modul (Levenshtein ditulis sendiri, tanpa dependensi baru).
- [ ] **Step 4: Jalankan, pastikan lulus**.
- [ ] **Step 5: Checkpoint**.

---

### Task 3: Warna kendaraan (HSV + k-means)

**Files:**
- Create: `scripts/warna.py`, `tests/test_warna.py`

**Interfaces:**
- Consumes: `Kotak` (Task 1).
- Produces:
  - `nama_warna(rgb: tuple[int, int, int]) -> str` — aturan pada HSV OpenCV (H 0–179, S/V 0–255):
    `V < 60` → Hitam; `S < 45` → Putih bila `V > 210`, selain itu Abu-abu; lalu menurut H:
    `H < 10 atau H ≥ 160` → Merah; `10 ≤ H < 25` → Coklat bila `V < 170`, selain itu Kuning;
    `25 ≤ H < 35` → Kuning; `35 ≤ H < 85` → Hijau; `85 ≤ H < 130` → Biru; `130 ≤ H < 160` → Merah.
    Ambang boleh disetel nanti di Task 10, asalkan test ini tetap lulus.
  - `area_sampel(kotak: Kotak, jenis: str) -> Kotak` — Mobil/Bus/Truk: x 20–80 %, y 35–85 % dari kotak; Motor: x 25–75 %, y 45–90 % (menghindari badan pengendara).
  - `@dataclass HasilWarna(nama: str, rgb: tuple[int, int, int], proporsi: float, tahapan: list[tuple[str, np.ndarray]])`
  - `warna_dominan(rgb: np.ndarray, k: int = 3) -> HasilWarna` — `rgb` adalah potongan area sampel. Perkecil ke sisi terpanjang 100 px, `k` dibatasi jumlah warna unik (gambar satu warna tidak boleh error), KMeans (`n_init=4, random_state=0`) pada piksel RGB, klaster terbanyak → `nama_warna(pusat)`. `tahapan` berisi `("Area sampel", ...)`, `("Klaster k-means", ...)` (setiap piksel diganti warna pusatnya), `("Warna dominan", ...)` (petak 60×60 warna pusat).

- [ ] **Step 1: Tulis test yang gagal**

```python
@pytest.mark.parametrize("rgb,nama", [
    ((0, 0, 0), "Hitam"), ((255, 255, 255), "Putih"), ((128, 128, 128), "Abu-abu"),
    ((200, 30, 30), "Merah"), ((30, 60, 200), "Biru"), ((30, 160, 60), "Hijau"),
    ((230, 200, 30), "Kuning"), ((110, 70, 40), "Coklat"), ((190, 190, 195), "Abu-abu"),
])
def test_nama_warna(rgb, nama): assert nama_warna(rgb) == nama

def test_warna_dominan_mayoritas_merah():
    g = np.full((100, 100, 3), (128, 128, 128), np.uint8); g[:70] = (200, 30, 30)
    h = warna_dominan(g)
    assert h.nama == "Merah" and 0.6 < h.proporsi < 0.8
    assert [n for n, _ in h.tahapan] == ["Area sampel", "Klaster k-means", "Warna dominan"]

def test_area_sampel_mobil():
    a = area_sampel(Kotak(0, 0, 100, 200, 1, "Mobil"), "Mobil")
    assert (a.x1, a.y1, a.x2, a.y2) == (20, 70, 80, 170)
```

- [ ] **Step 2: Jalankan, pastikan gagal**.
- [ ] **Step 3: Implementasikan `scripts/warna.py`**.
- [ ] **Step 4: Jalankan, pastikan lulus**.
- [ ] **Step 5: Checkpoint**.

---

### Task 4: Pengolahan klasik potongan plat

**Files:**
- Create: `scripts/olah_plat.py`, `tests/test_olah_plat.py`

**Interfaces:**
- Produces:
  - `LANGKAH: tuple[str, ...] = ("grayscale", "perbesar", "clahe", "luruskan", "threshold", "potong_bawah")` — urutan baku; ablasi Task 10 menambahkannya satu per satu dalam urutan ini.
  - `TINGGI = 96` (tinggi hasil `perbesar`, rasio aspek dijaga, interpolasi kubik).
  - `perkiraan_sudut(abu: np.ndarray) -> float` — derajat kemiringan teks/plat dalam rentang [-30, 30]. Cara: Otsu → kontur terbesar → `cv2.minAreaRect`, sudut dinormalisasi ke [-45, 45]; bila |sudut| > 30 atau tidak ada kontur (mis. gambar polos) kembalikan 0.
  - `olah(rgb: np.ndarray, langkah: Sequence[str]) -> list[tuple[str, np.ndarray]]` — elemen pertama selalu `("Asli", rgb)`, lalu satu elemen per langkah dengan nama tampilan: `grayscale`→"Grayscale", `perbesar`→"Perbesar", `clahe`→"CLAHE" (`clipLimit=2.0, tileGridSize=(8, 8)`), `luruskan`→"Diluruskan", `threshold`→"Threshold Otsu", `potong_bawah`→"Tanpa baris masa berlaku" (buang 25 % bawah). Langkah yang butuh grayscale mengubah ke grayscale sendiri bila masukan masih RGB. Nama langkah tak dikenal → `ValueError`.

- [ ] **Step 1: Tulis test yang gagal**

```python
def plat_sintetis(h=40, w=120):
    g = np.full((h, w, 3), 30, np.uint8); cv2.putText(g, "B1234", (5, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (240, 240, 240), 2); return g

def test_olah_tanpa_langkah():
    out = olah(plat_sintetis(), [])
    assert len(out) == 1 and out[0][0] == "Asli"

def test_perbesar_ke_tinggi_baku():
    assert olah(plat_sintetis(), ["perbesar"])[-1][1].shape[0] == TINGGI

def test_threshold_biner():
    akhir = olah(plat_sintetis(), ["grayscale", "threshold"])[-1][1]
    assert set(np.unique(akhir)) <= {0, 255}

def test_potong_bawah():
    akhir = olah(plat_sintetis(h=100), ["grayscale", "potong_bawah"])[-1][1]
    assert akhir.shape[0] == 75

def test_perkiraan_sudut_persegi_miring():
    g = np.zeros((200, 300), np.uint8)
    kotak = cv2.boxPoints(((150, 100), (200, 60), 10)).astype(np.int32)
    cv2.fillPoly(g, [kotak], 255)
    assert abs(abs(perkiraan_sudut(g)) - 10) < 2

def test_olah_plat_sangat_kecil():
    out = olah(np.zeros((4, 10, 3), np.uint8), list(LANGKAH))
    assert out[2][1].shape[0] == TINGGI and len(out) == 1 + len(LANGKAH)

def test_langkah_tidak_dikenal():
    with pytest.raises(ValueError): olah(plat_sintetis(), ["blur"])
```

- [ ] **Step 2: Jalankan, pastikan gagal**.
- [ ] **Step 3: Implementasikan `scripts/olah_plat.py`** (rotasi `luruskan` memakai `cv2.warpAffine` dengan `borderMode=cv2.BORDER_REPLICATE`).
- [ ] **Step 4: Jalankan, pastikan lulus**.
- [ ] **Step 5: Checkpoint**.

---

### Task 5: Penyiapan data

**Files:**
- Create: `scripts/siapkan_data.py`, `tests/test_siapkan_data.py`
- Output: `data/plat/{train,valid,test}/{images,labels}/`, `data/plat/data.yaml`, `data/uji_d2/`, `data/uji_motor/`, `data/label_uji.csv` (kerangka)

**Interfaces:**
- Consumes: folder D1, D2, DM (lihat tabel Global Constraints).
- Produces:
  - `poligon_ke_kotak(baris: str) -> str` — satu baris label YOLO poligon (`kelas x1 y1 x2 y2 ...`, ternormalisasi) → `"0 cx cy w h"` (format `%.6f`); baris yang sudah berbentuk kotak (5 angka) diubah kelasnya ke 0 saja.
  - `nama_asli(nama_file: str) -> str` — bagian sebelum `.rf.` (atau nama tanpa ekstensi bila tidak ada `.rf.`).
  - `data/plat/data.yaml` dengan `names: ["plat"]`, split dari D1 apa adanya (gambar disalin, label diubah dengan `poligon_ke_kotak`).
  - `data/uji_d2/` = salinan `D2/test/images` (59 foto).
  - `data/uji_motor/` = 40 foto asli DM dipilih acak (`random.Random(42)`), satu salinan per `nama_asli`, disimpan dengan nama `nama_asli + ".jpg"`.
  - `data/label_uji.csv` kolom `file,sumber,jenis,warna,plat,catatan`; `file` relatif terhadap root proyek; `sumber` ∈ `D1`, `D2`, `DM`. Baris: 59 foto `data/plat/test/images`, 59 `data/uji_d2`, 40 `data/uji_motor`; kolom label dikosongkan. Bila file sudah ada, **jangan ditimpa** (label buatan tangan tidak boleh hilang); cetak peringatan.
  - Cetak ringkasan: jumlah per split, dan jumlah pasangan foto D1–D2 yang mirip (average-hash 8×8, jarak Hamming ≤ 5) sebagai pemeriksaan kebocoran antar dataset.

- [ ] **Step 1: Tulis test yang gagal**

```python
def test_poligon_ke_kotak():
    assert poligon_ke_kotak("0 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6") == "0 0.300000 0.400000 0.400000 0.400000"

def test_kotak_tetap_kotak_kelas_nol():
    assert poligon_ke_kotak("1 0.5 0.5 0.2 0.1") == "0 0.500000 0.500000 0.200000 0.100000"

def test_nama_asli():
    assert nama_asli("IMG_5315_JPG.rf.44fe.jpg") == "IMG_5315_JPG" and nama_asli("a.jpg") == "a"
```

- [ ] **Step 2: Jalankan, pastikan gagal**.
- [ ] **Step 3: Implementasikan `scripts/siapkan_data.py`** dengan `main()` yang menulis semua keluaran di atas.
- [ ] **Step 4: Jalankan test, pastikan lulus**, lalu jalankan `.venv/bin/python scripts/siapkan_data.py`.
Expected: `data/plat` berisi 411/117/59 gambar dan label dengan jumlah sama; `data/uji_d2` 59; `data/uji_motor` 40; `label_uji.csv` 158 baris data. Laporkan jumlah pasangan mirip D1–D2; bila > 0, sebutkan file-filenya di laporan task (tidak dihapus otomatis).
- [ ] **Step 5: Checkpoint**.

---

### Task 6: Detektor kendaraan dan detektor plat

**Files:**
- Create: `scripts/deteksi_kendaraan.py`, `scripts/deteksi_plat.py`, `scripts/latih_plat.py`, `tests/test_deteksi.py`
- Output: `model/plat.pt`, `hasil/deteksi_plat.md`

**Interfaces:**
- Consumes: `Kotak`, `pilih_utama`, `berisi` (Task 1); `data/plat/data.yaml` (Task 5).
- Produces:
  - `KELAS_COCO: dict[int, str] = {2: "Mobil", 3: "Motor", 5: "Bus", 7: "Truk"}`
  - `class DetektorKendaraan(bobot: str = "model/yolo11n.pt")` dengan `deteksi(rgb: np.ndarray) -> list[Kotak]` — hanya kelas di `KELAS_COCO`, `conf=0.25`, label = nama Indonesia.
  - `class DetektorPlat(bobot: str = "model/plat.pt")` dengan `deteksi(rgb: np.ndarray) -> list[Kotak]` — label `"plat"`, `conf=0.25`.
  - `pilih_plat(plat: list[Kotak], kendaraan: Kotak | None) -> Kotak | None` — skor tertinggi di antara plat yang `tengah`-nya di dalam `kendaraan`; bila tidak ada (atau `kendaraan is None`), skor tertinggi dari semua; `None` bila kosong.
  - `latih_plat.py`: melatih `YOLO("model/yolo11n.pt")` pada `data/plat/data.yaml` dengan `epochs=80, imgsz=640, batch=16, patience=20, seed=0, project="model/latihan"`; menyalin `best.pt` ke `model/plat.pt`; lalu `model.val(split="test")` dan menulis precision, recall, mAP50, mAP50-95 ke `hasil/deteksi_plat.md`.

- [ ] **Step 1: Tulis test yang gagal**

```python
def test_pilih_plat_di_dalam_kendaraan():
    mobil = Kotak(0, 0, 100, 100, 0.9, "Mobil")
    luar = Kotak(150, 150, 170, 160, 0.95, "plat"); dalam = Kotak(40, 80, 60, 90, 0.6, "plat")
    assert pilih_plat([luar, dalam], mobil) is dalam

def test_pilih_plat_tanpa_kendaraan():
    a = Kotak(0, 0, 1, 1, 0.4, "plat"); b = Kotak(0, 0, 1, 1, 0.8, "plat")
    assert pilih_plat([a, b], None) is b and pilih_plat([], None) is None

@pytest.mark.skipif(not Path("model/yolo11n.pt").exists(), reason="bobot belum diunduh")
def test_detektor_kendaraan_foto_d2():
    foto = sorted(Path("data/uji_d2").glob("*.jpg"))[0]
    hasil = DetektorKendaraan().deteksi(cv2.cvtColor(cv2.imread(str(foto)), cv2.COLOR_BGR2RGB))
    assert all(k.label in {"Mobil", "Motor", "Bus", "Truk"} for k in hasil)
```

- [ ] **Step 2: Jalankan, pastikan gagal**.
- [ ] **Step 3: Implementasikan** ketiga script.
- [ ] **Step 4: Jalankan test, pastikan lulus**.
- [ ] **Step 5: Latih** — `.venv/bin/python scripts/latih_plat.py` (GPU, kira-kira 15–40 menit).
Expected: `model/plat.pt` ada; `hasil/deteksi_plat.md` berisi mAP50 pada split test. Bila mAP50 < 0.7, laporkan di task dan sertakan 3 contoh gagal; jangan menyetel ulang di task ini.
- [ ] **Step 6: Checkpoint**.

---

### Task 7: Pembaca plat (EasyOCR)

**Files:**
- Create: `scripts/baca_plat.py`, `tests/test_baca_plat.py`

**Interfaces:**
- Consumes: `rapikan_plat` (Task 2).
- Produces:
  - `gabung_bacaan(hasil: list[tuple[list[list[float]], str, float]]) -> tuple[str, float]` — masukan = keluaran mentah `reader.readtext`. Ambil hanya kotak teks yang tingginya ≥ 0.6 × tinggi kotak tertinggi (baris masa berlaku lebih kecil), urutkan menurut x kiri, gabungkan teksnya dengan spasi; skor = rata-rata conf kotak yang diambil. Kosong → `("", 0.0)`.
  - `@dataclass Bacaan(teks_mentah: str, teks: str | None, skor: float)`
  - `class PembacaPlat(gpu: bool = True)` — `easyocr.Reader(["en"], gpu=gpu, model_storage_directory="model/easyocr", download_enabled=False)`; `baca(gambar: np.ndarray, rapikan: bool = True) -> Bacaan` memanggil `readtext(gambar, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")`; bila `rapikan=False`, `teks = normalisasi(teks_mentah) or None`.

- [ ] **Step 1: Tulis test yang gagal**

```python
def kotak(x, y, w, h): return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]

def test_gabung_buang_baris_kecil():
    hasil = [(kotak(60, 0, 50, 40), "1234", 0.9), (kotak(0, 0, 40, 40), "B", 0.8),
             (kotak(120, 0, 50, 38), "XYZ", 0.7), (kotak(40, 50, 40, 12), "0527", 0.99)]
    teks, skor = gabung_bacaan(hasil)
    assert teks == "B 1234 XYZ" and skor == pytest.approx(0.8)

def test_gabung_kosong(): assert gabung_bacaan([]) == ("", 0.0)

@pytest.mark.skipif(not Path("model/easyocr").exists(), reason="model EasyOCR belum diunduh")
def test_baca_teks_sintetis():
    g = np.full((96, 520, 3), 255, np.uint8)
    cv2.putText(g, "B 1234 XYZ", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    assert PembacaPlat(gpu=False).baca(g).teks == "B 1234 XYZ"
```

- [ ] **Step 2–4:** gagal → implementasikan → lulus.
- [ ] **Step 5: Checkpoint**.

---

### Task 8: Pipeline analisis satu foto

**Files:**
- Create: `scripts/pipeline.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: semua modul Task 1–7.
- Produces:
  - `ke_rgb(gambar: np.ndarray) -> np.ndarray` — 2D → RGB, 4 kanal → buang alfa, 3 kanal → apa adanya; dtype `uint8`.
  - `@dataclass Hasil`: `jenis: str`, `skor_jenis: float`, `kotak_kendaraan: Kotak | None`, `warna: HasilWarna | None`, `kotak_plat: Kotak | None`, `plat: str | None`, `plat_mentah: str`, `skor_plat: float`, `yakin_plat: bool`, `tahapan_plat: list[tuple[str, np.ndarray]]`, `gambar_berkotak: np.ndarray`.
  - `yakin_plat = plat is not None and skor_plat >= AMBANG_YAKIN`.
  - `muat_konfigurasi(path: str = "hasil/konfigurasi_terbaik.json") -> list[str]` — daftar langkah dari JSON `{"langkah": [...]}`; bila file tidak ada → `list(LANGKAH)`.
  - `class Analis(detektor_kendaraan, detektor_plat, pembaca, langkah: list[str] | None = None)` dengan `analisis(gambar: np.ndarray) -> Hasil`. Dependensi disuntikkan agar test bisa memakai tiruan. `Analis.baru()` (classmethod) membuat instans nyata dengan `muat_konfigurasi()`.
  - Alur: `ke_rgb` → kendaraan utama (`pilih_utama`) → jenis = label (atau `"tidak terdeteksi"`) → warna dari `area_sampel` bila ada kendaraan → `pilih_plat` → `olah(potongan, langkah)` → `pembaca.baca(tahapan[-1][1])` → gambar berkotak (kendaraan hijau, plat kuning, teks label di atas kotak).

- [ ] **Step 1: Tulis test yang gagal.** Di file test, definisikan tiruan: `TiruanKendaraan(daftar)` dan `TiruanPlat(daftar)` dengan `deteksi(rgb) -> daftar`; `TiruanPembaca(bacaan)` dengan `baca(gambar, rapikan=True) -> bacaan`.

```python
def test_ke_rgb():
    assert ke_rgb(np.zeros((5, 5), np.uint8)).shape == (5, 5, 3)
    assert ke_rgb(np.zeros((5, 5, 4), np.uint8)).shape == (5, 5, 3)

def test_analisis_lengkap():
    a = Analis(TiruanKendaraan([Kotak(0, 0, 200, 150, 0.9, "Mobil")]),
               TiruanPlat([Kotak(80, 110, 120, 125, 0.8, "plat")]), TiruanPembaca(Bacaan("B1234XYZ", "B 1234 XYZ", 0.9)), langkah=[])
    h = a.analisis(np.full((150, 200, 3), (200, 30, 30), np.uint8))
    assert (h.jenis, h.plat, h.yakin_plat) == ("Mobil", "B 1234 XYZ", True)
    assert h.warna.nama == "Merah" and h.gambar_berkotak.shape == (150, 200, 3)

def test_analisis_tanpa_kendaraan():
    a = Analis(TiruanKendaraan([]), TiruanPlat([Kotak(10, 10, 50, 25, 0.8, "plat")]), TiruanPembaca(Bacaan("H4637", "H 4637", 0.7)), langkah=[])
    h = a.analisis(np.zeros((60, 80, 3), np.uint8))
    assert h.jenis == "tidak terdeteksi" and h.warna is None and h.plat == "H 4637"

def test_analisis_tanpa_plat():
    a = Analis(TiruanKendaraan([]), TiruanPlat([]), TiruanPembaca(None), langkah=[])
    h = a.analisis(np.zeros((60, 80, 3), np.uint8))
    assert h.plat is None and h.plat_mentah == "" and not h.yakin_plat and h.tahapan_plat == []

def test_plat_skor_rendah_tidak_yakin():
    a = Analis(TiruanKendaraan([]), TiruanPlat([Kotak(10, 10, 50, 25, 0.8, "plat")]), TiruanPembaca(Bacaan("B1234XYZ", "B 1234 XYZ", 0.3)), langkah=[])
    assert not a.analisis(np.zeros((60, 80, 3), np.uint8)).yakin_plat
```

- [ ] **Step 2–4:** gagal → implementasikan → lulus.
- [ ] **Step 5: Uji asap nyata** — `.venv/bin/python -c "from scripts.pipeline import Analis; import cv2,glob; a=Analis.baru(); [print(f, a.analisis(cv2.imread(f)[:,:,::-1]).__dict__.get('plat')) for f in sorted(glob.glob('data/uji_d2/*.jpg'))[:3]]"` → tidak error.
- [ ] **Step 6: Checkpoint**.

---

### Task 9: Draf label uji (dikerjakan Claude, diperiksa pengguna)

**Files:**
- Modify: `data/label_uji.csv` (158 baris dari Task 5)

**Interfaces:**
- Produces: `data/label_uji.csv` terisi, dipakai Task 10.

Aturan label (dari spec):
- `jenis`: Mobil/Motor/Bus/Truk; pikap dan mobil boks → Truk; angkot, minibus, MPV → Mobil. `-` bila kendaraan tidak cukup terlihat (close-up plat).
- `warna`: salah satu dari 8 nama warna; motor = warna bodi, bukan pakaian pengendara. `-` bila kendaraan tidak cukup terlihat.
- `plat`: format baku; `-` untuk sumber D2 (plat terlalu kecil, tidak dievaluasi) dan DM; `?` bila manusia pun tidak bisa membaca. Plat hanya diisi untuk sumber D1.
- `catatan`: bebas (mis. "plat terpotong", "dua kendaraan").

- [ ] **Step 1:** Lihat setiap foto (alat Read gambar) dan isi kolom label. Untuk D1, baca plat pada potongan kotak label dataset (perbesar bila perlu).
- [ ] **Step 2:** Validasi — script kecil memastikan setiap nilai `jenis`/`warna` ada di daftar baku atau `-`, dan setiap `plat` selain `-`/`?` lolos `rapikan_plat(plat) == plat`.
- [ ] **Step 3: BERHENTI dan serahkan ke pengguna.** Minta pengguna memeriksa dan membetulkan `data/label_uji.csv` (dibuka di spreadsheet). Task 10 baru boleh dimulai setelah pengguna menyatakan label sudah diperiksa.

---

### Task 10: Evaluasi dan tabel ablasi

**Files:**
- Create: `scripts/evaluasi.py`, `tests/test_evaluasi.py`
- Output di `hasil/`: `jenis.md/.csv`, `warna.md/.csv` (dipisah Mobil dan Motor), `ocr_ablasi.md/.csv`, `alur_penuh.md/.csv`, `konfigurasi_terbaik.json`, `gagal/*.jpg`, `ringkasan.md`

**Interfaces:**
- Consumes: `Analis` (Task 8), `olah`, `LANGKAH` (Task 4), `PembacaPlat` (Task 7), metrik (Task 2), label (Task 9), label kotak `data/plat/test/labels`.
- Produces:
  - `konfigurasi_ablasi() -> list[tuple[str, list[str]]]` — `[("Tanpa pengolahan", []), ("+ grayscale", ["grayscale"]), ("+ perbesar", ["grayscale", "perbesar"]), ...]` sampai semua `LANGKAH` (7 konfigurasi).
  - `skor_ocr(prediksi: list[str | None], acuan: list[str]) -> dict` dengan kunci `"persis"` (proporsi `normalisasi` sama persis), `"akurasi_karakter"` (1 − rata-rata `cer`, dijepit ≥ 0), `"n"`.
  - `main()`:
    1. **Jenis**: untuk baris dengan `jenis != "-"`, akurasi + matriks kebingungan (kelas Mobil/Motor/Bus/Truk + "tidak terdeteksi" sebagai kolom).
    2. **Warna**: untuk baris dengan `warna != "-"`, akurasi dan matriks, dipisah per jenis acuan Mobil (termasuk Bus/Truk) dan Motor.
    3. **Ablasi OCR (tabel utama)**: untuk baris D1 dengan `plat` bukan `-`/`?`, potong plat memakai kotak label dataset (kotak terluas bila lebih dari satu), lalu untuk setiap konfigurasi × `rapikan ∈ {False, True}` hitung `skor_ocr`. Tulis tabel 14 baris.
    4. `konfigurasi_terbaik.json` = konfigurasi dengan `persis` tertinggi (rapikan=True); seri → yang langkahnya lebih sedikit.
    5. **Alur penuh**: `Analis.baru()` (dengan konfigurasi terbaik) pada baris D1 yang sama; plat tidak terdeteksi dihitung salah (prediksi `None`).
    6. Simpan hingga 12 contoh gagal (gambar berkotak + teks acuan/prediksi) ke `hasil/gagal/`.
    7. `ringkasan.md` berisi semua angka utama dan catatan bahwa konfigurasi terbaik dipilih pada data uji yang sama (keterbatasan).

- [ ] **Step 1: Tulis test yang gagal**

```python
def test_konfigurasi_ablasi():
    k = konfigurasi_ablasi()
    assert k[0] == ("Tanpa pengolahan", []) and k[-1][1] == list(LANGKAH) and len(k) == len(LANGKAH) + 1

def test_skor_ocr():
    s = skor_ocr(["B 1234 XYZ", None, "B1234XY"], ["B 1234 XYZ", "H 1 A", "B 1234 XYZ"])
    assert s["n"] == 3 and s["persis"] == pytest.approx(1 / 3)
    assert s["akurasi_karakter"] == pytest.approx(1 - (0 + 1 + 1 / 8) / 3)
```

- [ ] **Step 2–4:** gagal → implementasikan → lulus.
- [ ] **Step 5: Jalankan** `.venv/bin/python scripts/evaluasi.py`. Expected: semua file `hasil/` di atas ada; angka dilaporkan apa adanya.
- [ ] **Step 6 (opsional, satu putaran):** bila akurasi warna < 60 %, setel ambang `nama_warna`/`area_sampel` sekali dengan melihat matriks kebingungan, pastikan test Task 3 tetap lulus, jalankan ulang, dan catat perubahannya di `ringkasan.md`.
- [ ] **Step 7: Checkpoint**.

---

### Task 11: Aplikasi Gradio

**Files:**
- Create: `scripts/aplikasi.py`, `contoh/` (8 foto), `tests/test_aplikasi.py`

**Interfaces:**
- Consumes: `Analis.baru()`, `Hasil` (Task 8), `AMBANG_YAKIN`.
- Produces:
  - `kartu_hasil(h: Hasil) -> str` (Markdown) — baris Jenis (+ skor), Warna (+ kotak warna HTML `<span style="background:rgb(...)">`), Plat. Bila `h.plat is None` dan `h.kotak_plat is None` → "Plat tidak terdeteksi". Bila tidak yakin → "**Tidak yakin**" diikuti bacaan mentah dalam backtick. Bila `h.jenis == "tidak terdeteksi"` → "Kendaraan tidak terdeteksi (foto terlalu dekat?)".
  - `buat_aplikasi(analis: Analis) -> gr.Blocks` — input gambar (`type="numpy"`), `gr.Examples` dari `contoh/`, tombol **"Analisis"**; keluaran: gambar berkotak, kartu hasil, galeri "Tahapan pengolahan plat", galeri "Tahapan warna". Judul: "Identifikasi Kendaraan dan Plat Nomor".
  - `main()` → `buat_aplikasi(Analis.baru()).launch(server_name="127.0.0.1")`.
  - `contoh/`: 4 foto dari `data/uji_d2`, 2 dari `data/uji_motor`, 2 dari `data/plat/test/images` (pilih yang hasilnya benar dan satu yang gagal, agar demo jujur).

- [ ] **Step 1: Tulis test yang gagal** untuk `kartu_hasil` (memakai `Hasil` buatan tangan): kasus yakin memuat `"B 1234 XYZ"`; kasus skor 0.3 memuat `"Tidak yakin"` dan bacaan mentah; kasus tanpa plat memuat `"Plat tidak terdeteksi"`; kasus tanpa kendaraan memuat `"Kendaraan tidak terdeteksi"`.
- [ ] **Step 2–4:** gagal → implementasikan → lulus.
- [ ] **Step 5: Jalankan** `.venv/bin/python scripts/aplikasi.py` dengan jaringan dimatikan atau tanpa akses internet, buka `http://127.0.0.1:7860`, klik setiap foto contoh lalu "Analisis". Expected: semua contoh menghasilkan keluaran tanpa error; ambil satu tangkapan layar ke `hasil/tangkapan_aplikasi.png`.
- [ ] **Step 6: Checkpoint**.

---

### Task 12: README

**Files:**
- Create: `README.md`

- [ ] **Step 1:** Tulis README berbahasa Indonesia mengikuti gaya `../project/README.md`: tujuan; diagram alur (seperti di spec); struktur folder; cara menjalankan (`siapkan_data.py` → `latih_plat.py` → `evaluasi.py` → `aplikasi.py`); tabel hasil disalin dari `hasil/ringkasan.md` dan `hasil/ocr_ablasi.md` dengan pembahasan singkat apakah pengolahan klasik membantu; keterbatasan (D2 tanpa motor dan plat terlalu kecil, D1 kebanyakan close-up, konfigurasi terbaik dipilih pada data uji, label dibuat Claude lalu diperiksa pengguna, hasil pasangan mirip D1–D2 dari Task 5); alasan bila EasyOCR diganti; atribusi CC BY 4.0 ketiga dataset (URL dari masing-masing `data.yaml`) dan model (Ultralytics YOLO11, EasyOCR).
- [ ] **Step 2:** Periksa setiap perintah di README benar-benar jalan dari root proyek.
- [ ] **Step 3: Checkpoint akhir** — `.venv/bin/python -m pytest -q` lulus semua.
