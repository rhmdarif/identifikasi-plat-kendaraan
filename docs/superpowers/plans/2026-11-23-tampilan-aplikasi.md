# Tampilan Aplikasi yang Lebih Ramah — Rencana Implementasi

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Aplikasi demo menampilkan ringkasan hasil yang besar di atas dan empat langkah analisis bernomor dengan penjelasan dari hasil nyata di bawah.

**Architecture:** `pipeline.Hasil` ditambah tiga field informasi (cara plat ditemukan, sudut, jumlah kendaraan). `aplikasi.py` dipecah menjadi fungsi murni yang menghasilkan HTML/Markdown/gambar (diuji) dan `buat_aplikasi` yang hanya menata komponen Gradio.

**Tech Stack:** Python 3.12, Gradio 6.32, OpenCV, pytest (sudah terpasang).

**Spec:** `docs/superpowers/specs/2026-11-23-tampilan-aplikasi-design.md`

**Catatan repo:** bukan repo git; "Checkpoint" = `.venv/bin/python -m pytest -q` lulus semua.

## Global Constraints

- Semua teks antarmuka berbahasa Indonesia.
- Logika deteksi, OCR, dan warna tidak berubah; hanya informasi tambahan di `Hasil`.
- Status plat: hijau = yakin ("bacaan otomatis — periksa visual", dengan akurasi uji dari `hasil/akurasi_aplikasi.json`), kuning = tidak yakin (+ bacaan mentah), merah = plat tidak ditemukan.
- Warna selalu disebut "perkiraan" dengan akurasi uji.
- Plat digambar latar gelap, huruf putih.
- Tahapan analisis tetap ditampilkan (bagian "Tahapan analisis" terbuka secara bawaan).
- Gradio hanya `127.0.0.1`; aplikasi tetap jalan offline.

## Review Focus

1. Belum ada foto saat tombol Analisis ditekan → pesan ramah, tanpa error. (Task 3, `test_jalankan_tanpa_foto`)
2. Kendaraan tidak terdeteksi → langkah 1 berkata tidak ada kendaraan, langkah 4 berkata warna tidak dihitung. (Task 2, `test_langkah_tanpa_kendaraan`)
3. Plat tidak ditemukan → status merah; langkah 2 dan 3 menjelaskan tidak ada plat; gambar tahapan kosong (`None`). (Task 2, `test_ringkasan_tanpa_plat`, `test_langkah_tanpa_plat`)
4. Plat ditemukan setelah diputar → langkah 2 menyebut sudutnya. (Task 2, `test_langkah_plat_diputar`)
5. Gambar tahapan grayscale dan RGB bercampur, ukuran beragam → satu strip mendatar setinggi tetap. (Task 2, `test_susun_mendatar_*`)

---

### Task 1: Informasi tambahan di `Hasil`

**Files:**
- Modify: `scripts/pipeline.py` (`Hasil`, `Analis._cari_di_kendaraan`, `Analis.analisis`)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces: field baru di `Hasil` (dengan nilai bawaan agar `Hasil(...)` lama di test tetap jalan):
  - `cara_plat: str = "tidak"` — salah satu `"foto"` (ditemukan di foto penuh), `"potongan"` (di potongan kendaraan diperbesar, tegak), `"putar"` (di potongan yang diputar), `"tidak"`.
  - `sudut_plat: float = 0.0` — sudut putar bila `cara_plat == "putar"`.
  - `jumlah_kendaraan: int = 0` — jumlah kotak kendaraan dari detektor.
  - `_cari_di_kendaraan(...) -> tuple[Kotak | None, np.ndarray | None, str, float]` (tambah cara dan sudut).

- [ ] **Step 1: Tulis test yang gagal** (memakai tiruan yang sudah ada di file):

```python
def test_cara_plat_foto():          # TiruanPlat menemukan di foto penuh
    ... assert (h.cara_plat, h.jumlah_kendaraan) == ("foto", 1)
def test_cara_plat_potongan():      # TiruanPlatHanyaDiPotongan
    ... assert h.cara_plat == "potongan" and h.sudut_plat == 0
def test_cara_plat_putar():         # TiruanPlatSetelahPanggilan(gagal=2)
    ... assert h.cara_plat == "putar" and h.sudut_plat == 15
def test_cara_plat_tidak():         # TiruanPlatSetelahPanggilan(gagal=99)
    ... assert h.cara_plat == "tidak"
```

- [ ] **Step 2:** jalankan, pastikan gagal (`AttributeError`).
- [ ] **Step 3:** implementasikan; field baru diletakkan setelah field lama dengan nilai bawaan.
- [ ] **Step 4:** test lulus; **Checkpoint**.

---

### Task 2: Fungsi tampilan murni di `aplikasi.py`

**Files:**
- Modify: `scripts/aplikasi.py` (ganti `kartu_hasil` dan `susun_tahapan`)
- Test: `tests/test_aplikasi.py` (pindahkan pemeriksaan `kartu_hasil` ke `ringkasan_html`)

**Interfaces:**
- Consumes: `Hasil` (Task 1), `muat_akurasi()` (sudah ada), `TIDAK_TERDETEKSI`, `AMBANG_YAKIN`.
- Produces:
  - `ringkasan_html(h: Hasil, akurasi: dict) -> str` — kotak plat (`class="plat"`, teks plat atau bacaan mentah atau "—"), lencana jenis, lencana warna (kotak `rgb(r, g, b)` + "perkiraan" + akurasi), lencana status dengan kelas `status-ok` / `status-ragu` / `status-tidak`.
  - `teks_langkah(h: Hasil, akurasi: dict, langkah: list[str]) -> list[str]` — tepat 4 string Markdown, judul `### ① Deteksi kendaraan`, `### ② Mencari plat`, `### ③ Membaca plat`, `### ④ Warna kendaraan`.
  - `susun_mendatar(tahapan: list[tuple[str, np.ndarray]], tinggi: int = 140) -> np.ndarray | None` — setiap gambar diubah ke RGB, diskalakan ke `tinggi`, diberi label di atasnya (strip 26 px), dipisah celah 8 px; kosong → `None`.
  - `CSS: str` — gaya `.plat`, `.lencana`, `.status-*`.

- [ ] **Step 1: Tulis test yang gagal:**

```python
def test_ringkasan_yakin():  # plat besar, status hijau, akurasi 88%
    k = ringkasan_html(hasil(), {"plat_yakin": 0.88, "warna_mobil": 0.38, "warna_motor": 0.30})
    assert 'class="plat"' in k and "B 1234 XYZ" in k and "status-ok" in k and "88%" in k and "perkiraan" in k
def test_ringkasan_tidak_yakin():  # kuning + bacaan mentah
    assert "status-ragu" in k and "B1Z34XYZ" in k
def test_ringkasan_tanpa_plat():   # merah
    assert "status-tidak" in k and "tidak ditemukan" in k.lower()
def test_ringkasan_tanpa_kendaraan():
    assert "Kendaraan tidak terdeteksi" in k
def test_langkah_empat_judul(): assert [t.splitlines()[0] for t in teks_langkah(...)] == ["### ① Deteksi kendaraan", "### ② Mencari plat", "### ③ Membaca plat", "### ④ Warna kendaraan"]
def test_langkah_plat_diputar(): assert "15" in teks_langkah(hasil(cara_plat="putar", sudut_plat=15), ...)[1] and "diputar" in ...[1]
def test_langkah_tanpa_kendaraan(): assert "tidak ada kendaraan" in t[0].lower() and "tidak dihitung" in t[3].lower()
def test_langkah_tanpa_plat(): assert "tidak ditemukan" in t[1].lower() and "tidak ada plat" in t[2].lower()
def test_langkah_baca_menyebut_mentah_dan_hasil(): assert "B1234XYZ" in t[2] and "B 1234 XYZ" in t[2] and "grayscale" in t[2]
def test_susun_mendatar_campuran():  # (20,80,3) dan (96,400) → tinggi 26+140, 3 kanal
def test_susun_mendatar_kosong(): assert susun_mendatar([]) is None
```

- [ ] **Step 2:** jalankan, pastikan gagal (`ImportError`).
- [ ] **Step 3:** implementasikan; hapus `kartu_hasil` dan `susun_tahapan` beserta test lamanya (isi pemeriksaannya sudah tercakup test baru).
- [ ] **Step 4:** test lulus; **Checkpoint**.

---

### Task 3: Tata letak Gradio, uji jalan, dan README

**Files:**
- Modify: `scripts/aplikasi.py` (`buat_aplikasi`, `jalankan`), `README.md` (bagian aplikasi demo)
- Output: `hasil/tangkapan_aplikasi.png`

**Interfaces:**
- Consumes: semua fungsi Task 2.
- Produces: `jalankan(gambar) -> tuple` dengan urutan keluaran: gambar berkotak, ringkasan HTML, lalu untuk tiap langkah (Markdown, gambar) × 4. Dibuat sebagai fungsi tingkat modul `buat_penjalan(analis, akurasi) -> Callable` agar bisa diuji tanpa server.

- [ ] **Step 1: Test yang gagal:** `test_jalankan_tanpa_foto` — `buat_penjalan(Tiruan, {})(None)` mengembalikan tuple 10 elemen, ringkasan berisi "Unggah atau pilih foto", semua gambar `None`.
- [ ] **Step 2–4:** gagal → implementasikan → lulus.
- [ ] **Step 5:** tata letak sesuai spec: tema `gr.themes.Soft()`, `css=CSS`, judul + petunjuk 2 langkah; baris atas dua kolom (kiri: input, tombol "🔍 Analisis", `gr.Examples`; kanan: gambar berkotak + ringkasan); `gr.Accordion("Tahapan analisis", open=True)` berisi 4 baris (gambar kiri `scale=2`, Markdown kanan `scale=3`).
- [ ] **Step 6:** jalankan aplikasi offline, uji 3 foto lewat API (`gambar-uji` foto 0, satu foto D2 contoh, satu tanpa kendaraan), lalu ambil tangkapan layar penuh dengan agent-browser ke `hasil/tangkapan_aplikasi.png` dan periksa visual.
- [ ] **Step 7:** README bagian cara memakai aplikasi diperbarui (ringkasan + 4 langkah). **Checkpoint**.
