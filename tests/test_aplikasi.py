import numpy as np

from scripts.aplikasi import muat_akurasi, ringkasan_html, susun_mendatar, teks_langkah
from scripts.kotak import Kotak
from scripts.pipeline import Hasil
from scripts.warna import HasilWarna

AKURASI = {"plat_yakin": 0.88, "warna_mobil": 0.384, "warna_motor": 0.304}


def hasil(**ubah):
    dasar = dict(jenis="Mobil", skor_jenis=0.9, kotak_kendaraan=Kotak(0, 0, 10, 10, 0.9, "Mobil"),
                 warna=HasilWarna("Merah", (200, 30, 30), 0.7, []),
                 kotak_plat=Kotak(1, 1, 5, 3, 0.8, "plat"), plat="B 1234 XYZ", plat_mentah="B1234XYZ",
                 skor_plat=0.9, yakin_plat=True, tahapan_plat=[], gambar_berkotak=np.zeros((5, 5, 3), np.uint8),
                 cara_plat="foto", sudut_plat=0.0, jumlah_kendaraan=1)
    dasar.update(ubah)
    return Hasil(**dasar)


# --- ringkasan -----------------------------------------------------------------------------------

def test_ringkasan_yakin():
    k = ringkasan_html(hasil(), AKURASI)
    assert 'class="plat"' in k and "B 1234 XYZ" in k and "status-ok" in k and "88%" in k
    assert "periksa" in k.lower() and "Mobil" in k


def test_ringkasan_warna_perkiraan_dengan_akurasi_mobil():
    k = ringkasan_html(hasil(), AKURASI)
    assert "Merah" in k and "perkiraan" in k and "rgb(200, 30, 30)" in k and "38%" in k


def test_ringkasan_warna_motor_pakai_akurasi_motor():
    assert "30%" in ringkasan_html(hasil(jenis="Motor"), AKURASI)


def test_ringkasan_tidak_yakin_tampilkan_mentah():
    k = ringkasan_html(hasil(skor_plat=0.3, yakin_plat=False, plat_mentah="B1Z34XYZ"), AKURASI)
    assert "status-ragu" in k and "B1Z34XYZ" in k and "status-ok" not in k


def test_ringkasan_format_tidak_cocok():
    k = ringkasan_html(hasil(plat=None, plat_mentah="0214 89L7", yakin_plat=False), AKURASI)
    assert "status-ragu" in k and "0214 89L7" in k


def test_ringkasan_tanpa_plat():
    k = ringkasan_html(hasil(plat=None, plat_mentah="", kotak_plat=None, skor_plat=0.0, yakin_plat=False,
                             cara_plat="tidak"), AKURASI)
    assert "status-tidak" in k and "tidak ditemukan" in k.lower()


def test_ringkasan_tanpa_kendaraan():
    k = ringkasan_html(hasil(jenis="tidak terdeteksi", skor_jenis=0.0, kotak_kendaraan=None, warna=None,
                             jumlah_kendaraan=0), AKURASI)
    assert "Kendaraan tidak terdeteksi" in k


def test_ringkasan_tanpa_angka_akurasi():
    k = ringkasan_html(hasil(), {})
    assert "status-ok" in k and "belum diukur" in k


# --- langkah -------------------------------------------------------------------------------------

def test_langkah_empat_judul():
    t = teks_langkah(hasil(), AKURASI, ["grayscale"])
    assert [x.splitlines()[0] for x in t] == ["### ① Deteksi kendaraan", "### ② Mencari plat",
                                              "### ③ Membaca plat", "### ④ Warna kendaraan"]


def test_langkah_plat_diputar():
    t = teks_langkah(hasil(cara_plat="putar", sudut_plat=15.0), AKURASI, ["grayscale"])
    assert "diputar" in t[1] and "15" in t[1]


def test_langkah_plat_di_potongan():
    assert "diskalakan ke 640 px" in teks_langkah(hasil(cara_plat="potongan"), AKURASI, [])[1]


def test_langkah_tanpa_kendaraan():
    t = teks_langkah(hasil(jenis="tidak terdeteksi", skor_jenis=0.0, kotak_kendaraan=None, warna=None,
                           jumlah_kendaraan=0), AKURASI, ["grayscale"])
    assert "tidak ada kendaraan" in t[0].lower() and "tidak dihitung" in t[3].lower()


def test_langkah_tanpa_plat():
    t = teks_langkah(hasil(plat=None, plat_mentah="", kotak_plat=None, skor_plat=0.0, yakin_plat=False,
                           cara_plat="tidak"), AKURASI, ["grayscale"])
    assert "tidak ditemukan" in t[1].lower() and "tidak ada plat" in t[2].lower()


def test_langkah_baca_menyebut_mentah_dan_hasil():
    t = teks_langkah(hasil(), AKURASI, ["grayscale"])
    assert "B1234XYZ" in t[2] and "B 1234 XYZ" in t[2] and "grayscale" in t[2].lower()


def test_langkah_deteksi_menyebut_jumlah_dan_utama():
    t = teks_langkah(hasil(jumlah_kendaraan=3), AKURASI, [])
    assert "3" in t[0] and "Mobil" in t[0] and "terluas" in t[0]


# --- gambar tahapan ------------------------------------------------------------------------------

def test_susun_mendatar_campuran():
    g = susun_mendatar([("Asli", np.zeros((20, 80, 3), np.uint8)), ("Grayscale", np.zeros((96, 400), np.uint8))],
                       tinggi=140)
    assert g.ndim == 3 and g.shape[2] == 3 and g.shape[0] == 26 + 140 and g.shape[1] > 2 * 140


def test_susun_mendatar_kosong():
    assert susun_mendatar([]) is None


def test_muat_akurasi_tanpa_file(tmp_path):
    assert muat_akurasi(str(tmp_path / "tidak_ada.json")) == {}


# --- penjalan (tanpa server) -----------------------------------------------------------------------

class _AnalisTiruan:
    langkah = ["grayscale"]

    def analisis(self, gambar):
        return hasil()


def test_jalankan_tanpa_foto():
    from scripts.aplikasi import buat_penjalan
    keluaran = buat_penjalan(_AnalisTiruan(), AKURASI)(None)
    assert len(keluaran) == 10 and "Unggah atau pilih foto" in keluaran[1]
    assert keluaran[0] is None and all(keluaran[i] is None for i in (3, 5, 7, 9))


def test_jalankan_dengan_foto():
    from scripts.aplikasi import buat_penjalan
    keluaran = buat_penjalan(_AnalisTiruan(), AKURASI)(np.zeros((5, 5, 3), np.uint8))
    assert len(keluaran) == 10 and "B 1234 XYZ" in keluaran[1]
    assert keluaran[2].startswith("### ①") and keluaran[8].startswith("### ④")


def test_plat_tidak_yakin_digambar_ragu():
    k = ringkasan_html(hasil(skor_plat=0.3, yakin_plat=False), AKURASI)
    assert 'class="plat ragu"' in k and 'class="plat"' not in k


# --- perbaikan dari review -----------------------------------------------------------------------

TANPA_APA_APA = dict(jenis="tidak terdeteksi", skor_jenis=0.0, kotak_kendaraan=None, warna=None, jumlah_kendaraan=0,
                     plat=None, plat_mentah="", kotak_plat=None, skor_plat=0.0, yakin_plat=False, cara_plat="tidak")


def test_langkah_dua_tanpa_kendaraan_tidak_mengaku_mencari_di_potongan():
    t = teks_langkah(hasil(**TANPA_APA_APA), AKURASI, ["grayscale"])[1]
    assert "maupun setelah" not in t and "tidak ada kendaraan" in t.lower()


def test_langkah_tiga_menyebut_mesin_yang_dipakai():
    from scripts.aplikasi import buat_penjalan
    keluaran = buat_penjalan(_AnalisTiruan(), AKURASI, mesin="easyocr")(np.zeros((5, 5, 3), np.uint8))
    assert "EasyOCR (OCR umum)" in keluaran[6]
    assert "fast-plate-ocr (OCR khusus plat)" in teks_langkah(hasil(), AKURASI, ["grayscale"])[2]


def test_akurasi_ditulis_sekitar_bukan_plus_minus():
    k = ringkasan_html(hasil(), AKURASI)
    assert "sekitar 88%" in k and "±" not in k


def test_langkah_putar_tidak_menyatakan_sebab_sebagai_fakta():
    t = teks_langkah(hasil(cara_plat="putar", sudut_plat=30.0), AKURASI, [])[1]
    assert "kemungkinan" in t


def test_keluaran_kosong_saat_foto_diganti():
    from scripts.aplikasi import keluaran_kosong
    k = keluaran_kosong("Foto siap")
    assert len(k) == 10 and "Foto siap" in k[1] and k[0] is None and all(k[i] is None for i in (3, 5, 7, 9))



def test_langkah_satu_menyebut_foto_dicerahkan():
    t = teks_langkah(hasil(kendaraan_dicerahkan=True, skor_jenis=0.12), AKURASI, [])[0]
    assert "dicerahkan" in t and "0,10" in t


def test_langkah_empat_menjelaskan_clip():
    w = HasilWarna("Kuning", (235, 200, 30), 0.83, [], metode="clip")
    t = teks_langkah(hasil(warna=w, jenis="Truk"), AKURASI, [])[3]
    assert "CLIP" in t and "Kuning" in t and "83%" in t and "k-means" not in t and "sekitar 38%" in t


def test_langkah_empat_hsv_tetap_dijelaskan():
    t = teks_langkah(hasil(), AKURASI, [])[3]
    assert "k-means" in t


def test_langkah_satu_menyebut_foto_diperkecil():
    t = teks_langkah(hasil(kendaraan_diperkecil=True, skor_jenis=0.71, jenis="Motor"), AKURASI, [])[0]
    assert "320 px" in t and "dicerahkan" not in t
