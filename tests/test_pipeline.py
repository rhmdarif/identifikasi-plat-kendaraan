import pytest
import json

import numpy as np

from scripts.baca_plat import Bacaan
from scripts.kotak import Kotak
from scripts.olah_plat import LANGKAH
from scripts.pipeline import Analis, ke_rgb, muat_konfigurasi


class TiruanKendaraan:
    def __init__(self, daftar):
        self.daftar = daftar

    def deteksi(self, rgb, conf=0.25, imgsz=None):
        return self.daftar


TiruanPlat = TiruanKendaraan


class TiruanPembaca:
    def __init__(self, bacaan):
        self.bacaan = bacaan
        self.masukan = None

    def baca(self, gambar, rapikan=True):
        self.masukan = gambar
        return self.bacaan


def test_ke_rgb():
    assert ke_rgb(np.zeros((5, 5), np.uint8)).shape == (5, 5, 3)
    assert ke_rgb(np.zeros((5, 5, 4), np.uint8)).shape == (5, 5, 3)
    assert ke_rgb(np.zeros((5, 5, 3), np.uint8)).dtype == np.uint8


def test_analisis_lengkap():
    a = Analis(TiruanKendaraan([Kotak(0, 0, 200, 150, 0.9, "Mobil")]),
               TiruanPlat([Kotak(80, 110, 120, 125, 0.8, "plat")]),
               TiruanPembaca(Bacaan("B1234XYZ", "B 1234 XYZ", 0.9)), langkah=[])
    h = a.analisis(np.full((150, 200, 3), (200, 30, 30), np.uint8))
    assert (h.jenis, h.plat, h.yakin_plat) == ("Mobil", "B 1234 XYZ", True)
    assert h.warna.nama == "Merah" and h.gambar_berkotak.shape == (150, 200, 3)


def test_analisis_tanpa_kendaraan():
    a = Analis(TiruanKendaraan([]), TiruanPlat([Kotak(10, 10, 50, 25, 0.8, "plat")]),
               TiruanPembaca(Bacaan("H4637", "H 4637", 0.7)), langkah=[])
    h = a.analisis(np.zeros((60, 80, 3), np.uint8))
    assert h.jenis == "tidak terdeteksi" and h.warna is None and h.plat == "H 4637"


def test_analisis_tanpa_plat():
    a = Analis(TiruanKendaraan([]), TiruanPlat([]), TiruanPembaca(None), langkah=[])
    h = a.analisis(np.zeros((60, 80, 3), np.uint8))
    assert h.plat is None and h.plat_mentah == "" and not h.yakin_plat and h.tahapan_plat == []


def test_plat_skor_rendah_tidak_yakin():
    a = Analis(TiruanKendaraan([]), TiruanPlat([Kotak(10, 10, 50, 25, 0.8, "plat")]),
               TiruanPembaca(Bacaan("B1234XYZ", "B 1234 XYZ", 0.3)), langkah=[])
    assert not a.analisis(np.zeros((60, 80, 3), np.uint8)).yakin_plat


def test_pembaca_menerima_tahap_terakhir():
    pembaca = TiruanPembaca(Bacaan("", None, 0.0))
    a = Analis(TiruanKendaraan([]), TiruanPlat([Kotak(10, 10, 50, 25, 0.8, "plat")]),
               pembaca, langkah=["grayscale", "perbesar"])
    h = a.analisis(np.zeros((60, 80, 3), np.uint8))
    assert pembaca.masukan.shape[0] == 96 and len(h.tahapan_plat) == 3


def test_muat_konfigurasi(tmp_path):
    assert muat_konfigurasi(str(tmp_path / "tidak_ada.json")) == list(LANGKAH)
    p = tmp_path / "k.json"
    p.write_text(json.dumps({"langkah": ["grayscale"]}))
    assert muat_konfigurasi(str(p)) == ["grayscale"]


def test_warna_memakai_seimbang_putih():
    # Mobil abu-abu netral yang terekam dengan rona biru kamera di seluruh foto.
    g = np.zeros((150, 200, 3), np.uint8)
    g[:] = (70, 85, 120)
    a = Analis(TiruanKendaraan([Kotak(0, 0, 200, 150, 0.9, "Mobil")]), TiruanPlat([]), TiruanPembaca(None), langkah=[])
    assert a.analisis(g).warna.nama in {"Abu-abu", "Putih"}


def test_label_plat_di_gambar_ditandai_bila_tidak_yakin():
    a = Analis(TiruanKendaraan([]), TiruanPlat([Kotak(10, 10, 50, 25, 0.8, "plat")]),
               TiruanPembaca(Bacaan("BG1224YC", "BG 1224 YC", 0.49)), langkah=[])
    from scripts import pipeline
    assert pipeline.teks_label_plat(a.analisis(np.zeros((60, 80, 3), np.uint8))) == "BG 1224 YC (?)"


def test_label_plat_di_gambar_yakin_tanpa_tanda():
    a = Analis(TiruanKendaraan([]), TiruanPlat([Kotak(10, 10, 50, 25, 0.8, "plat")]),
               TiruanPembaca(Bacaan("BG1224YC", "BG 1224 YC", 0.9)), langkah=[])
    from scripts import pipeline
    assert pipeline.teks_label_plat(a.analisis(np.zeros((60, 80, 3), np.uint8))) == "BG 1224 YC"


class TiruanPlatHanyaDiPotongan:
    """Tidak menemukan plat di foto penuh (200x150), menemukan di potongan kendaraan yang diperbesar."""

    def __init__(self):
        self.ukuran = []

    def deteksi(self, rgb):
        self.ukuran.append(rgb.shape[:2])
        if rgb.shape[:2] == (150, 200):
            return []
        h, w = rgb.shape[:2]
        return [Kotak(0.25 * w, 0.5 * h, 0.75 * w, 0.75 * h, 0.8, "plat")]


def test_plat_dicari_ulang_di_potongan_kendaraan():
    dp = TiruanPlatHanyaDiPotongan()
    a = Analis(TiruanKendaraan([Kotak(100, 50, 180, 130, 0.9, "Motor")]), dp,
               TiruanPembaca(Bacaan("B1234XYZ", "B 1234 XYZ", 0.9)), langkah=[])
    h = a.analisis(np.zeros((150, 200, 3), np.uint8))
    assert len(dp.ukuran) == 2 and max(dp.ukuran[1]) == 640
    k = h.kotak_plat
    assert (k.x1, k.y1, k.x2, k.y2) == pytest.approx((120, 90, 160, 110), abs=0.5)
    assert h.plat == "B 1234 XYZ"


def test_tidak_cari_ulang_bila_plat_sudah_ditemukan():
    dp = TiruanPlatHanyaDiPotongan()
    dp.deteksi = lambda rgb, _d=dp: (_d.ukuran.append(rgb.shape[:2]) or [Kotak(10, 10, 50, 25, 0.8, "plat")])
    a = Analis(TiruanKendaraan([Kotak(0, 0, 200, 150, 0.9, "Mobil")]), dp, TiruanPembaca(Bacaan("", None, 0.0)), langkah=[])
    a.analisis(np.zeros((150, 200, 3), np.uint8))
    assert len(dp.ukuran) == 1


def test_muat_mesin(tmp_path):
    from scripts.pipeline import muat_mesin
    assert muat_mesin(str(tmp_path / "tidak_ada.json")) == "fast-plate-ocr"
    p = tmp_path / "k.json"
    p.write_text(json.dumps({"mesin": "easyocr", "langkah": []}))
    assert muat_mesin(str(p)) == "easyocr"


def test_putar_lalu_kembalikan_titik_ke_asal():
    from scripts.pipeline import kembalikan_kotak, putar
    g = np.zeros((100, 200, 3), np.uint8)
    hasil, M = putar(g, 30)
    assert hasil.shape[0] > 100 and hasil.shape[1] > 200  # kanvas diperluas, sudut tidak terpotong
    x, y = M @ np.array([150.0, 30.0, 1.0])
    k = kembalikan_kotak(Kotak(x - 1, y - 1, x + 1, y + 1, 0.9, "plat"), M)
    assert k.tengah == pytest.approx((150, 30), abs=0.5) and k.skor == 0.9


class TiruanPlatSetelahPanggilan:
    """Tidak menemukan plat pada `gagal` panggilan pertama; lalu menemukan plat 40x20 di tengah gambar."""

    def __init__(self, gagal):
        self.gagal, self.ukuran = gagal, []

    def deteksi(self, rgb):
        self.ukuran.append(rgb.shape[:2])
        if len(self.ukuran) <= self.gagal:
            return []
        h, w = rgb.shape[:2]
        return [Kotak(w / 2 - 20, h / 2 - 10, w / 2 + 20, h / 2 + 10, 0.8, "plat")]


def test_plat_dicari_dengan_putaran_bila_tetap_tidak_ditemukan():
    dp = TiruanPlatSetelahPanggilan(gagal=2)  # foto penuh dan potongan tegak gagal
    pembaca = TiruanPembaca(Bacaan("B3814PBL", "B 3814 PBL", 0.9))
    a = Analis(TiruanKendaraan([Kotak(100, 50, 180, 130, 0.9, "Motor")]), dp, pembaca, langkah=[])
    h = a.analisis(np.zeros((150, 200, 3), np.uint8))
    assert len(dp.ukuran) == 2 + 4 and h.plat == "B 3814 PBL"  # semua sudut dicoba
    assert h.kotak_plat.tengah == pytest.approx((140, 90), abs=2)  # tengah kendaraan di foto asli
    assert pembaca.masukan.shape[:2] == (20, 40)  # OCR menerima potongan dari gambar yang sudah diputar


def test_tidak_ada_plat_sama_sekali_tetap_aman():
    dp = TiruanPlatSetelahPanggilan(gagal=99)
    a = Analis(TiruanKendaraan([Kotak(100, 50, 180, 130, 0.9, "Motor")]), dp, TiruanPembaca(None), langkah=[])
    h = a.analisis(np.zeros((150, 200, 3), np.uint8))
    assert h.kotak_plat is None and h.plat is None and len(dp.ukuran) == 2 + 4


class TiruanPlatSkorNaik:
    """Plat palsu berskor rendah pada sudut pertama, plat berskor tinggi pada sudut berikutnya."""

    def __init__(self):
        self.ukuran = []

    def deteksi(self, rgb):
        self.ukuran.append(rgb.shape[:2])
        n = len(self.ukuran)
        if n <= 2:
            return []
        h, w = rgb.shape[:2]
        if n == 3:
            return [Kotak(0, 0, 30, 10, 0.35, "plat")]  # artefak di tepi kanvas
        return [Kotak(w / 2 - 20, h / 2 - 10, w / 2 + 20, h / 2 + 10, 0.4 + 0.1 * n, "plat")]


def test_putaran_pilih_skor_tertinggi_dari_semua_sudut():
    dp = TiruanPlatSkorNaik()
    a = Analis(TiruanKendaraan([Kotak(100, 50, 180, 130, 0.9, "Motor")]), dp,
               TiruanPembaca(Bacaan("B3814PBL", "B 3814 PBL", 0.9)), langkah=[])
    h = a.analisis(np.zeros((150, 200, 3), np.uint8))
    assert h.kotak_plat.skor == pytest.approx(1.0) and h.kotak_plat.tengah == pytest.approx((140, 90), abs=2)


def test_putar_mengisi_tepi_dengan_warna_polos():
    from scripts.pipeline import putar
    g = np.zeros((100, 200, 3), np.uint8)
    g[:, :100] = 255
    hasil, _ = putar(g, 30)
    assert tuple(hasil[0, 0]) == (114, 114, 114)


def test_cara_plat_foto():
    a = Analis(TiruanKendaraan([Kotak(0, 0, 200, 150, 0.9, "Mobil")]), TiruanPlat([Kotak(80, 110, 120, 125, 0.8, "plat")]),
               TiruanPembaca(Bacaan("B1234XYZ", "B 1234 XYZ", 0.9)), langkah=[])
    h = a.analisis(np.zeros((150, 200, 3), np.uint8))
    assert (h.cara_plat, h.sudut_plat, h.jumlah_kendaraan) == ("foto", 0.0, 1)


def test_cara_plat_potongan():
    a = Analis(TiruanKendaraan([Kotak(100, 50, 180, 130, 0.9, "Motor"), Kotak(0, 0, 10, 10, 0.5, "Mobil")]),
               TiruanPlatHanyaDiPotongan(), TiruanPembaca(Bacaan("B1234XYZ", "B 1234 XYZ", 0.9)), langkah=[])
    h = a.analisis(np.zeros((150, 200, 3), np.uint8))
    assert (h.cara_plat, h.sudut_plat, h.jumlah_kendaraan) == ("potongan", 0.0, 2)


def test_cara_plat_putar():
    a = Analis(TiruanKendaraan([Kotak(100, 50, 180, 130, 0.9, "Motor")]), TiruanPlatSetelahPanggilan(gagal=2),
               TiruanPembaca(Bacaan("B3814PBL", "B 3814 PBL", 0.9)), langkah=[])
    h = a.analisis(np.zeros((150, 200, 3), np.uint8))
    assert (h.cara_plat, h.sudut_plat) == ("putar", 15)


def test_cara_plat_tidak():
    a = Analis(TiruanKendaraan([Kotak(100, 50, 180, 130, 0.9, "Motor")]), TiruanPlatSetelahPanggilan(gagal=99),
               TiruanPembaca(None), langkah=[])
    assert a.analisis(np.zeros((150, 200, 3), np.uint8)).cara_plat == "tidak"


class TiruanPengenalWarna:
    def __init__(self):
        self.masukan = None

    def kenali(self, rgb, jenis):
        from scripts.warna import HasilWarna
        self.masukan = (rgb.shape, jenis)
        return HasilWarna("Biru", (40, 80, 200), 0.9, [], metode="clip")


def test_pipeline_memakai_pengenal_warna_bila_ada():
    p = TiruanPengenalWarna()
    a = Analis(TiruanKendaraan([Kotak(10, 20, 110, 80, 0.9, "Mobil")]), TiruanPlat([]), TiruanPembaca(None),
               langkah=[], pengenal_warna=p)
    h = a.analisis(np.zeros((150, 200, 3), np.uint8))
    assert h.warna.nama == "Biru" and p.masukan == ((60, 100, 3), "Mobil")



class TiruanKendaraanGelap:
    """Tidak menemukan kendaraan pada foto asli; menemukannya pada foto yang dicerahkan dengan ambang rendah."""

    def __init__(self):
        self.panggilan = []

    def deteksi(self, rgb, conf=0.25, imgsz=None):
        self.panggilan.append((float(rgb.mean()), conf))
        return [Kotak(10, 10, 60, 60, 0.12, "Motor")] if conf < 0.25 else []


def test_perjelas_gelap_menaikkan_kecerahan():
    from scripts.pipeline import perjelas_gelap
    g = np.zeros((60, 80, 3), np.uint8)
    g[20:40, 20:60] = 40
    assert perjelas_gelap(g).mean() > g.mean() and perjelas_gelap(g).shape == g.shape


def test_kendaraan_dicari_ulang_pada_foto_dicerahkan():
    from scripts.pipeline import AMBANG_KENDARAAN_CADANGAN
    dk = TiruanKendaraanGelap()
    g = np.zeros((80, 100, 3), np.uint8)
    g[20:60, 20:80] = 30
    h = Analis(dk, TiruanPlat([]), TiruanPembaca(None), langkah=[]).analisis(g)
    assert h.jenis == "Motor" and h.kendaraan_dicerahkan
    assert dk.panggilan[-1][1] == AMBANG_KENDARAAN_CADANGAN == 0.10 and dk.panggilan[-1][0] > dk.panggilan[0][0]


def test_kendaraan_langsung_ditemukan_tidak_dicerahkan():
    a = Analis(TiruanKendaraan([Kotak(0, 0, 50, 50, 0.9, "Mobil")]), TiruanPlat([]), TiruanPembaca(None), langkah=[])
    assert not a.analisis(np.zeros((60, 80, 3), np.uint8)).kendaraan_dicerahkan


class TiruanKendaraanDekat:
    """Kendaraan close-up: hanya ditemukan bila foto diinferensi pada ukuran kecil (320 px)."""

    def __init__(self):
        self.panggilan = []

    def deteksi(self, rgb, conf=0.25, imgsz=None):
        self.panggilan.append((conf, imgsz))
        return [Kotak(5, 5, 70, 55, 0.71, "Motor")] if imgsz == 320 else []


def test_kendaraan_dicari_ulang_pada_ukuran_kecil_sebelum_dicerahkan():
    from scripts.pipeline import UKURAN_KECIL
    dk = TiruanKendaraanDekat()
    h = Analis(dk, TiruanPlat([]), TiruanPembaca(None), langkah=[]).analisis(np.zeros((60, 80, 3), np.uint8))
    assert UKURAN_KECIL == 320 and dk.panggilan == [(0.25, None), (0.25, 320)]
    assert h.jenis == "Motor" and h.kendaraan_diperkecil and not h.kendaraan_dicerahkan


def test_kendaraan_langsung_ditemukan_tidak_diperkecil():
    a = Analis(TiruanKendaraan([Kotak(0, 0, 50, 50, 0.9, "Mobil")]), TiruanPlat([]), TiruanPembaca(None), langkah=[])
    assert not a.analisis(np.zeros((60, 80, 3), np.uint8)).kendaraan_diperkecil
