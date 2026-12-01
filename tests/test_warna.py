import numpy as np
import pytest

from scripts.kotak import Kotak
from scripts.warna import area_sampel, nama_warna, warna_dominan


@pytest.mark.parametrize("rgb,nama", [
    ((0, 0, 0), "Hitam"), ((255, 255, 255), "Putih"), ((128, 128, 128), "Abu-abu"),
    ((200, 30, 30), "Merah"), ((30, 60, 200), "Biru"), ((30, 160, 60), "Hijau"),
    ((230, 200, 30), "Kuning"), ((110, 70, 40), "Coklat"), ((190, 190, 195), "Abu-abu"),
])
def test_nama_warna(rgb, nama):
    assert nama_warna(rgb) == nama


def test_warna_dominan_mayoritas_merah():
    g = np.full((100, 100, 3), (128, 128, 128), np.uint8)
    g[:70] = (200, 30, 30)
    h = warna_dominan(g)
    assert h.nama == "Merah" and 0.6 < h.proporsi < 0.8
    assert [n for n, _ in h.tahapan] == ["Area sampel", "Klaster k-means", "Warna dominan"]


def test_warna_dominan_satu_warna_tidak_error():
    h = warna_dominan(np.full((30, 40, 3), (30, 60, 200), np.uint8))
    assert h.nama == "Biru" and h.proporsi == 1.0


def test_area_sampel_mobil():
    a = area_sampel(Kotak(0, 0, 100, 200, 1, "Mobil"), "Mobil")
    assert (a.x1, a.y1, a.x2, a.y2) == (20, 70, 80, 170)


def test_area_sampel_motor():
    a = area_sampel(Kotak(0, 0, 100, 200, 1, "Motor"), "Motor")
    assert (a.x1, a.y1, a.x2, a.y2) == (25, 90, 75, 180)


def test_abu_abu_berona_biru_kamera_tetap_abu_abu():
    assert nama_warna((90, 103, 112)) == "Abu-abu"


def test_seimbangkan_putih_menyamakan_rata_rata_kanal():
    from scripts.warna import seimbangkan_putih
    g = np.zeros((10, 10, 3), np.uint8)
    g[..., 0], g[..., 1], g[..., 2] = 90, 100, 115  # rona biru ringan seperti kamera CCTV
    hasil = seimbangkan_putih(g).reshape(-1, 3).mean(0)
    assert np.ptp(hasil) <= 1


def test_seimbangkan_putih_tidak_menghapus_warna_kuat():
    from scripts.warna import seimbangkan_putih
    merah = np.full((20, 20, 3), (200, 30, 30), np.uint8)
    assert nama_warna(tuple(int(c) for c in seimbangkan_putih(merah)[0, 0])) == "Merah"


def test_seimbangkan_putih_gambar_hitam_tidak_error():
    from scripts.warna import seimbangkan_putih
    assert seimbangkan_putih(np.zeros((4, 4, 3), np.uint8)).max() == 0


# --- CLIP zero-shot ------------------------------------------------------------------------------
from pathlib import Path

ADA_CLIP = Path("model/clip/vit_l_14_laion2b.bin").exists()


def test_grafik_probabilitas():
    from scripts.warna import grafik_probabilitas
    g = grafik_probabilitas({"Hitam": 0.7, "Putih": 0.2, "Merah": 0.1})
    assert g.ndim == 3 and g.shape[2] == 3 and g.shape[0] >= 3 * 20


@pytest.fixture(scope="module")
def pengenal_clip():
    from scripts.warna import PengenalWarnaClip
    return PengenalWarnaClip()


def _potongan_kendaraan(file):
    import cv2
    from scripts.deteksi_kendaraan import DetektorKendaraan
    from scripts.kotak import pilih_utama
    rgb = cv2.cvtColor(cv2.imread(file), cv2.COLOR_BGR2RGB)
    k = pilih_utama(DetektorKendaraan().deteksi(rgb))
    return k.potong(rgb), k.label


def _file_plat(plat):
    import csv
    return [r for r in csv.DictReader(open("data/label_uji.csv")) if r["plat"] == plat][0]["file"]


# Gambar warna polos tanpa kendaraan berada di luar jangkauan CLIP (hasilnya acak), jadi pengujian
# memakai kendaraan asli dari data uji: mobil putih B 17 PSD, mobil hitam BK 1774 RJ, minibus merah (D2).
@pytest.mark.skipif(not ADA_CLIP, reason="model CLIP belum diunduh ke model/clip")
@pytest.mark.parametrize("file,nama", [
    ("plat:B 17 PSD", "Putih"),
    ("plat:BK 1774 RJ", "Hitam"),
    ("data/uji_d2/1657258521.rf.0cd0f4f11d2885a8ed05522d1c39c6f4.jpg", "Merah"),
])
def test_clip_kendaraan_asli(pengenal_clip, file, nama):
    f = _file_plat(file[5:]) if file.startswith("plat:") else file
    potongan, jenis = _potongan_kendaraan(f)
    h = pengenal_clip.kenali(potongan, jenis)
    assert h.nama == nama and h.metode == "clip" and 0 < h.proporsi <= 1
    assert [n for n, _ in h.tahapan] == ["Potongan kendaraan", "Probabilitas tiap warna"]
