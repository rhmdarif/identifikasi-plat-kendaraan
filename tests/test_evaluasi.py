import numpy as np
import pytest

from scripts.evaluasi import akurasi_aplikasi, konfigurasi_ablasi, kotak_label_terluas, pilih_terbaik, skor_ocr
from scripts.olah_plat import LANGKAH


def test_konfigurasi_ablasi():
    k = konfigurasi_ablasi()
    assert k[0] == ("Tanpa pengolahan", []) and k[-1][1] == list(LANGKAH) and len(k) == len(LANGKAH) + 1
    assert k[1] == ("+ grayscale", ["grayscale"])


def test_skor_ocr():
    s = skor_ocr(["B 1234 XYZ", None, "B1234XY"], ["B 1234 XYZ", "H 1 A", "B 1234 XYZ"])
    assert s["n"] == 3 and s["persis"] == pytest.approx(1 / 3)
    assert s["akurasi_karakter"] == pytest.approx(1 - (0 + 1 + 1 / 8) / 3)


def test_skor_ocr_akurasi_karakter_tidak_negatif():
    assert skor_ocr(["ABCDEFGHIJ"], ["B 1"])["akurasi_karakter"] == 0.0


def test_kotak_label_terluas(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0 0.5 0.5 0.1 0.1\n0 0.5 0.5 0.4 0.2\n")
    k = kotak_label_terluas(p, lebar=100, tinggi=50)
    assert (k.x1, k.y1, k.x2, k.y2) == pytest.approx((30, 20, 70, 30))


def test_pilih_terbaik_seri_pilih_langkah_sedikit():
    baris = [{"konfigurasi": "a", "langkah": ["x", "y"], "rapikan": True, "persis": 0.5},
             {"konfigurasi": "b", "langkah": ["x"], "rapikan": True, "persis": 0.5},
             {"konfigurasi": "c", "langkah": [], "rapikan": False, "persis": 0.9}]
    assert pilih_terbaik(baris)["konfigurasi"] == "b"


def test_akurasi_aplikasi():
    a = akurasi_aplikasi({"Mobil, bus, truk": (0.384, 73), "Motor": (0.304, 23)}, [True, False, False, True])
    assert a == {"warna_mobil": 0.384, "warna_motor": 0.304, "plat_yakin": 0.5}
    assert akurasi_aplikasi({"Mobil, bus, truk": (0.1, 1), "Motor": (0.2, 1)}, [])["plat_yakin"] is None


def test_pilih_terbaik_lintas_mesin():
    baris = [{"mesin": "easyocr", "konfigurasi": "a", "langkah": ["grayscale"], "rapikan": True, "persis": 0.46},
             {"mesin": "fast-plate-ocr", "konfigurasi": "b", "langkah": [], "rapikan": True, "persis": 0.88},
             {"mesin": "fast-plate-ocr", "konfigurasi": "c", "langkah": ["grayscale"], "rapikan": True, "persis": 0.88}]
    t = pilih_terbaik(baris)
    assert t["mesin"] == "fast-plate-ocr" and t["konfigurasi"] == "b"
