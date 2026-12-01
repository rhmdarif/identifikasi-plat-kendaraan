from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.baca_plat import Bacaan, PembacaPlat, gabung_bacaan


def kotak(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def test_gabung_buang_baris_kecil():
    hasil = [(kotak(60, 0, 50, 40), "1234", 0.9), (kotak(0, 0, 40, 40), "B", 0.8),
             (kotak(120, 0, 50, 38), "XYZ", 0.7), (kotak(40, 50, 40, 12), "0527", 0.99)]
    teks, skor = gabung_bacaan(hasil)
    assert teks == "B 1234 XYZ" and skor == pytest.approx(0.8)


def test_gabung_kosong():
    assert gabung_bacaan([]) == ("", 0.0)


@pytest.mark.skipif(not Path("model/easyocr").exists(), reason="model EasyOCR belum diunduh")
def test_baca_teks_sintetis():
    g = np.full((96, 520, 3), 255, np.uint8)
    cv2.putText(g, "B 1234 XYZ", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    b = PembacaPlat(gpu=False).baca(g)
    assert isinstance(b, Bacaan) and b.teks == "B 1234 XYZ" and b.skor > 0


@pytest.mark.skipif(not Path("model/easyocr").exists(), reason="model EasyOCR belum diunduh")
def test_baca_tanpa_rapikan():
    g = np.full((96, 520, 3), 255, np.uint8)
    cv2.putText(g, "B 1234 XYZ", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    assert PembacaPlat(gpu=False).baca(g, rapikan=False).teks == "B1234XYZ"


def test_gabung_buang_baris_masa_berlaku_yang_cukup_tinggi():
    # Kasus nyata "H 2441 WB": baris tanggal 0926 tingginya 0.75 x baris nomor, tetapi letaknya di bawah.
    hasil = [(kotak(0, 10, 60, 160), "H", 0.9), (kotak(80, 0, 200, 178), "2441", 0.8),
             (kotak(300, 5, 120, 153), "WB", 0.9), (kotak(250, 190, 150, 133), "0926", 1.0)]
    teks, _ = gabung_bacaan(hasil)
    assert teks == "H 2441 WB"


ADA_MODEL_KHUSUS = Path("model/fast_plate_ocr/cct_s_v2_global.onnx").exists()


def potongan_label_d1(nama_awal):
    from scripts.evaluasi import kotak_label_terluas
    f = sorted(Path("data/plat/test/images").glob(nama_awal + "*"))[0]
    rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
    lab = Path(str(f).replace("/images/", "/labels/")).with_suffix(".txt")
    return kotak_label_terluas(lab, rgb.shape[1], rgb.shape[0]).potong(rgb)


@pytest.mark.skipif(not ADA_MODEL_KHUSUS, reason="model fast-plate-ocr belum disalin ke model/")
def test_pembaca_khusus_plat_d1():
    from scripts.baca_plat import PembacaPlatKhusus
    b = PembacaPlatKhusus().baca(potongan_label_d1("plat-105-"))
    assert b.teks == "H 2169 QB" and 0 < b.skor <= 1


@pytest.mark.skipif(not ADA_MODEL_KHUSUS, reason="model fast-plate-ocr belum disalin ke model/")
def test_pembaca_khusus_terima_grayscale():
    from scripts.baca_plat import PembacaPlatKhusus
    abu = cv2.cvtColor(potongan_label_d1("plat-105-"), cv2.COLOR_RGB2GRAY)
    assert PembacaPlatKhusus().baca(abu).teks == "H 2169 QB"


@pytest.mark.skipif(not ADA_MODEL_KHUSUS, reason="model fast-plate-ocr belum disalin ke model/")
def test_pembaca_khusus_tanpa_rapikan():
    from scripts.baca_plat import PembacaPlatKhusus
    assert PembacaPlatKhusus().baca(potongan_label_d1("plat-105-"), rapikan=False).teks == "H2169QB"


class _HasilTiruan:
    def __init__(self, plate, char_probs):
        self.plate, self.char_probs = plate, char_probs


class _ModelTiruan:
    def __init__(self, hasil):
        self.hasil = hasil

    def run(self, gambar, return_confidence=False):
        return [self.hasil]


def test_skor_khusus_abaikan_slot_kosong():
    from scripts.baca_plat import PembacaPlatKhusus
    p = PembacaPlatKhusus.__new__(PembacaPlatKhusus)
    p.model = _ModelTiruan(_HasilTiruan("B12", np.array([0.5, 0.5, 0.5] + [0.99] * 7)))
    b = p.baca(np.zeros((20, 60, 3), np.uint8), rapikan=False)
    assert b.skor == pytest.approx(0.5) and b.teks == "B12"


def test_skor_khusus_pad_di_tengah_dibuang():
    from scripts.baca_plat import PembacaPlatKhusus
    p = PembacaPlatKhusus.__new__(PembacaPlatKhusus)
    p.model = _ModelTiruan(_HasilTiruan("W_1", np.array([0.3, 0.9, 0.6] + [0.99] * 7)))
    b = p.baca(np.zeros((20, 60, 3), np.uint8), rapikan=False)
    assert b.teks_mentah == "W1" and b.skor == pytest.approx(0.45)
