import cv2
import numpy as np
import pytest

from scripts.olah_plat import LANGKAH, TINGGI, olah, perkiraan_sudut


def plat_sintetis(h=40, w=120):
    g = np.full((h, w, 3), 30, np.uint8)
    cv2.putText(g, "B1234", (5, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (240, 240, 240), 2)
    return g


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


def test_perkiraan_sudut_gambar_polos():
    assert perkiraan_sudut(np.zeros((20, 50), np.uint8)) == 0


def test_olah_plat_sangat_kecil():
    out = olah(np.zeros((4, 10, 3), np.uint8), list(LANGKAH))
    assert out[2][1].shape[0] == TINGGI and len(out) == 1 + len(LANGKAH)


def test_nama_tampilan():
    nama = [n for n, _ in olah(plat_sintetis(), list(LANGKAH))]
    assert nama == ["Asli", "Grayscale", "Perbesar", "CLAHE", "Diluruskan", "Threshold Otsu",
                    "Tanpa baris masa berlaku"]


def test_langkah_tidak_dikenal():
    with pytest.raises(ValueError):
        olah(plat_sintetis(), ["blur"])


@pytest.mark.parametrize("miring", [10, -12])
def test_luruskan_membuat_datar(miring):
    g = np.zeros((200, 300, 3), np.uint8)
    kotak = cv2.boxPoints(((150, 100), (200, 60), miring)).astype(np.int32)
    cv2.fillPoly(g, [kotak], (255, 255, 255))
    lurus = olah(g, ["luruskan"])[-1][1]
    assert abs(perkiraan_sudut(lurus)) < 2


def test_perbesar_tidak_mengecilkan_potongan_besar():
    # Potongan plat D1 median ~690 px tingginya; "perbesar" tidak boleh menjadi pengecilan 7x.
    besar = np.zeros((300, 900, 3), np.uint8)
    assert olah(besar, ["perbesar"])[-1][1].shape[:2] == (300, 900)
