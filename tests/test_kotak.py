import numpy as np

from scripts.kotak import Kotak, berisi, pilih_utama


def test_luas_dan_tengah():
    k = Kotak(10, 20, 30, 60, 0.9, "Mobil")
    assert k.luas == 800 and k.tengah == (20, 40)


def test_pilih_utama_terluas():
    kecil = Kotak(0, 0, 10, 10, 0.99, "Mobil")
    besar = Kotak(0, 0, 50, 50, 0.3, "Motor")
    assert pilih_utama([kecil, besar]) is besar
    assert pilih_utama([]) is None


def test_potong_dijepit():
    g = np.zeros((100, 200, 3), np.uint8)
    assert Kotak(-5, -5, 50.4, 300, 1, "x").potong(g).shape == (100, 50, 3)


def test_berisi():
    assert berisi(Kotak(0, 0, 10, 10, 1, "x"), (5, 5))
    assert not berisi(Kotak(0, 0, 10, 10, 1, "x"), (15, 5))
