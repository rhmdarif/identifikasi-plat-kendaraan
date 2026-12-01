import pytest

from scripts.metrik import akurasi, cer, matriks_kebingungan


def test_cer():
    assert cer("B 1234 XYZ", "B1234XYZ") == 0
    assert cer("B1234XY", "B1234XYZ") == pytest.approx(1 / 8)
    assert cer("", "AB") == 1.0 and cer("", "") == 0.0


def test_akurasi():
    assert akurasi(["a", "b", "c", "d"], ["a", "b", "x", "y"]) == 0.5


def test_matriks_kebingungan():
    m = matriks_kebingungan(["Mobil", "Motor", "Mobil"], ["Mobil", "Mobil", "Mobil"], ["Mobil", "Motor"])
    assert m.loc["Mobil", "Mobil"] == 2 and m.loc["Mobil", "Motor"] == 1
