import pytest

from scripts.format_plat import normalisasi, rapikan_plat


@pytest.mark.parametrize("masuk,keluar", [
    ("B1234XYZ", "B 1234 XYZ"), ("b 1234 xyz", "B 1234 XYZ"), ("B-1234-XYZ", "B 1234 XYZ"),
    ("8 1234 XYZ", "B 1234 XYZ"), ("H4637ANC", "H 4637 ANC"), ("AB5O66VT", "AB 5066 VT"),
    ("H4637", "H 4637"), ("DK 12 A", "DK 12 A"),
])
def test_rapikan_plat(masuk, keluar):
    assert rapikan_plat(masuk) == keluar


@pytest.mark.parametrize("masuk", ["", "9999", "ABC1234XYZ", "B99999XYZ", "B1234WXYZ"])
def test_rapikan_plat_tidak_cocok(masuk):
    assert rapikan_plat(masuk) is None


def test_normalisasi():
    assert normalisasi(" b-12 x.y ") == "B12XY"
