from scripts.siapkan_data import nama_asli, poligon_ke_kotak


def test_poligon_ke_kotak():
    assert poligon_ke_kotak("0 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6") == "0 0.300000 0.400000 0.400000 0.400000"


def test_kotak_tetap_kotak_kelas_nol():
    assert poligon_ke_kotak("1 0.5 0.5 0.2 0.1") == "0 0.500000 0.500000 0.200000 0.100000"


def test_nama_asli():
    assert nama_asli("IMG_5315_JPG.rf.44fe.jpg") == "IMG_5315_JPG"
    assert nama_asli("a.jpg") == "a"


import pytest
from pathlib import Path


@pytest.mark.skipif(not Path("data/plat").exists(), reason="jalankan scripts/siapkan_data.py dulu")
def test_data_plat_gabungan_d1_d2_uji_hanya_d1():
    hitung = lambda s: len(list(Path(f"data/plat/{s}/images").glob("*.jpg")))
    assert hitung("train") == 411 + 1233 and hitung("valid") == 117 + 117 and hitung("test") == 59
    assert not list(Path("data/plat/test/images").glob("1657*"))  # foto D2 tidak masuk uji plat
