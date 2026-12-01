from pathlib import Path

import cv2
import pytest

from scripts.deteksi_kendaraan import KELAS_COCO, DetektorKendaraan
from scripts.deteksi_plat import pilih_plat
from scripts.kotak import Kotak


def test_kelas_coco():
    assert KELAS_COCO == {2: "Mobil", 3: "Motor", 5: "Bus", 7: "Truk"}


def test_pilih_plat_di_dalam_kendaraan():
    mobil = Kotak(0, 0, 100, 100, 0.9, "Mobil")
    luar = Kotak(150, 150, 170, 160, 0.95, "plat")
    dalam = Kotak(40, 80, 60, 90, 0.6, "plat")
    assert pilih_plat([luar, dalam], mobil) is dalam


def test_pilih_plat_tanpa_kendaraan():
    a = Kotak(0, 0, 1, 1, 0.4, "plat")
    b = Kotak(0, 0, 1, 1, 0.8, "plat")
    assert pilih_plat([a, b], None) is b and pilih_plat([], None) is None


def test_pilih_plat_tidak_ada_di_dalam():
    mobil = Kotak(0, 0, 100, 100, 0.9, "Mobil")
    luar = Kotak(150, 150, 170, 160, 0.95, "plat")
    assert pilih_plat([luar], mobil) is luar


@pytest.mark.skipif(not Path("model/yolo11n.pt").exists(), reason="bobot belum diunduh")
def test_detektor_kendaraan_foto_d2():
    foto = sorted(Path("data/uji_d2").glob("*.jpg"))[0]
    hasil = DetektorKendaraan().deteksi(cv2.cvtColor(cv2.imread(str(foto)), cv2.COLOR_BGR2RGB))
    assert hasil and all(k.label in {"Mobil", "Motor", "Bus", "Truk"} for k in hasil)


def test_ukuran_masukan_tidak_memperbesar_foto_kecil():
    from scripts.deteksi_kendaraan import ukuran_masukan
    assert ukuran_masukan(416, 416) == 416
    assert ukuran_masukan(300, 200) == 320
    assert ukuran_masukan(859, 329) == 640
    assert ukuran_masukan(1286, 1932) == 640
    assert ukuran_masukan(500, 450) == 512


FOTO_MOTOR_DEKAT = "gambar-uji/images (15).jpeg"  # NMAX putih close-up; di 640 px dikira "parking meter"


@pytest.mark.skipif(not Path(FOTO_MOTOR_DEKAT).exists(), reason="foto uji pengguna tidak ada")
def test_motor_close_up_terdeteksi_lewat_ukuran_kecil():
    import cv2
    from scripts.deteksi_kendaraan import DetektorKendaraan
    from scripts.pipeline import Analis

    class TanpaPlat:
        def deteksi(self, rgb):
            return []

    rgb = cv2.cvtColor(cv2.imread(FOTO_MOTOR_DEKAT), cv2.COLOR_BGR2RGB)
    h = Analis(DetektorKendaraan(), TanpaPlat(), None, langkah=[]).analisis(rgb)
    assert h.jenis == "Motor" and h.kendaraan_diperkecil and h.skor_jenis > 0.5
