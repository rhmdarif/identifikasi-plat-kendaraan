"""Membaca teks plat dengan EasyOCR lalu merapikannya ke format plat Indonesia."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.format_plat import normalisasi, rapikan_plat

AKAR = Path(__file__).resolve().parent.parent
HURUF_ANGKA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
RASIO_TINGGI = 0.6
PAD = "_"  # karakter pengisi slot kosong pada fast-plate-ocr  # baris masa berlaku lebih kecil dari baris nomor


def gabung_bacaan(hasil: list) -> tuple[str, float]:
    """Gabungkan kotak teks EasyOCR pada baris nomor, urut dari kiri.

    Baris nomor = baris kotak tertinggi. Kotak lain dipakai bila titik tengah vertikalnya berada di
    dalam rentang tinggi kotak tersebut dan tingginya >= RASIO_TINGGI kali kotak tertinggi;
    baris masa berlaku (di bawah, lebih kecil) dan bintik kecil terbuang.
    """
    if not hasil:
        return "", 0.0
    rentang = [(min(p[1] for p in k), max(p[1] for p in k)) for k, _, _ in hasil]
    tinggi = [y2 - y1 for y1, y2 in rentang]
    acuan_y1, acuan_y2 = rentang[int(np.argmax(tinggi))]
    batas = RASIO_TINGGI * max(tinggi)
    dipakai = [(min(p[0] for p in k), t, c)
               for (k, t, c), (y1, y2), ti in zip(hasil, rentang, tinggi)
               if ti >= batas and acuan_y1 <= (y1 + y2) / 2 <= acuan_y2]
    dipakai.sort(key=lambda x: x[0])
    teks = " ".join(t for _, t, _ in dipakai)
    return teks, float(np.mean([c for _, _, c in dipakai]))


@dataclass
class Bacaan:
    teks_mentah: str
    teks: str | None
    skor: float


class PembacaPlat:
    def __init__(self, gpu: bool = True):
        import easyocr

        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False,
                                     model_storage_directory=str(AKAR / "model" / "easyocr"),
                                     download_enabled=False)

    def baca(self, gambar: np.ndarray, rapikan: bool = True) -> Bacaan:
        mentah, skor = gabung_bacaan(self.reader.readtext(gambar, allowlist=HURUF_ANGKA))
        teks = rapikan_plat(mentah) if rapikan else (normalisasi(mentah) or None)
        return Bacaan(mentah, teks, skor)


class PembacaPlatKhusus:
    """OCR khusus plat nomor: fast-plate-ocr, model global cct-s-v2 (dilatih termasuk plat Indonesia).

    Model membaca seluruh potongan plat sekaligus (bukan per kotak teks), sehingga baris masa
    berlaku tidak ikut terbaca. Skor = rata-rata probabilitas tiap karakter.
    """

    def __init__(self, folder: str = str(AKAR / "model" / "fast_plate_ocr")):
        from fast_plate_ocr import LicensePlateRecognizer

        self.model = LicensePlateRecognizer(
            onnx_model_path=str(Path(folder) / "cct_s_v2_global.onnx"),
            plate_config_path=str(Path(folder) / "cct_s_v2_global_plate_config.yaml"),
            device="auto")

    def baca(self, gambar: np.ndarray, rapikan: bool = True) -> Bacaan:
        import cv2

        rgb = cv2.cvtColor(gambar, cv2.COLOR_GRAY2RGB) if gambar.ndim == 2 else gambar
        hasil = self.model.run(np.ascontiguousarray(rgb), return_confidence=True)[0]
        # char_probs selalu 10 slot; hanya slot yang berisi karakter (bukan pad "_") yang dihitung.
        probs = [] if hasil.char_probs is None else list(hasil.char_probs)[: len(hasil.plate)]
        pakai = [float(pr) for c, pr in zip(hasil.plate, probs) if c != PAD]
        mentah = hasil.plate.replace(PAD, "")
        skor = float(np.mean(pakai)) if pakai else 0.0
        teks = rapikan_plat(mentah) if rapikan else (normalisasi(mentah) or None)
        return Bacaan(mentah, teks, skor)
