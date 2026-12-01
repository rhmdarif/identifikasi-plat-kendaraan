"""Pengolahan citra klasik pada potongan plat sebelum dibaca OCR."""
from collections.abc import Sequence

import cv2
import numpy as np

LANGKAH: tuple[str, ...] = ("grayscale", "perbesar", "clahe", "luruskan", "threshold", "potong_bawah")
TINGGI = 96
BAGIAN_BAWAH = 0.25  # baris masa berlaku pada plat Indonesia

NAMA_TAMPILAN = {
    "grayscale": "Grayscale",
    "perbesar": "Perbesar",
    "clahe": "CLAHE",
    "luruskan": "Diluruskan",
    "threshold": "Threshold Otsu",
    "potong_bawah": "Tanpa baris masa berlaku",
}


def _abu(g: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(g, cv2.COLOR_RGB2GRAY) if g.ndim == 3 else g


def perkiraan_sudut(abu: np.ndarray) -> float:
    """Kemiringan (derajat) dari kontur terbesar hasil Otsu; 0 bila tak terukur atau > 30 derajat."""
    abu = _abu(abu)
    if abu.size == 0 or abu.min() == abu.max():
        return 0.0
    _, biner = cv2.threshold(abu, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kontur, _ = cv2.findContours(biner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not kontur:
        return 0.0
    (_, _), (w, h), sudut = cv2.minAreaRect(max(kontur, key=cv2.contourArea))
    if w < h:  # jadikan sisi panjang sebagai acuan horizontal
        sudut -= 90
    while sudut > 45:
        sudut -= 90
    while sudut < -45:
        sudut += 90
    return 0.0 if abs(sudut) > 30 else float(sudut)


def _perbesar(g: np.ndarray) -> np.ndarray:
    """Perbesar potongan kecil ke tinggi TINGGI; potongan yang sudah lebih tinggi tidak diubah."""
    h, w = g.shape[:2]
    if h >= TINGGI:
        return g
    lebar = max(1, round(w * TINGGI / max(h, 1)))
    return cv2.resize(g, (lebar, TINGGI), interpolation=cv2.INTER_CUBIC)


def _luruskan(g: np.ndarray) -> np.ndarray:
    abu = _abu(g)
    sudut = perkiraan_sudut(abu)
    if sudut == 0:
        return abu
    h, w = abu.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), sudut, 1.0)
    return cv2.warpAffine(abu, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _threshold(g: np.ndarray) -> np.ndarray:
    _, biner = cv2.threshold(_abu(g), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return biner


def _potong_bawah(g: np.ndarray) -> np.ndarray:
    return g[: int(g.shape[0] * (1 - BAGIAN_BAWAH))]


FUNGSI = {
    "grayscale": _abu,
    "perbesar": _perbesar,
    "clahe": lambda g: cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(_abu(g)),
    "luruskan": _luruskan,
    "threshold": _threshold,
    "potong_bawah": _potong_bawah,
}


def olah(rgb: np.ndarray, langkah: Sequence[str]) -> list[tuple[str, np.ndarray]]:
    """Terapkan langkah berurutan; kembalikan semua tahapan, diawali ("Asli", rgb)."""
    tidak_dikenal = [l for l in langkah if l not in FUNGSI]
    if tidak_dikenal:
        raise ValueError(f"Langkah tidak dikenal: {tidak_dikenal}")
    tahapan = [("Asli", rgb)]
    g = rgb
    for l in langkah:
        g = FUNGSI[l](g)
        tahapan.append((NAMA_TAMPILAN[l], g))
    return tahapan
