"""Kotak pembatas (bounding box) dan pemilihan kotak."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Kotak:
    x1: float
    y1: float
    x2: float
    y2: float
    skor: float
    label: str

    @property
    def luas(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def tengah(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def potong(self, gambar: np.ndarray) -> np.ndarray:
        """Potong gambar mengikuti kotak; koordinat dibulatkan dan dijepit ke batas gambar."""
        h, w = gambar.shape[:2]
        x1 = min(max(int(round(self.x1)), 0), w)
        x2 = min(max(int(round(self.x2)), 0), w)
        y1 = min(max(int(round(self.y1)), 0), h)
        y2 = min(max(int(round(self.y2)), 0), h)
        return gambar[y1:y2, x1:x2]


def pilih_utama(daftar: list[Kotak]) -> Kotak | None:
    """Kendaraan utama = kotak dengan luas terbesar."""
    return max(daftar, key=lambda k: k.luas) if daftar else None


def berisi(luar: Kotak, titik: tuple[float, float]) -> bool:
    x, y = titik
    return luar.x1 <= x <= luar.x2 and luar.y1 <= y <= luar.y2
