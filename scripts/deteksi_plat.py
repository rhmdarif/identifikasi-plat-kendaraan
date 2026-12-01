"""Deteksi plat dengan YOLO11n yang dilatih ulang pada D1 (model/plat.pt)."""
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from scripts.deteksi_kendaraan import _ke_kotak
from scripts.kotak import Kotak, berisi

AKAR = Path(__file__).resolve().parent.parent


class DetektorPlat:
    def __init__(self, bobot: str = str(AKAR / "model" / "plat.pt")):
        self.model = YOLO(bobot)

    def deteksi(self, rgb: np.ndarray) -> list[Kotak]:
        hasil = self.model.predict(np.ascontiguousarray(rgb[:, :, ::-1]), conf=0.25, verbose=False)[0]
        return _ke_kotak(hasil, lambda _: "plat")


def pilih_plat(plat: list[Kotak], kendaraan: Kotak | None) -> Kotak | None:
    """Plat berskor tertinggi di dalam kendaraan utama; bila tidak ada, berskor tertinggi di foto."""
    if not plat:
        return None
    if kendaraan is not None:
        di_dalam = [p for p in plat if berisi(kendaraan, p.tengah)]
        if di_dalam:
            return max(di_dalam, key=lambda p: p.skor)
    return max(plat, key=lambda p: p.skor)
