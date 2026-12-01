"""Deteksi kendaraan dengan YOLO11n pretrained COCO (tanpa pelatihan ulang)."""
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from scripts.kotak import Kotak

AKAR = Path(__file__).resolve().parent.parent
KELAS_COCO: dict[int, str] = {2: "Mobil", 3: "Motor", 5: "Bus", 7: "Truk"}


def ukuran_masukan(h: int, w: int) -> int:
    """Ukuran inferensi YOLO: sisi terpanjang dibulatkan ke atas kelipatan 32, dijepit 320-640.

    Foto kecil (mis. D2 416x416) tidak diperbesar ke 640, karena pembesaran menurunkan deteksi.
    """
    sisi = -(-max(h, w) // 32) * 32
    return max(320, min(640, sisi))


def _ke_kotak(hasil, label_dari) -> list[Kotak]:
    daftar = []
    for xyxy, skor, kelas in zip(hasil.boxes.xyxy.tolist(), hasil.boxes.conf.tolist(),
                                 hasil.boxes.cls.tolist()):
        label = label_dari(int(kelas))
        if label is not None:
            daftar.append(Kotak(*xyxy, float(skor), label))
    return daftar


class DetektorKendaraan:
    def __init__(self, bobot: str = str(AKAR / "model" / "yolo11n.pt")):
        self.model = YOLO(bobot)

    def deteksi(self, rgb: np.ndarray, conf: float = 0.25, imgsz: int | None = None) -> list[Kotak]:
        """imgsz None = ukuran otomatis dari `ukuran_masukan`."""
        # Ultralytics menganggap array numpy sebagai BGR.
        hasil = self.model.predict(np.ascontiguousarray(rgb[:, :, ::-1]), conf=conf,
                                   imgsz=imgsz or ukuran_masukan(*rgb.shape[:2]),
                                   classes=list(KELAS_COCO), verbose=False)[0]
        return _ke_kotak(hasil, KELAS_COCO.get)
