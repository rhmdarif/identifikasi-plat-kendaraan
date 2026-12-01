"""Menyusun data/ dari dataset/ (dataset asli tidak diubah).

- data/plat/        : D1 (+ latih/validasi D2) dengan label kotak, kelas tunggal "plat"
- data/uji_d2/      : foto uji D2 (suasana gerbang) untuk evaluasi jenis & warna
- data/uji_motor/   : 40 foto motor asli dari DM untuk evaluasi jenis & warna motor
- data/label_uji.csv: kerangka label uji (diisi tangan, tidak pernah ditimpa)
"""
import csv
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

AKAR = Path(__file__).resolve().parent.parent
D1 = AKAR / "dataset" / "Plat nomor kendaraan Indonesia.v2i.yolov8"
D2 = AKAR / "dataset" / "License-Plate-Indonesia.v1i.yolov8"
DM = AKAR / "dataset" / "indonesian motorcycle plate.v1-plat.yolov8"
DATA = AKAR / "data"
JUMLAH_MOTOR = 40


def poligon_ke_kotak(baris: str) -> str:
    """Satu baris label YOLO (poligon atau kotak) -> "0 cx cy w h"."""
    angka = [float(x) for x in baris.split()[1:]]
    if len(angka) == 4:
        cx, cy, w, h = angka
    else:
        xs, ys = angka[0::2], angka[1::2]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        w, h = max(xs) - min(xs), max(ys) - min(ys)
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def nama_asli(nama_file: str) -> str:
    if ".rf." in nama_file:
        return nama_file.split(".rf.")[0]
    return Path(nama_file).stem


# Sumber data detektor plat: D1 penuh + split latih/validasi D2 (plat kecil di foto gerbang).
# Uji tetap hanya D1 agar angka deteksi & OCR sebanding; uji D2 dipakai untuk jenis/warna.
SUMBER_PLAT = {"train": (D1, D2), "valid": (D1, D2), "test": (D1,)}


def _siapkan_plat() -> dict[str, int]:
    jumlah = {}
    for split, sumber_split in SUMBER_PLAT.items():
        gambar_tujuan = DATA / "plat" / split / "images"
        label_tujuan = DATA / "plat" / split / "labels"
        if gambar_tujuan.parent.exists():
            shutil.rmtree(gambar_tujuan.parent)
        gambar_tujuan.mkdir(parents=True)
        label_tujuan.mkdir(parents=True)
        n = 0
        for ds in sumber_split:
            for g in sorted((ds / split / "images").glob("*.jpg")):
                shutil.copy2(g, gambar_tujuan / g.name)
                sumber = ds / split / "labels" / (g.stem + ".txt")
                baris = [b for b in sumber.read_text().splitlines() if b.strip()] if sumber.exists() else []
                (label_tujuan / (g.stem + ".txt")).write_text(
                    "\n".join(poligon_ke_kotak(b) for b in baris) + ("\n" if baris else ""))
                n += 1
        jumlah[split] = n
    (DATA / "plat" / "data.yaml").write_text(
        f"path: {DATA / 'plat'}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        "nc: 1\nnames: [\"plat\"]\n")
    return jumlah


def _siapkan_uji_d2() -> list[Path]:
    tujuan = DATA / "uji_d2"
    tujuan.mkdir(parents=True, exist_ok=True)
    hasil = []
    for g in sorted((D2 / "test" / "images").glob("*.jpg")):
        shutil.copy2(g, tujuan / g.name)
        hasil.append(tujuan / g.name)
    return hasil


def _siapkan_uji_motor() -> list[Path]:
    tujuan = DATA / "uji_motor"
    tujuan.mkdir(parents=True, exist_ok=True)
    per_asli = {}
    for g in sorted((DM / "train" / "images").glob("*.jpg")):
        per_asli.setdefault(nama_asli(g.name), g)
    terpilih = random.Random(42).sample(sorted(per_asli), JUMLAH_MOTOR)
    hasil = []
    for nama in sorted(terpilih):
        shutil.copy2(per_asli[nama], tujuan / f"{nama}.jpg")
        hasil.append(tujuan / f"{nama}.jpg")
    return hasil


def _ahash(path: Path) -> np.ndarray:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    kecil = cv2.resize(g, (8, 8), interpolation=cv2.INTER_AREA)
    return (kecil > kecil.mean()).flatten()


def _pasangan_mirip(a: list[Path], b: list[Path], batas: int = 5) -> list[tuple[str, str]]:
    ha = [(p, _ahash(p)) for p in a]
    hb = [(p, _ahash(p)) for p in b]
    return [(p.name, q.name) for p, x in ha for q, y in hb if int((x != y).sum()) <= batas]


def _tulis_kerangka_label(d1: list[Path], d2: list[Path], dm: list[Path]) -> bool:
    path = DATA / "label_uji.csv"
    if path.exists():
        print(f"PERINGATAN: {path} sudah ada, tidak ditimpa.")
        return False
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "sumber", "jenis", "warna", "plat", "catatan"])
        for sumber, daftar in (("D1", d1), ("D2", d2), ("DM", dm)):
            for p in daftar:
                w.writerow([p.relative_to(AKAR).as_posix(), sumber, "", "", "", ""])
    return True


def main() -> None:
    jumlah = _siapkan_plat()
    print("data/plat:", jumlah)
    d2 = _siapkan_uji_d2()
    print("data/uji_d2:", len(d2))
    dm = _siapkan_uji_motor()
    print("data/uji_motor:", len(dm))
    d1_uji = sorted((DATA / "plat" / "test" / "images").glob("*.jpg"))
    if _tulis_kerangka_label(d1_uji, d2, dm):
        print("data/label_uji.csv:", len(d1_uji) + len(d2) + len(dm), "baris")
    semua_d1 = sorted(D1.glob("*/images/*.jpg"))
    mirip = _pasangan_mirip(semua_d1, d2)
    print(f"Pasangan mirip D1-D2 (aHash, Hamming <= 5): {len(mirip)}")
    for a, b in mirip:
        print(f"  {a}  ~  {b}")


if __name__ == "__main__":
    main()
