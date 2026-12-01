"""Melatih detektor plat (YOLO11n) pada data/plat dan menulis hasil uji ke hasil/deteksi_plat.md."""
import shutil
from pathlib import Path

from ultralytics import YOLO

AKAR = Path(__file__).resolve().parent.parent


def main() -> None:
    model = YOLO(str(AKAR / "model" / "yolo11n.pt"))
    model.train(data=str(AKAR / "data" / "plat" / "data.yaml"), epochs=80, imgsz=640, batch=16,
                patience=20, seed=0, project=str(AKAR / "model" / "latihan"), name="plat",
                exist_ok=True, verbose=False)
    terbaik = AKAR / "model" / "latihan" / "plat" / "weights" / "best.pt"
    shutil.copy2(terbaik, AKAR / "model" / "plat.pt")
    m = YOLO(str(AKAR / "model" / "plat.pt")).val(
        data=str(AKAR / "data" / "plat" / "data.yaml"), split="test", imgsz=640,
        project=str(AKAR / "model" / "latihan"), name="uji", exist_ok=True, verbose=False)
    b = m.box
    teks = (
        "# Deteksi plat (YOLO11n dilatih pada D1 + latih/validasi D2; data uji D1, 59 foto)\n\n"
        "| Precision | Recall | mAP50 | mAP50-95 |\n|---|---|---|---|\n"
        f"| {b.mp:.3f} | {b.mr:.3f} | {b.map50:.3f} | {b.map:.3f} |\n"
    )
    (AKAR / "hasil").mkdir(exist_ok=True)
    (AKAR / "hasil" / "deteksi_plat.md").write_text(teks)
    print(teks)


if __name__ == "__main__":
    main()
