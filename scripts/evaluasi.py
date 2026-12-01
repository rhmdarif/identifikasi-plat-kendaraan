"""Evaluasi: jenis, warna, ablasi pengolahan plat (tabel utama), dan alur penuh.

Menulis ke hasil/: jenis.*, warna_*.*, ocr_ablasi.*, alur_penuh.*, konfigurasi_terbaik.json,
gagal/*.jpg, ringkasan.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # agar `python scripts/...` bisa impor paket scripts

import json

import cv2
import numpy as np
import pandas as pd

from scripts.format_plat import normalisasi, rapikan_plat
from scripts.kotak import Kotak
from scripts.metrik import akurasi, cer, matriks_kebingungan
from scripts.olah_plat import LANGKAH, olah

AKAR = Path(__file__).resolve().parent.parent
HASIL = AKAR / "hasil"
JENIS = ["Mobil", "Motor", "Bus", "Truk"]
MAKS_GAGAL = 12


def konfigurasi_ablasi() -> list[tuple[str, list[str]]]:
    k = [("Tanpa pengolahan", [])]
    for i, l in enumerate(LANGKAH, 1):
        k.append((f"+ {l}", list(LANGKAH[:i])))
    return k


def skor_ocr(prediksi: list[str | None], acuan: list[str]) -> dict:
    persis = [normalisasi(p or "") == normalisasi(a) for p, a in zip(prediksi, acuan)]
    galat = [cer(p or "", a) for p, a in zip(prediksi, acuan)]
    n = len(acuan)
    return {
        "n": n,
        "persis": sum(persis) / n if n else 0.0,
        "akurasi_karakter": max(0.0, 1 - sum(galat) / n) if n else 0.0,
    }


def kotak_label_terluas(path: Path, lebar: int, tinggi: int) -> Kotak | None:
    kotak = []
    for baris in Path(path).read_text().split("\n"):
        if not baris.strip():
            continue
        _, cx, cy, w, h = (float(x) for x in baris.split()[:5])
        kotak.append(Kotak((cx - w / 2) * lebar, (cy - h / 2) * tinggi,
                           (cx + w / 2) * lebar, (cy + h / 2) * tinggi, 1.0, "plat"))
    return max(kotak, key=lambda k: k.luas) if kotak else None


def pilih_terbaik(baris: list[dict]) -> dict:
    calon = [b for b in baris if b["rapikan"]]
    return max(calon, key=lambda b: (b["persis"], -len(b["langkah"])))


def akurasi_aplikasi(acc_warna: dict, benar_yakin: list[bool]) -> dict:
    """Angka akurasi uji yang ditampilkan aplikasi di kartu hasil."""
    return {
        "warna_mobil": acc_warna["Mobil, bus, truk"][0],
        "warna_motor": acc_warna["Motor"][0],
        "plat_yakin": sum(benar_yakin) / len(benar_yakin) if benar_yakin else None,
    }


def _tabel_md(df: pd.DataFrame, index: bool = True) -> str:
    d = df.reset_index() if index else df
    kepala = "| " + " | ".join(str(c) for c in d.columns) + " |"
    garis = "|" + "---|" * len(d.columns)
    isi = ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |"
           for r in d.itertuples(index=False)]
    return "\n".join([kepala, garis, *isi])


def _tulis(nama: str, judul: str, bagian: list[tuple[str, pd.DataFrame, bool]], catatan: str = "") -> None:
    teks = [f"# {judul}\n"]
    if catatan:
        teks.append(catatan + "\n")
    for sub, df, index in bagian:
        if sub:
            teks.append(f"## {sub}\n")
        teks.append(_tabel_md(df, index) + "\n")
        df.to_csv(HASIL / f"{nama}{'_' + sub.split()[0].lower() if sub else ''}.csv", index=index)
    (HASIL / f"{nama}.md").write_text("\n".join(teks))


def _baca_rgb(path: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(AKAR / path)), cv2.COLOR_BGR2RGB)


def ablasi_ocr(label: pd.DataFrame, pembaca, mesin: str) -> tuple[pd.DataFrame, list[dict]]:
    """Tabel utama: OCR pada potongan kotak label dataset, tiap konfigurasi × dengan/tanpa perapian."""
    potongan = []
    for r in label.itertuples():
        rgb = _baca_rgb(r.file)
        lab = (AKAR / r.file.replace("/images/", "/labels/")).with_suffix(".txt")
        potongan.append(kotak_label_terluas(lab, rgb.shape[1], rgb.shape[0]).potong(rgb))
    acuan = list(label.plat)
    baris = []
    for nama, langkah in konfigurasi_ablasi():
        mentah = [pembaca.baca(olah(p, langkah)[-1][1], rapikan=False).teks_mentah for p in potongan]
        for rapikan in (False, True):
            pred = [rapikan_plat(m) if rapikan else (normalisasi(m) or None) for m in mentah]
            s = skor_ocr(pred, acuan)
            baris.append({"mesin": mesin, "konfigurasi": nama, "langkah": langkah, "rapikan": rapikan, **s})
        print(f"  [{mesin}] {nama}: persis {baris[-1]['persis']:.3f} (dengan perapian)")
    df = pd.DataFrame([{"Mesin OCR": b["mesin"], "Konfigurasi": b["konfigurasi"], "Perapian format": "ya" if b["rapikan"] else "tidak",
                        "Plat persis sama": b["persis"], "Akurasi karakter": b["akurasi_karakter"],
                        "n": b["n"]} for b in baris])
    return df, baris


def _simpan_gagal(i: int, h, teks: str) -> None:
    g = cv2.cvtColor(h.gambar_berkotak, cv2.COLOR_RGB2BGR)
    skala = 640 / max(g.shape[:2])
    g = cv2.resize(g, (round(g.shape[1] * skala), round(g.shape[0] * skala)))
    g = cv2.copyMakeBorder(g, 0, 40, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(g, teks, (8, g.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(HASIL / "gagal" / f"gagal_{i:02d}.jpg"), g)


def main() -> None:
    from scripts.baca_plat import PembacaPlat, PembacaPlatKhusus
    from scripts.pipeline import Analis

    HASIL.mkdir(exist_ok=True)
    (HASIL / "gagal").mkdir(exist_ok=True)
    for f in (HASIL / "gagal").glob("*.jpg"):
        f.unlink()
    label = pd.read_csv(AKAR / "data" / "label_uji.csv", keep_default_na=False, dtype=str)
    label_plat = label[(label.sumber == "D1") & ~label.plat.isin(["-", "?", ""])]

    print("1/3 Ablasi OCR pada potongan label ...")
    tabel_easy, baris_easy = ablasi_ocr(label_plat, PembacaPlat(), "easyocr")
    tabel_khusus, baris_khusus = ablasi_ocr(label_plat, PembacaPlatKhusus(), "fast-plate-ocr")
    tabel_ablasi = pd.concat([tabel_easy, tabel_khusus], ignore_index=True)
    terbaik = pilih_terbaik(baris_easy + baris_khusus)
    terbaik_easy = pilih_terbaik(baris_easy)
    (HASIL / "konfigurasi_terbaik.json").write_text(json.dumps(
        {"mesin": terbaik["mesin"], "konfigurasi": terbaik["konfigurasi"], "langkah": terbaik["langkah"]}, indent=2))
    _tulis("ocr_ablasi", "Ablasi pengolahan klasik sebelum OCR",
           [("", tabel_ablasi, False)],
           f"Potongan plat dari kotak label dataset D1 (uji), n = {len(label_plat)}. "
           "Langkah ditambahkan satu per satu dalam urutan baku. "
           f"Terbaik (dengan perapian): **{terbaik['mesin']}, {terbaik['konfigurasi']}**. "
           f"Terbaik untuk EasyOCR: {terbaik_easy['konfigurasi']}.")

    print("2/3 Alur penuh pada semua foto uji ...")
    analis = Analis.baru()
    hasil = {r.file: analis.analisis(_baca_rgb(r.file)) for r in label.itertuples()}

    # Jenis
    lj = label[label.jenis != "-"]
    pj = [hasil[f].jenis for f in lj.file]
    m_jenis = matriks_kebingungan(pj, list(lj.jenis), JENIS)
    per_sumber = pd.DataFrame([{"Sumber": s, "n": int((lj.sumber == s).sum()),
                                "Akurasi": akurasi([p for p, x in zip(pj, lj.sumber) if x == s],
                                                   list(lj.jenis[lj.sumber == s]))}
                               for s in sorted(lj.sumber.unique())])
    acc_jenis = akurasi(pj, list(lj.jenis))
    _tulis("jenis", "Jenis kendaraan", [("Matriks kebingungan (baris = label, kolom = prediksi)", m_jenis, True),
                                        ("Per sumber", per_sumber, False)],
           f"Akurasi keseluruhan: **{acc_jenis:.3f}** (n = {len(lj)}).")

    # Warna, dipisah mobil (termasuk bus/truk) dan motor
    lw = label[label.warna != "-"]
    pw = {f: (hasil[f].warna.nama if hasil[f].warna else "tidak ada") for f in lw.file}
    bagian, acc_warna = [], {}
    from scripts.warna import DAFTAR_WARNA
    for grup, saring in (("Mobil, bus, truk", lw.jenis != "Motor"), ("Motor", lw.jenis == "Motor")):
        sub = lw[saring]
        pred = [pw[f] for f in sub.file]
        acc_warna[grup] = (akurasi(pred, list(sub.warna)), len(sub))
        bagian.append((f"{grup} (akurasi {acc_warna[grup][0]:.3f}, n = {len(sub)})",
                       matriks_kebingungan(pred, list(sub.warna), list(DAFTAR_WARNA)), True))
    # Pembanding: aturan HSV klasik pada kendaraan yang sama.
    from scripts.warna import area_sampel, seimbangkan_putih, warna_dominan
    hsv_benar = {"Mobil, bus, truk": [], "Motor": []}
    for r in lw.itertuples():
        h = hasil[r.file]
        if h.kotak_kendaraan is None:
            tebak = "tidak ada"
        else:
            sampel = area_sampel(h.kotak_kendaraan, h.jenis).potong(seimbangkan_putih(_baca_rgb(r.file)))
            tebak = warna_dominan(sampel).nama if sampel.size else "tidak ada"
        hsv_benar["Motor" if r.jenis == "Motor" else "Mobil, bus, truk"].append(tebak == r.warna)
    acc_hsv = {g: sum(v) / len(v) if v else 0.0 for g, v in hsv_benar.items()}
    metode = hasil[lw.file.iloc[0]].warna.metode if hasil[lw.file.iloc[0]].warna else "hsv"
    banding = pd.DataFrame([{"Kelompok": g, "Aturan HSV (klasik)": acc_hsv[g],
                             f"Dipakai aplikasi ({metode})": acc_warna[g][0], "n": acc_warna[g][1]} for g in acc_warna])
    bagian.insert(0, ("Perbandingan metode", banding, False))
    _tulis("warna", "Warna kendaraan", bagian, "Baris = label, kolom = prediksi. "
           "\"tidak ada\" = kendaraan tidak terdeteksi sehingga warna tidak dihitung. "
           f"Metode aplikasi: **{metode}**.")

    # Alur penuh plat
    pp = [hasil[f].plat for f in label_plat.file]
    s_penuh = skor_ocr(pp, list(label_plat.plat))
    yakin = [hasil[f].yakin_plat for f in label_plat.file]
    terdeteksi = sum(hasil[f].kotak_plat is not None for f in label_plat.file)
    benar_yakin = [normalisasi(p or "") == normalisasi(a) for p, a, y in zip(pp, label_plat.plat, yakin) if y]
    tabel_penuh = pd.DataFrame([
        {"Ukuran": "Plat terdeteksi", "Nilai": terdeteksi / len(label_plat)},
        {"Ukuran": "Plat persis sama (semua)", "Nilai": s_penuh["persis"]},
        {"Ukuran": "Akurasi karakter (semua)", "Nilai": s_penuh["akurasi_karakter"]},
        {"Ukuran": "Proporsi dinyatakan yakin", "Nilai": sum(yakin) / len(yakin)},
        {"Ukuran": "Plat persis sama (hanya yang yakin)",
         "Nilai": sum(benar_yakin) / len(benar_yakin) if benar_yakin else 0.0},
    ])
    _tulis("alur_penuh", "Alur penuh: deteksi plat → pengolahan terbaik → OCR",
           [("", tabel_penuh, False)],
           f"Foto uji D1 dengan plat terbaca manusia, n = {len(label_plat)}. "
           "Plat yang tidak terdeteksi dihitung salah.")

    (HASIL / "akurasi_aplikasi.json").write_text(json.dumps(akurasi_aplikasi(acc_warna, benar_yakin), indent=2))

    print("3/3 Contoh gagal ...")
    gagal = 0
    for r in label_plat.itertuples():
        h = hasil[r.file]
        if gagal < MAKS_GAGAL // 2 and normalisasi(h.plat or "") != normalisasi(r.plat):
            _simpan_gagal(gagal, h, f"plat label {r.plat} | prediksi {h.plat or '-'} (mentah {h.plat_mentah})")
            gagal += 1
    for r in lj.itertuples():
        h = hasil[r.file]
        if gagal < MAKS_GAGAL and h.jenis != r.jenis:
            _simpan_gagal(gagal, h, f"jenis label {r.jenis} | prediksi {h.jenis}")
            gagal += 1

    baris_ablasi = tabel_easy[tabel_easy["Perapian format"] == "ya"]
    awal, akhir = baris_ablasi.iloc[0], baris_ablasi.iloc[-1]
    khusus_awal = tabel_khusus[tabel_khusus["Perapian format"] == "ya"].iloc[0]
    ringkasan = f"""# Ringkasan hasil

| Bagian | Ukuran | Nilai | n |
|---|---|---|---|
| Jenis kendaraan | akurasi | {acc_jenis:.3f} | {len(lj)} |
| Warna mobil/bus/truk ({metode}) | akurasi | {acc_warna['Mobil, bus, truk'][0]:.3f} | {acc_warna['Mobil, bus, truk'][1]} |
| Warna motor ({metode}) | akurasi | {acc_warna['Motor'][0]:.3f} | {acc_warna['Motor'][1]} |
| Warna mobil/bus/truk (aturan HSV, pembanding) | akurasi | {acc_hsv['Mobil, bus, truk']:.3f} | {acc_warna['Mobil, bus, truk'][1]} |
| Warna motor (aturan HSV, pembanding) | akurasi | {acc_hsv['Motor']:.3f} | {acc_warna['Motor'][1]} |
| EasyOCR tanpa pengolahan (perapian ya) | plat persis sama | {awal['Plat persis sama']:.3f} | {awal['n']} |
| EasyOCR semua langkah (perapian ya) | plat persis sama | {akhir['Plat persis sama']:.3f} | {akhir['n']} |
| EasyOCR terbaik: {terbaik_easy['konfigurasi']} | plat persis sama | {terbaik_easy['persis']:.3f} | {terbaik_easy['n']} |
| fast-plate-ocr tanpa pengolahan (perapian ya) | plat persis sama | {khusus_awal['Plat persis sama']:.3f} | {khusus_awal['n']} |
| OCR terbaik (dipakai aplikasi): {terbaik['mesin']}, {terbaik['konfigurasi']} | plat persis sama | {terbaik['persis']:.3f} | {terbaik['n']} |
| Alur penuh | plat persis sama | {s_penuh['persis']:.3f} | {s_penuh['n']} |

Detail: `jenis.md`, `warna.md`, `ocr_ablasi.md`, `alur_penuh.md`, `deteksi_plat.md`, contoh gagal di `gagal/`.

Keterbatasan: konfigurasi OCR terbaik dipilih pada data uji yang sama dengan yang dilaporkan, sehingga
angka "konfigurasi terbaik" dan "alur penuh" sedikit optimistis. Aturan warna HSV (pembanding) disetel
satu kali pada data uji ini (white balance gray-world dengan penguatan 0,8-1,25 dan ambang saturasi
akromatik 45 -> 75), begitu pula ukuran inferensi detektor kendaraan (sisi terpanjang, maks. 640 px).
Warna CLIP zero-shot tidak dilatih maupun disetel pada data ini (teks prompt ditetapkan sebelum diuji).
"""
    (HASIL / "ringkasan.md").write_text(ringkasan)
    print(ringkasan)


if __name__ == "__main__":
    main()
