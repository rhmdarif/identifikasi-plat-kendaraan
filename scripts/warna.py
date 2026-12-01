"""Warna kendaraan: area sampel -> k-means pada piksel -> nama warna lewat aturan HSV."""
from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.cluster import KMeans

from scripts.kotak import Kotak

DAFTAR_WARNA = ("Hitam", "Putih", "Abu-abu", "Merah", "Biru", "Hijau", "Kuning", "Coklat")

# Saturasi di bawah ini dianggap akromatik (hitam/putih/abu-abu). Nilainya tinggi karena kamera CCTV
# memberi rona kebiruan pada kendaraan abu-abu (disetel sekali pada data uji, lihat README).
S_AKROMATIK = 75

# Bagian kotak kendaraan yang dijadikan sampel (proporsi x1, y1, x2, y2).
# Mobil: hindari kaca depan (atas) dan aspal/ban (bawah).
# Motor: hindari badan pengendara di tengah-atas.
AREA = {
    "Motor": (0.25, 0.45, 0.75, 0.90),
    "lain": (0.20, 0.35, 0.80, 0.85),
}


def nama_warna(rgb: tuple[int, int, int]) -> str:
    """Nama warna dari satu warna RGB, memakai HSV OpenCV (H 0-179, S/V 0-255)."""
    piksel = np.uint8([[list(rgb)]])
    h, s, v = (int(x) for x in cv2.cvtColor(piksel, cv2.COLOR_RGB2HSV)[0, 0])
    if v < 60:
        return "Hitam"
    if s < S_AKROMATIK:
        return "Putih" if v > 210 else "Abu-abu"
    if h < 10 or h >= 160:
        return "Merah"
    if h < 25:
        return "Coklat" if v < 170 else "Kuning"
    if h < 35:
        return "Kuning"
    if h < 85:
        return "Hijau"
    if h < 130:
        return "Biru"
    return "Merah"


PENGUATAN_MAKS = 1.25  # batas koreksi per kanal agar warna kendaraan yang dominan tidak ikut dinetralkan


def seimbangkan_putih(rgb: np.ndarray) -> np.ndarray:
    """White balance gray-world: rata-rata tiap kanal disamakan untuk menetralkan rona kamera.

    Penguatan tiap kanal dibatasi 0.8-1.25: rona ringan kamera terkoreksi, tetapi foto yang
    didominasi satu warna kuat (mis. mobil merah close-up) tidak berubah menjadi abu-abu.
    """
    rata = rgb.reshape(-1, 3).astype(np.float32).mean(0)
    if rata.min() <= 0:
        return rgb.copy()
    penguatan = np.clip(rata.mean() / rata, 1 / PENGUATAN_MAKS, PENGUATAN_MAKS)
    return np.clip(rgb.astype(np.float32) * penguatan, 0, 255).astype(np.uint8)


def area_sampel(kotak: Kotak, jenis: str) -> Kotak:
    fx1, fy1, fx2, fy2 = AREA["Motor"] if jenis == "Motor" else AREA["lain"]
    w, h = kotak.x2 - kotak.x1, kotak.y2 - kotak.y1
    return Kotak(kotak.x1 + fx1 * w, kotak.y1 + fy1 * h,
                 kotak.x1 + fx2 * w, kotak.y1 + fy2 * h, kotak.skor, kotak.label)


@dataclass
class HasilWarna:
    nama: str
    rgb: tuple[int, int, int]
    proporsi: float  # HSV: proporsi klaster terbesar; CLIP: probabilitas warna terpilih
    tahapan: list[tuple[str, np.ndarray]]
    metode: str = "hsv"  # "hsv" (aturan klasik) atau "clip" (zero-shot)


def warna_dominan(rgb: np.ndarray, k: int = 3) -> HasilWarna:
    """`rgb` = potongan area sampel. Klaster terbanyak menjadi warna kendaraan."""
    h, w = rgb.shape[:2]
    skala = 100 / max(h, w)
    kecil = cv2.resize(rgb, (max(1, round(w * skala)), max(1, round(h * skala))),
                       interpolation=cv2.INTER_AREA)
    piksel = kecil.reshape(-1, 3).astype(np.float32)
    k = max(1, min(k, len(np.unique(piksel, axis=0))))
    km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(piksel)
    jumlah = np.bincount(km.labels_, minlength=k)
    utama = int(jumlah.argmax())
    pusat = tuple(int(round(c)) for c in np.clip(km.cluster_centers_[utama], 0, 255))
    klaster = km.cluster_centers_[km.labels_].reshape(kecil.shape).astype(np.uint8)
    petak = np.full((60, 60, 3), pusat, np.uint8)
    return HasilWarna(
        nama=nama_warna(pusat),
        rgb=pusat,
        proporsi=float(jumlah[utama] / jumlah.sum()),
        tahapan=[("Area sampel", rgb), ("Klaster k-means", klaster), ("Warna dominan", petak)],
    )


# --- CLIP zero-shot ------------------------------------------------------------------------------
# Aturan HSV di atas gagal lintas kamera (hitam berkabut di CCTV terbaca abu-abu, kuning pucat jadi
# abu-abu) dan klaster terbesar sering ban/gril/kaca. CLIP mencocokkan potongan kendaraan dengan
# kalimat seperti "a photo of a black car" tanpa dilatih pada data proyek ini.

from pathlib import Path

AKAR = Path(__file__).resolve().parent.parent
# ViT-L/14 dipilih atas ViT-B/32 setelah dibandingkan pada data uji (0,854 vs 0,793; 87 vs 14 ms/gambar).
ARSITEKTUR_CLIP = "ViT-L-14"
BOBOT_CLIP = AKAR / "model" / "clip" / "vit_l_14_laion2b.bin"
WARNA_INGGRIS = {"Hitam": ["black"], "Putih": ["white"], "Abu-abu": ["gray", "silver"], "Merah": ["red", "maroon"],
                 "Biru": ["blue"], "Hijau": ["green"], "Kuning": ["yellow", "orange-yellow"], "Coklat": ["brown"]}
KENDARAAN_INGGRIS = {"Mobil": "car", "Motor": "motorcycle", "Bus": "bus", "Truk": "truck"}
TEMPLAT = ["a photo of a {c} {v}.", "a {c} {v}.", "a {c} {v} on the road.", "a {c}-colored {v}.",
           "a cctv photo of a {c} {v}."]
# Warna contoh untuk petak warna di aplikasi (CLIP tidak menghasilkan nilai RGB).
RGB_CONTOH = {"Hitam": (25, 25, 25), "Putih": (245, 245, 245), "Abu-abu": (140, 140, 140), "Merah": (200, 30, 30),
              "Biru": (30, 70, 200), "Hijau": (40, 160, 60), "Kuning": (235, 200, 30), "Coklat": (120, 75, 40)}


def grafik_probabilitas(prob: dict[str, float], lebar: int = 320, tinggi_baris: int = 22) -> np.ndarray:
    """Grafik batang mendatar probabilitas tiap warna (urut dari terbesar), sebagai gambar RGB."""
    urut = sorted(prob.items(), key=lambda x: -x[1])
    g = np.full((tinggi_baris * len(urut) + 6, lebar, 3), 255, np.uint8)
    for i, (nama, p) in enumerate(urut):
        y = 3 + i * tinggi_baris
        cv2.putText(g, nama, (4, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
        panjang = int((lebar - 130) * p)
        cv2.rectangle(g, (80, y + 3), (80 + max(panjang, 1), y + tinggi_baris - 4), RGB_CONTOH.get(nama, (90, 90, 90)), -1)
        cv2.rectangle(g, (80, y + 3), (80 + max(panjang, 1), y + tinggi_baris - 4), (60, 60, 60), 1)
        cv2.putText(g, f"{p:.0%}", (86 + panjang, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1, cv2.LINE_AA)
    return g


class PengenalWarnaClip:
    """Warna kendaraan dengan CLIP ViT-L/14 (LAION-2B) secara zero-shot; dimuat dari berkas lokal."""

    def __init__(self, bobot: str = str(BOBOT_CLIP)):
        import open_clip
        import torch

        self.torch = torch
        self.perangkat = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.pra = open_clip.create_model_and_transforms(ARSITEKTUR_CLIP, pretrained=bobot)
        self.model = self.model.to(self.perangkat).eval()
        tok = open_clip.get_tokenizer(ARSITEKTUR_CLIP)
        self.teks = {}
        with torch.no_grad():
            for jenis, v in KENDARAAN_INGGRIS.items():
                emb = []
                for nama, cs in WARNA_INGGRIS.items():
                    e = self.model.encode_text(tok([t.format(c=c, v=v) for c in cs for t in TEMPLAT]).to(self.perangkat))
                    e = (e / e.norm(dim=-1, keepdim=True)).mean(0)
                    emb.append(e / e.norm())
                self.teks[jenis] = torch.stack(emb)

    def kenali(self, rgb: np.ndarray, jenis: str) -> HasilWarna:
        from PIL import Image

        torch = self.torch
        with torch.no_grad():
            x = self.pra(Image.fromarray(np.ascontiguousarray(rgb))).unsqueeze(0).to(self.perangkat)
            e = self.model.encode_image(x)
            e = e / e.norm(dim=-1, keepdim=True)
            logit = self.model.logit_scale.exp() * e @ self.teks.get(jenis, self.teks["Mobil"]).T
            p = logit.softmax(dim=-1)[0].float().cpu().numpy()
        nama = list(WARNA_INGGRIS)
        prob = {n: float(v) for n, v in zip(nama, p)}
        terpilih = nama[int(p.argmax())]
        return HasilWarna(nama=terpilih, rgb=RGB_CONTOH[terpilih], proporsi=prob[terpilih],
                          tahapan=[("Potongan kendaraan", rgb), ("Probabilitas tiap warna", grafik_probabilitas(prob))],
                          metode="clip")
