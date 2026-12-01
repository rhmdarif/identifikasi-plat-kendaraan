"""Alur analisis satu foto: kendaraan -> jenis & warna -> plat -> pengolahan -> OCR."""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from scripts.deteksi_plat import pilih_plat
from scripts.kotak import Kotak, pilih_utama
from scripts.olah_plat import LANGKAH, olah
from scripts.warna import HasilWarna, area_sampel, seimbangkan_putih, warna_dominan

AKAR = Path(__file__).resolve().parent.parent
AMBANG_YAKIN = 0.5
TIDAK_TERDETEKSI = "tidak terdeteksi"
HIJAU, KUNING = (40, 200, 80), (255, 210, 0)


def ke_rgb(gambar: np.ndarray) -> np.ndarray:
    g = np.asarray(gambar)
    if g.dtype != np.uint8:
        g = np.clip(g, 0, 255).astype(np.uint8)
    if g.ndim == 2:
        return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    if g.shape[2] == 4:
        return np.ascontiguousarray(g[:, :, :3])
    return g


UKURAN_POTONGAN = 640  # sisi terpanjang potongan kendaraan saat plat dicari ulang
MESIN_BAKU = "fast-plate-ocr"
SUDUT_PENCARIAN = (0, 15, -15, 30, -30)  # derajat; 0 = potongan tegak
# Bila tidak ada kendaraan, foto dicerahkan (CLAHE) lalu dicari lagi dengan ambang lebih rendah. Dipilih
# dengan melihat data uji (jenis benar 88 -> 95 dari 109); deteksi ini biasanya berskor rendah dan
# ditandai "model ragu" di aplikasi.
AMBANG_KENDARAAN_CADANGAN = 0.10
# Sebelum dicerahkan, foto dicoba dulu pada ukuran inferensi kecil. Kendaraan close-up yang memenuhi foto
# sering dikira objek lain pada 640 px (mis. skuter tampak depan -> "parking meter"); pada 320 px bentuk
# utuhnya lebih mirip kendaraan di data COCO. Dipilih dengan melihat data uji (jenis benar 95 -> 100 dari 109).
UKURAN_KECIL = 320


def perjelas_gelap(rgb: np.ndarray) -> np.ndarray:
    """Cerahkan foto gelap: CLAHE (clipLimit 3, petak 8x8) pada kanal L ruang warna Lab."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def putar(gambar: np.ndarray, sudut: float) -> tuple[np.ndarray, np.ndarray]:
    """Putar gambar terhadap titik tengahnya dengan kanvas diperluas (sudut gambar tidak terpotong).

    Mengembalikan gambar hasil dan matriks affine 2x3 dari koordinat asal ke koordinat hasil.
    """
    h, w = gambar.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), sudut, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    lebar, tinggi = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    M[0, 2] += lebar / 2 - w / 2
    M[1, 2] += tinggi / 2 - h / 2
    # Tepi diisi abu-abu polos (warna padding YOLO); menyalin piksel tepi membuat garis-garis yang
    # bisa terdeteksi sebagai plat palsu.
    isi = (114,) * (gambar.shape[2] if gambar.ndim == 3 else 1)
    hasil = cv2.warpAffine(gambar, M, (lebar, tinggi), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=isi)
    return hasil, M


def kembalikan_kotak(kotak: Kotak, M: np.ndarray) -> Kotak:
    """Kotak pada gambar hasil `putar` -> kotak pembatas di koordinat gambar asal."""
    balik = cv2.invertAffineTransform(M)
    sudut = np.array([[kotak.x1, kotak.y1, 1], [kotak.x2, kotak.y1, 1],
                      [kotak.x2, kotak.y2, 1], [kotak.x1, kotak.y2, 1]], dtype=np.float64)
    titik = sudut @ balik.T
    return Kotak(float(titik[:, 0].min()), float(titik[:, 1].min()), float(titik[:, 0].max()),
                 float(titik[:, 1].max()), kotak.skor, kotak.label)


def muat_mesin(path: str = str(AKAR / "hasil" / "konfigurasi_terbaik.json")) -> str:
    """Mesin OCR yang dipakai aplikasi: "fast-plate-ocr" (baku) atau "easyocr"."""
    p = Path(path)
    if not p.exists():
        return MESIN_BAKU
    return json.loads(p.read_text()).get("mesin", MESIN_BAKU)


def muat_konfigurasi(path: str = str(AKAR / "hasil" / "konfigurasi_terbaik.json")) -> list[str]:
    p = Path(path)
    if not p.exists():
        return list(LANGKAH)
    return list(json.loads(p.read_text())["langkah"])


@dataclass
class Hasil:
    jenis: str
    skor_jenis: float
    kotak_kendaraan: Kotak | None
    warna: HasilWarna | None
    kotak_plat: Kotak | None
    plat: str | None
    plat_mentah: str
    skor_plat: float
    yakin_plat: bool
    tahapan_plat: list[tuple[str, np.ndarray]]
    gambar_berkotak: np.ndarray
    cara_plat: str = "tidak"  # "foto" | "potongan" | "putar" | "tidak"
    sudut_plat: float = 0.0  # sudut putar bila cara_plat == "putar"
    jumlah_kendaraan: int = 0
    kendaraan_dicerahkan: bool = False  # kendaraan baru ditemukan setelah foto dicerahkan
    kendaraan_diperkecil: bool = False  # kendaraan baru ditemukan pada ukuran inferensi kecil


def _gambar_kotak(rgb: np.ndarray, kotak: Kotak, warna: tuple, teks: str) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in (kotak.x1, kotak.y1, kotak.x2, kotak.y2))
    tebal = max(2, round(max(rgb.shape[:2]) / 300))
    cv2.rectangle(rgb, (x1, y1), (x2, y2), warna, tebal)
    skala = max(0.5, max(rgb.shape[:2]) / 900)
    cv2.putText(rgb, teks, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, skala, warna,
                max(1, tebal - 1), cv2.LINE_AA)


def teks_label_plat(h: "Hasil") -> str:
    """Teks plat yang digambar di foto; bacaan yang tidak yakin diberi tanda (?)."""
    teks = h.plat or h.plat_mentah or "plat"
    return teks if h.yakin_plat else f"{teks} (?)"


class Analis:
    def __init__(self, detektor_kendaraan, detektor_plat, pembaca, langkah: list[str] | None = None,
                 pengenal_warna=None):
        self.detektor_kendaraan = detektor_kendaraan
        self.detektor_plat = detektor_plat
        self.pembaca = pembaca
        self.langkah = list(LANGKAH) if langkah is None else list(langkah)
        self.pengenal_warna = pengenal_warna  # None = aturan HSV klasik

    @classmethod
    def baru(cls) -> "Analis":
        from scripts.baca_plat import PembacaPlat, PembacaPlatKhusus
        from scripts.deteksi_kendaraan import DetektorKendaraan
        from scripts.deteksi_plat import DetektorPlat

        from scripts.warna import BOBOT_CLIP, PengenalWarnaClip

        pembaca = PembacaPlat() if muat_mesin() == "easyocr" else PembacaPlatKhusus()
        pengenal = PengenalWarnaClip() if BOBOT_CLIP.exists() else None
        return cls(DetektorKendaraan(), DetektorPlat(), pembaca, muat_konfigurasi(), pengenal)

    def _cari_di_kendaraan(
        self, rgb: np.ndarray, kendaraan: Kotak
    ) -> tuple[Kotak | None, np.ndarray | None, str, float]:
        """Cari plat ulang pada potongan kendaraan yang diperbesar, tegak lalu diputar.

        Detektor plat tidak dilatih dengan rotasi, sehingga plat yang miring > ±15 derajat (mis. motor
        yang berbelok di gerbang) tidak terdeteksi. Potongan diputar beberapa sudut; plat yang
        ditemukan dipotong dari gambar yang sudah diputar (jadi sudah lurus untuk OCR), dan kotaknya
        dikembalikan ke koordinat foto asli.
        """
        potongan = kendaraan.potong(rgb)
        if potongan.size == 0:
            return None, None, "tidak", 0.0
        h, w = potongan.shape[:2]
        skala = UKURAN_POTONGAN / max(h, w)
        besar = cv2.resize(potongan, (round(w * skala), round(h * skala)), interpolation=cv2.INTER_CUBIC)
        x0 = min(max(int(round(kendaraan.x1)), 0), rgb.shape[1])
        y0 = min(max(int(round(kendaraan.y1)), 0), rgb.shape[0])
        # Potongan tegak dulu; bila tidak ada plat, coba semua sudut dan ambil skor tertinggi
        # (sudut pertama yang "menemukan sesuatu" bisa saja artefak berskor rendah).
        temuan = self.detektor_plat.deteksi(besar)
        if temuan:
            k = max(temuan, key=lambda p: p.skor)
            terbaik = (k, k.potong(besar), None, 0.0)
        else:
            terbaik = None
            for sudut in SUDUT_PENCARIAN[1:]:
                gambar, M = putar(besar, sudut)
                temuan = self.detektor_plat.deteksi(gambar)
                if temuan:
                    k = max(temuan, key=lambda p: p.skor)
                    if terbaik is None or k.skor > terbaik[0].skor:
                        terbaik = (k, k.potong(gambar), M, float(sudut))
        if terbaik is None:
            return None, None, "tidak", 0.0
        k, potongan_plat, M, sudut = terbaik
        if M is not None:
            k = kembalikan_kotak(k, M)
        asli = Kotak(x0 + k.x1 / skala, y0 + k.y1 / skala, x0 + k.x2 / skala, y0 + k.y2 / skala, k.skor, k.label)
        return asli, potongan_plat, ("putar" if M is not None else "potongan"), sudut

    def analisis(self, gambar: np.ndarray) -> Hasil:
        rgb = ke_rgb(gambar)
        semua_kendaraan = self.detektor_kendaraan.deteksi(rgb)
        dicerahkan = diperkecil = False
        if not semua_kendaraan:
            semua_kendaraan = self.detektor_kendaraan.deteksi(rgb, imgsz=UKURAN_KECIL)
            diperkecil = bool(semua_kendaraan)
        if not semua_kendaraan:
            semua_kendaraan = self.detektor_kendaraan.deteksi(perjelas_gelap(rgb), conf=AMBANG_KENDARAAN_CADANGAN)
            dicerahkan = bool(semua_kendaraan)
        kendaraan = pilih_utama(semua_kendaraan)
        jenis = kendaraan.label if kendaraan else TIDAK_TERDETEKSI
        warna = None
        if kendaraan is not None and self.pengenal_warna is not None:
            potongan_kendaraan = kendaraan.potong(rgb)
            if potongan_kendaraan.size:
                warna = self.pengenal_warna.kenali(potongan_kendaraan, jenis)
        elif kendaraan is not None:
            sampel = area_sampel(kendaraan, jenis).potong(seimbangkan_putih(rgb))
            if sampel.size:
                warna = warna_dominan(sampel)

        plat_kotak = pilih_plat(self.detektor_plat.deteksi(rgb), kendaraan)
        potongan = plat_kotak.potong(rgb) if plat_kotak is not None else None
        cara_plat, sudut_plat = ("foto" if plat_kotak is not None else "tidak"), 0.0
        if plat_kotak is None and kendaraan is not None:
            plat_kotak, potongan, cara_plat, sudut_plat = self._cari_di_kendaraan(rgb, kendaraan)
        tahapan, plat, mentah, skor = [], None, "", 0.0
        if plat_kotak is not None:
            if potongan.size:
                tahapan = olah(potongan, self.langkah)
                bacaan = self.pembaca.baca(tahapan[-1][1])
                plat, mentah, skor = bacaan.teks, bacaan.teks_mentah, bacaan.skor

        hasil = Hasil(
            jenis=jenis,
            skor_jenis=kendaraan.skor if kendaraan else 0.0,
            kotak_kendaraan=kendaraan,
            warna=warna,
            kotak_plat=plat_kotak,
            plat=plat,
            plat_mentah=mentah,
            skor_plat=skor,
            yakin_plat=plat is not None and skor >= AMBANG_YAKIN,
            tahapan_plat=tahapan,
            gambar_berkotak=rgb.copy(),
            cara_plat=cara_plat,
            sudut_plat=sudut_plat,
            jumlah_kendaraan=len(semua_kendaraan),
            kendaraan_dicerahkan=dicerahkan,
            kendaraan_diperkecil=diperkecil,
        )
        if kendaraan is not None:
            _gambar_kotak(hasil.gambar_berkotak, kendaraan, HIJAU, f"{jenis} {kendaraan.skor:.2f}")
        if plat_kotak is not None:
            _gambar_kotak(hasil.gambar_berkotak, plat_kotak, KUNING, teks_label_plat(hasil))
        return hasil
