"""Aplikasi demo Gradio: unggah foto kendaraan, dapatkan jenis, warna, dan nomor plat.

Tata letak (untuk demo ke dosen): ringkasan hasil di atas, lalu empat langkah analisis bernomor
dengan gambar dan penjelasan yang diisi dari hasil nyata.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # agar `python scripts/...` bisa impor paket scripts

import html
import json
from collections.abc import Callable

import cv2
import gradio as gr
import numpy as np

from scripts.olah_plat import NAMA_TAMPILAN
from scripts.pipeline import AMBANG_YAKIN, TIDAK_TERDETEKSI, Analis, Hasil, muat_mesin

AKAR = Path(__file__).resolve().parent.parent
JUDUL = "Identifikasi Kendaraan dan Plat Nomor"
IKON = {"Mobil": "🚗", "Motor": "🏍️", "Bus": "🚌", "Truk": "🚚"}
MESIN_TEKS = {"fast-plate-ocr": "fast-plate-ocr (OCR khusus plat)", "easyocr": "EasyOCR (OCR umum)"}
TINGGI_LABEL = 26
CELAH = 8

CSS = """
.ringkasan { display:flex; flex-direction:column; gap:.6rem; align-items:flex-start; }
.plat { display:inline-block; background:#151515; color:#fff; border:4px solid #d4d4d4; border-radius:10px;
        padding:.3em .8em; font:700 2.4rem/1.15 "DejaVu Sans Mono", "Courier New", monospace;
        letter-spacing:.12em; box-shadow:0 2px 6px rgba(0,0,0,.25); }
.plat.kosong { color:#888; }
.plat.ragu { color:#d9d9d9; border:4px dashed #e9b949; box-shadow:none; }
.lencana { display:inline-block; padding:.35em .9em; border-radius:999px; margin:0 .35em .35em 0;
           background:#eef2f7; color:#1f2937; font-size:1rem; }
.petak { display:inline-block; width:.95em; height:.95em; border-radius:3px; border:1px solid #777;
         vertical-align:-.1em; margin-right:.3em; }
.status { padding:.6em .9em; border-radius:10px; font-size:.95rem; line-height:1.4; }
.status-ok { background:#e7f6ec; color:#14532d; border:1px solid #9bd3ad; }
.status-ragu { background:#fff6db; color:#6b4a00; border:1px solid #e9c46a; }
.status-tidak { background:#fde8e8; color:#7f1d1d; border:1px solid #f1a5a5; }
.status code { background:rgba(0,0,0,.07); padding:0 .3em; border-radius:4px; }
.langkah-teks { font-size:1rem; }
"""


def muat_akurasi(path: str = str(AKAR / "hasil" / "akurasi_aplikasi.json")) -> dict:
    """Akurasi uji yang ditulis evaluasi.py; kosong bila evaluasi belum dijalankan."""
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def _persen(nilai) -> str:
    # "sekitar", bukan "±": angka ini akurasi, bukan rentang galat.
    return f"sekitar {nilai:.0%}" if isinstance(nilai, (int, float)) else "belum diukur"


def _angka(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def _akurasi_warna(h: Hasil, akurasi: dict) -> str:
    return _persen(akurasi.get("warna_motor" if h.jenis == "Motor" else "warna_mobil"))


def ringkasan_html(h: Hasil, akurasi: dict) -> str:
    """Kartu ringkasan: plat besar, lencana jenis & warna, dan status bacaan plat berwarna."""
    teks_plat = h.plat or h.plat_mentah
    kelas = "plat" if h.yakin_plat else "plat ragu"  # bacaan ragu tidak digambar setegas bacaan yakin
    plat = (f'<div class="{kelas}">{html.escape(teks_plat)}</div>' if teks_plat
            else '<div class="plat kosong">— — —</div>')

    if h.jenis == TIDAK_TERDETEKSI:
        jenis = '<span class="lencana">Kendaraan tidak terdeteksi (foto terlalu dekat atau gelap?)</span>'
    else:
        ragu = " · model ragu" if h.skor_jenis < AMBANG_YAKIN else ""
        jenis = (f'<span class="lencana">{IKON.get(h.jenis, "")} <b>{h.jenis}</b> · keyakinan '
                 f'{_angka(h.skor_jenis)}{ragu}</span>')
    if h.warna is not None:
        r, g, b = h.warna.rgb
        warna = (f'<span class="lencana"><span class="petak" style="background:rgb({r}, {g}, {b})"></span>'
                 f'<b>{h.warna.nama}</b> · perkiraan (akurasi uji {_akurasi_warna(h, akurasi)})</span>')
    else:
        warna = '<span class="lencana">Warna: —</span>'

    if h.kotak_plat is None:
        status = '<div class="status status-tidak">⛔ <b>Plat tidak ditemukan</b> di foto ini.</div>'
    elif h.yakin_plat:
        status = ('<div class="status status-ok">✅ <b>Bacaan otomatis</b> — periksa visual sebelum dipakai. '
                  f'Pada data uji, bacaan seperti ini tepat sama {_persen(akurasi.get("plat_yakin"))}.</div>')
    else:
        alasan = ("format tidak cocok plat Indonesia" if h.plat is None
                  else f"keyakinan OCR rendah ({_angka(h.skor_plat)})")
        mentah = html.escape(h.plat_mentah) or "(kosong)"
        status = (f'<div class="status status-ragu">⚠️ <b>Tidak yakin</b> — bacaan mentah '
                  f'<code>{mentah}</code> ({alasan}).</div>')

    return f'<div class="ringkasan">{plat}<div>{jenis}{warna}</div>{status}</div>'


def teks_langkah(h: Hasil, akurasi: dict, langkah: list[str], mesin: str = "fast-plate-ocr") -> list[str]:
    """Penjelasan empat langkah analisis, diisi dari hasil nyata."""
    if h.kotak_kendaraan is None:
        satu = ("Tidak ada kendaraan yang terdeteksi (foto mungkin terlalu dekat atau gelap). "
                "Plat tetap dicari di seluruh foto.")
    else:
        satu = (f"YOLO11n (dilatih pada COCO) menemukan **{h.jumlah_kendaraan} kendaraan**. Kendaraan utama "
                f"dipilih dari kotak terluas: **{h.jenis}** (keyakinan {_angka(h.skor_jenis)}), kotak hijau.")
        if h.kendaraan_dicerahkan:
            satu = ("Pada foto asli tidak ada kendaraan yang terdeteksi, jadi foto **dicerahkan** (CLAHE pada kanal "
                    "kecerahan) dan dicari lagi dengan ambang keyakinan lebih rendah (0,10). " + satu)
        elif h.kendaraan_diperkecil:
            satu = ("Pada ukuran biasa tidak ada kendaraan yang terdeteksi (kendaraan yang terlalu dekat sering "
                    "dikira objek lain), jadi foto dicari lagi pada ukuran **320 px**. " + satu)

    skor_det = _angka(h.kotak_plat.skor) if h.kotak_plat is not None else ""
    dua = {
        "foto": f"Detektor plat (YOLO11n yang dilatih ulang pada plat Indonesia) menemukan plat langsung "
                f"di foto (skor {skor_det}), kotak kuning.",
        "potongan": "Plat tidak ditemukan di foto utuh, jadi dicari lagi pada potongan kendaraan yang "
                    f"diskalakan ke 640 px, dan ditemukan (skor {skor_det}).",
        "putar": "Plat tidak ditemukan di foto utuh maupun di potongan kendaraan yang diskalakan, kemungkinan "
                 "karena platnya miring (detektor tidak dilatih dengan plat miring). Potongan lalu diputar ±15° "
                 f"dan ±30°; skor tertinggi didapat setelah **diputar {h.sudut_plat:+.0f}°** (skor {skor_det}), "
                 "dan potongan plat diambil dari gambar yang sudah diputar itu.",
        "tidak": "Plat **tidak ditemukan**, baik di foto utuh, di potongan kendaraan yang diperbesar, maupun "
                 "setelah potongan diputar ±15° dan ±30°.",
    }[h.cara_plat if h.kotak_plat is not None else "tidak"]
    if h.kotak_plat is None and h.kotak_kendaraan is None:
        dua = ("Plat **tidak ditemukan** di foto utuh. Karena tidak ada kendaraan yang terdeteksi, pencarian "
               "lanjutan pada potongan kendaraan (termasuk dengan rotasi) tidak dilakukan.")

    if h.kotak_plat is None:
        tiga = "Tidak ada plat yang bisa dibaca."
    else:
        olah = " → ".join(NAMA_TAMPILAN[l] for l in langkah) or "tanpa pengolahan"
        mentah = h.plat_mentah or "(kosong)"
        akhir = (f"dirapikan ke format plat Indonesia: **{h.plat}**" if h.plat
                 else "tidak cocok pola plat Indonesia, jadi ditandai **tidak yakin**")
        tiga = (f"Pengolahan citra: {olah}. OCR {MESIN_TEKS.get(mesin, mesin)} membaca `{mentah}` "
                f"(keyakinan {_angka(h.skor_plat)}), lalu {akhir}.")

    if h.warna is None:
        empat = "Warna tidak dihitung karena tidak ada kendaraan yang terdeteksi."
    elif h.warna.metode == "clip":
        empat = ("Potongan kendaraan dicocokkan dengan kalimat seperti \"a photo of a black car\" untuk 8 warna "
                 "memakai **CLIP ViT-L/14** (zero-shot, tidak dilatih pada data proyek ini) → warna dengan kemiripan "
                 f"tertinggi: **{h.warna.nama}** (probabilitas {h.warna.proporsi:.0%}). Ini perkiraan; akurasi warna "
                 f"pada data uji {_akurasi_warna(h, akurasi)}.")
    else:
        empat = ("White balance gray-world untuk menetralkan rona kamera → area sampel di tengah kotak "
                 "kendaraan → k-means (k = 3) → klaster terbesar → nama warna dari aturan HSV: "
                 f"**{h.warna.nama}** ({h.warna.proporsi:.0%} area sampel). Ini perkiraan; akurasi warna "
                 f"pada data uji {_akurasi_warna(h, akurasi)}.")

    judul = ["① Deteksi kendaraan", "② Mencari plat", "③ Membaca plat", "④ Warna kendaraan"]
    return [f"### {j}\n{t}" for j, t in zip(judul, [satu, dua, tiga, empat])]


def susun_mendatar(tahapan: list[tuple[str, np.ndarray]], tinggi: int = 140) -> np.ndarray | None:
    """Susun gambar tahapan (RGB atau grayscale) mendatar, setinggi tetap, masing-masing berlabel."""
    if not tahapan:
        return None
    bagian = []
    for nama, g in tahapan:
        rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB) if g.ndim == 2 else g
        h, w = rgb.shape[:2]
        lebar = max(1, round(w * tinggi / max(h, 1)))
        lebar_kolom = max(lebar, 9 * len(nama) + 12)
        kolom = np.full((TINGGI_LABEL + tinggi, lebar_kolom, 3), 245, np.uint8)
        kolom[:TINGGI_LABEL] = 40
        cv2.putText(kolom, nama, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 210, 0), 1, cv2.LINE_AA)
        kolom[TINGGI_LABEL:, :lebar] = cv2.resize(rgb, (lebar, tinggi), interpolation=cv2.INTER_AREA)
        bagian += [kolom, np.full((TINGGI_LABEL + tinggi, CELAH, 3), 255, np.uint8)]
    return np.hstack(bagian[:-1])


def keluaran_kosong(pesan: str) -> tuple:
    """10 keluaran kosong dengan satu pesan di ringkasan (belum ada foto, atau foto baru dipilih)."""
    return (None, f'<div class="status status-ragu">📷 {html.escape(pesan)}</div>',
            "", None, "", None, "", None, "", None)


def buat_penjalan(analis, akurasi: dict, mesin: str = "fast-plate-ocr") -> Callable:
    """Fungsi untuk tombol Analisis: 10 keluaran (gambar, ringkasan, lalu teks & gambar tiap langkah)."""

    def jalankan(gambar):
        if gambar is None:
            return keluaran_kosong("Unggah atau pilih foto contoh terlebih dahulu.")
        h = analis.analisis(gambar)
        teks = teks_langkah(h, akurasi, analis.langkah, mesin)
        potongan = h.tahapan_plat[0][1] if h.tahapan_plat else None
        gambar_warna = susun_mendatar(h.warna.tahapan) if h.warna else None
        return (h.gambar_berkotak, ringkasan_html(h, akurasi),
                teks[0], h.gambar_berkotak,
                teks[1], potongan,
                teks[2], susun_mendatar(h.tahapan_plat),
                teks[3], gambar_warna)

    return jalankan


def buat_aplikasi(analis: Analis) -> gr.Blocks:
    contoh = sorted(str(p) for p in (AKAR / "contoh").glob("*.jpg"))
    with gr.Blocks(title=JUDUL) as app:
        gr.Markdown(f"# {JUDUL}\n**Cara pakai:** ① unggah foto kendaraan atau klik salah satu foto contoh, "
                    "② tekan **🔍 Analisis**. Hasil muncul di kanan; penjelasan tiap tahap ada di bawah.")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                masukan = gr.Image(type="numpy", label="Foto kendaraan", height=320)
                tombol = gr.Button("🔍 Analisis", variant="primary", size="lg")
                if contoh:
                    gr.Examples(contoh, inputs=masukan, label="Foto contoh (klik untuk memakai)",
                                examples_per_page=8)
            with gr.Column(scale=1):
                keluaran = gr.Image(label="Hasil deteksi (hijau = kendaraan, kuning = plat)", height=320,
                                    interactive=False)
                ringkasan = gr.HTML('<div class="status status-ragu">📷 Hasil akan muncul di sini.</div>')
        langkah = []
        with gr.Accordion("Tahapan analisis", open=True):
            for tinggi in (220, 120, 170, 170):
                with gr.Row(equal_height=False):
                    gambar = gr.Image(show_label=False, height=tinggi, interactive=False, scale=2)
                    with gr.Column(scale=3):
                        teks = gr.Markdown(elem_classes="langkah-teks")
                langkah += [teks, gambar]
        semua_keluaran = [keluaran, ringkasan, *langkah]
        tombol.click(buat_penjalan(analis, muat_akurasi(), muat_mesin()), inputs=masukan, outputs=semua_keluaran)
        # Hasil lama dikosongkan saat foto diganti, agar tidak tampil berdampingan dengan foto baru.
        masukan.change(lambda _: keluaran_kosong("Foto siap — tekan 🔍 Analisis."), inputs=masukan,
                       outputs=semua_keluaran)
    return app


def main() -> None:
    buat_aplikasi(Analis.baru()).launch(server_name="127.0.0.1", theme=gr.themes.Soft(), css=CSS)


if __name__ == "__main__":
    main()
