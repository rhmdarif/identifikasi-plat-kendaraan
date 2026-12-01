"""Perapian hasil OCR menjadi format plat nomor Indonesia: "B 1234 XYZ"."""
import re

# Pada bagian huruf (kode wilayah & akhiran), angka yang mirip huruf diubah ke huruf.
KE_HURUF = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
# Pada bagian angka, huruf yang mirip angka diubah ke angka.
KE_ANGKA = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "A": "4",
            "S": "5", "G": "6", "T": "7", "B": "8"}


def normalisasi(teks: str) -> str:
    """Huruf besar, hanya A-Z dan 0-9."""
    return re.sub(r"[^A-Z0-9]", "", teks.upper())


def _jadi_huruf(bagian: str) -> tuple[str, int] | None:
    hasil, ubah = [], 0
    for c in bagian:
        if c.isalpha():
            hasil.append(c)
        elif c in KE_HURUF:
            hasil.append(KE_HURUF[c])
            ubah += 1
        else:
            return None
    return "".join(hasil), ubah


def _jadi_angka(bagian: str) -> tuple[str, int] | None:
    hasil, ubah = [], 0
    for c in bagian:
        if c.isdigit():
            hasil.append(c)
        elif c in KE_ANGKA:
            hasil.append(KE_ANGKA[c])
            ubah += 1
        else:
            return None
    teks = "".join(hasil)
    if teks.startswith("0"):
        return None
    return teks, ubah


def rapikan_plat(teks: str) -> str | None:
    """Cocokkan ke pola 1-2 huruf, 1-4 angka, 0-3 huruf dengan pengubahan paling sedikit."""
    s = normalisasi(teks)
    terbaik = None  # (jumlah_ubah, -panjang_angka, hasil)
    for pa in (1, 2):
        for pn in range(1, 5):
            pz = len(s) - pa - pn
            if not 0 <= pz <= 3:
                continue
            awal = _jadi_huruf(s[:pa])
            angka = _jadi_angka(s[pa:pa + pn])
            akhir = _jadi_huruf(s[pa + pn:])
            if awal is None or angka is None or akhir is None:
                continue
            ubah = awal[1] + angka[1] + akhir[1]
            hasil = " ".join(b for b in (awal[0], angka[0], akhir[0]) if b)
            kunci = (ubah, -pn, hasil)
            if terbaik is None or kunci < terbaik:
                terbaik = kunci
    return terbaik[2] if terbaik else None
