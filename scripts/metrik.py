"""Metrik evaluasi: CER, akurasi, matriks kebingungan."""
import pandas as pd

from scripts.format_plat import normalisasi


def _levenshtein(a: str, b: str) -> int:
    sebelumnya = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        sekarang = [i]
        for j, cb in enumerate(b, 1):
            sekarang.append(min(sebelumnya[j] + 1, sekarang[j - 1] + 1,
                                sebelumnya[j - 1] + (ca != cb)))
        sebelumnya = sekarang
    return sebelumnya[-1]


def cer(prediksi: str, acuan: str) -> float:
    """Character error rate pada teks ternormalisasi (tanpa spasi/tanda baca)."""
    p, a = normalisasi(prediksi or ""), normalisasi(acuan or "")
    if not a:
        return 0.0 if not p else 1.0
    return _levenshtein(p, a) / len(a)


def akurasi(prediksi: list, acuan: list) -> float:
    if not acuan:
        return 0.0
    return sum(p == a for p, a in zip(prediksi, acuan)) / len(acuan)


def matriks_kebingungan(prediksi: list[str], acuan: list[str], kelas: list[str]) -> pd.DataFrame:
    """Baris = acuan, kolom = prediksi. Label di luar `kelas` ditambahkan di akhir."""
    semua = list(kelas) + sorted({x for x in list(prediksi) + list(acuan) if x not in kelas})
    m = pd.DataFrame(0, index=semua, columns=semua, dtype=int)
    for p, a in zip(prediksi, acuan):
        m.loc[a, p] += 1
    return m
