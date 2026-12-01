# Warna kendaraan

Baris = label, kolom = prediksi. "tidak ada" = kendaraan tidak terdeteksi sehingga warna tidak dihitung. Metode aplikasi: **clip**.

## Perbandingan metode

| Kelompok | Aturan HSV (klasik) | Dipakai aplikasi (clip) | n |
|---|---|---|---|
| Mobil, bus, truk | 0.397 | 0.836 | 73 |
| Motor | 0.435 | 0.739 | 23 |

## Mobil, bus, truk (akurasi 0.836, n = 73)

| index | Hitam | Putih | Abu-abu | Merah | Biru | Hijau | Kuning | Coklat | tidak ada |
|---|---|---|---|---|---|---|---|---|---|
| Hitam | 17 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| Putih | 0 | 15 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| Abu-abu | 2 | 2 | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| Merah | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| Biru | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Hijau | 0 | 0 | 0 | 0 | 1 | 2 | 2 | 0 | 0 |
| Kuning | 1 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 |
| Coklat | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| tidak ada | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Motor (akurasi 0.739, n = 23)

| index | Hitam | Putih | Abu-abu | Merah | Biru | Hijau | Kuning | Coklat | tidak ada |
|---|---|---|---|---|---|---|---|---|---|
| Hitam | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| Putih | 0 | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Abu-abu | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| Merah | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| Biru | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Hijau | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Kuning | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Coklat | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tidak ada | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
