# Ringkasan hasil

| Bagian | Ukuran | Nilai | n |
|---|---|---|---|
| Jenis kendaraan | akurasi | 0.917 | 109 |
| Warna mobil/bus/truk (clip) | akurasi | 0.836 | 73 |
| Warna motor (clip) | akurasi | 0.739 | 23 |
| Warna mobil/bus/truk (aturan HSV, pembanding) | akurasi | 0.397 | 73 |
| Warna motor (aturan HSV, pembanding) | akurasi | 0.435 | 23 |
| EasyOCR tanpa pengolahan (perapian ya) | plat persis sama | 0.397 | 58 |
| EasyOCR semua langkah (perapian ya) | plat persis sama | 0.190 | 58 |
| EasyOCR terbaik: + perbesar | plat persis sama | 0.466 | 58 |
| fast-plate-ocr tanpa pengolahan (perapian ya) | plat persis sama | 0.879 | 58 |
| OCR terbaik (dipakai aplikasi): fast-plate-ocr, + grayscale | plat persis sama | 0.897 | 58 |
| Alur penuh | plat persis sama | 0.879 | 58 |

Detail: `jenis.md`, `warna.md`, `ocr_ablasi.md`, `alur_penuh.md`, `deteksi_plat.md`, contoh gagal di `gagal/`.

Keterbatasan: konfigurasi OCR terbaik dipilih pada data uji yang sama dengan yang dilaporkan, sehingga
angka "konfigurasi terbaik" dan "alur penuh" sedikit optimistis. Aturan warna HSV (pembanding) disetel
satu kali pada data uji ini (white balance gray-world dengan penguatan 0,8-1,25 dan ambang saturasi
akromatik 45 -> 75), begitu pula ukuran inferensi detektor kendaraan (sisi terpanjang, maks. 640 px).
Warna CLIP zero-shot tidak dilatih maupun disetel pada data ini (teks prompt ditetapkan sebelum diuji).
