# Desain singkat: Tampilan aplikasi yang lebih ramah (untuk demo ke dosen)

Tanggal: 2026-11-23

## Tujuan
Aplikasi Gradio dipakai untuk demo ke dosen. Jawaban (plat, jenis, warna) harus langsung terlihat,
lalu metode bisa dijelaskan berurutan. Tahapan analisis **tetap ditampilkan** (permintaan pengguna).

- Bukan tujuan: mengubah logika deteksi/OCR/warna, fitur baru (batch, riwayat), bahasa Inggris.
- Anti-tujuan: tampilan yang membuat bacaan terlihat pasti padahal bisa salah; halaman yang harus
  digulir jauh hanya untuk melihat jawaban.

## Pendekatan (dipilih pengguna: C)
- A. Hasil di kanan, tahapan dalam tab: satu layar, tetapi penjelasan metode tersembunyi di tab.
- B. Alur langkah bernomor: paling mudah menjelaskan metode, tetapi jawaban ada di bawah.
- **C. Ringkasan di atas + langkah bernomor di bawah (dipilih):** jawaban langsung terlihat, metode
  dijelaskan berurutan sambil menggulir.

## Rancangan
1. **Atas (dua kolom).** Kiri: petunjuk singkat ("1. Unggah atau pilih foto contoh, 2. klik
   Analisis"), input foto, tombol **Analisis**, foto contoh. Kanan: foto berkotak, nomor plat
   digambar seperti plat asli (huruf besar, latar gelap), lencana jenis (+ keyakinan), lencana warna
   (+ kotak warna, "perkiraan"), dan lencana status plat berwarna: hijau "bacaan otomatis — periksa
   visual (akurasi uji ±88%)", kuning "tidak yakin" + bacaan mentah, merah "plat tidak ditemukan".
2. **Bawah: "Tahapan analisis"** (bagian yang bisa dilipat, terbuka secara bawaan), empat langkah,
   masing-masing gambar + satu-dua kalimat yang **diisi dari hasil nyata**:
   1. Deteksi kendaraan: jumlah kendaraan, kendaraan utama (kotak terluas), jenis dan keyakinan.
   2. Mencari plat: cara plat ditemukan — langsung di foto / di potongan kendaraan yang diperbesar /
      setelah potongan diputar ±X° / tidak ditemukan. Gambar: potongan plat.
   3. Membaca plat: pengolahan yang dipakai, mesin OCR, bacaan mentah dan skor, hasil setelah
      dirapikan ke format Indonesia. Gambar: tahapan disusun **mendatar** dan pendek.
   4. Warna: white balance → area sampel → k-means → nama warna (HSV), proporsi area, akurasi uji.
      Gambar: tahapan disusun mendatar.
3. Tema Gradio yang lembut, semua label berbahasa Indonesia, pesan ramah bila belum ada foto.

## Keputusan yang diambil Claude
- Tetap Gradio (bukan front-end terpisah); ringkasan dan lencana memakai `gr.HTML` agar bisa
  ditata, gambar tahapan memakai `gr.Image` agar bisa diperbesar/diunduh.
- `Hasil` di pipeline ditambah informasi cara plat ditemukan (`cara_plat`, `sudut_plat`) dan jumlah
  kendaraan terdeteksi, supaya kalimat langkah 1–2 jujur; logika deteksi tidak berubah.
- Plat digambar dengan latar gelap dan huruf putih (gaya plat lama) untuk semua plat.

## Diserahkan ke pembuat
Warna tema, ukuran huruf, tinggi gambar tahapan, kalimat persisnya.
