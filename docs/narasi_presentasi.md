# Narasi Presentasi: Identifikasi Kendaraan dan Plat Nomor di Gerbang Parkir

Mata kuliah Image Analisis · Proyek Akhir
Deck: https://claude.ai/artifact/RoFKt82YHUYz8qJuKetDs3 (narasi yang sama ada di catatan pembicara tiap slide)

Perkiraan durasi: ±10 menit untuk 16 slide, belum termasuk tanya jawab.
Slide yang paling penting: 6 (pengolahan dan OCR), 8 (uji ablasi), dan 9 (pembahasan). Bila waktu
mepet, persingkat slide 3, 11, dan 12, dan lewati slide 15.

---

## Slide 1 · Sampul (±20 detik)

Selamat pagi, Bapak/Ibu dosen dan teman-teman. Saya Rahmad Arif. Hari ini saya mempresentasikan
proyek Image Analisis berjudul Identifikasi Kendaraan dan Plat Nomor di Gerbang Parkir. Contoh di
kanan adalah keluaran asli aplikasi untuk satu foto uji: motor hitam dengan plat DK 5385 UBU.

## Slide 2 · Tujuan dan rumusan masalah (±45 detik)

Gerbang parkir perlu mencatat setiap kendaraan yang masuk. Proyek ini mencoba melakukannya secara
otomatis: dari satu foto, sistem menyebutkan jenis kendaraan, warnanya, dan nomor platnya. Seluruh
sistem ditulis dengan Python dan berjalan lokal tanpa internet. Ada tiga pertanyaan yang ingin saya
jawab. Pertama, seberapa akurat ketiga informasi itu dikenali. Kedua, apakah pengolahan citra klasik
seperti CLAHE dan threshold Otsu membantu OCR membaca plat. Ketiga, untuk warna, mana yang lebih
baik: aturan HSV buatan tangan atau model CLIP tanpa pelatihan tambahan.

## Slide 3 · Dataset (±40 detik)

Data berasal dari tiga dataset publik di Roboflow. D1 berisi close-up plat dan dipakai untuk melatih
detektor plat serta menguji pembacaan plat. D2 berisi foto CCTV gerbang untuk menguji jenis dan
warna. DM berisi foto motor pada malam hari. Karena dataset hanya menandai letak plat, label jenis,
warna, dan teks plat untuk 158 foto uji saya tulis satu per satu.

## Slide 4 · Alur sistem (±45 detik)

Ini alur sistemnya. Foto masuk ke detektor kendaraan YOLO11n, lalu dipilih kendaraan dengan kotak
terluas, karena biasanya itulah yang paling dekat ke kamera. Dari sini alur bercabang tiga: jenis
diambil dari kelas deteksi, warna ditentukan oleh CLIP, dan plat melewati deteksi plat, pengolahan
citra, OCR, lalu perapian format. Kotak biru muda dan plat hitam adalah keluaran nyata untuk foto
motor tadi.

## Slide 5 · Deteksi kendaraan dan plat (±1 menit)

Untuk kendaraan, saya memakai YOLO11n yang sudah dilatih pada COCO, tanpa pelatihan ulang. Bila tidak
ada kendaraan yang ditemukan, foto dicoba lagi pada ukuran 320 piksel untuk foto close-up, lalu
dicerahkan dengan CLAHE untuk foto malam. Dua cadangan ini menaikkan akurasi jenis dari 0,807
menjadi 0,917. Untuk plat, YOLO11n saya latih ulang dengan satu kelas saja. Hasilnya mAP50 0,986 dan
recall 1,000, artinya semua plat di data uji ditemukan. Karena detektor dilatih tanpa augmentasi
rotasi, plat yang miring dicari ulang dengan memutar potongan kendaraan 15 dan 30 derajat.

## Slide 6 · Pengolahan klasik dan OCR (±50 detik)

Bagian ini paling dekat dengan materi kuliah. Sebelum dibaca OCR, potongan plat bisa melewati enam
langkah pengolahan klasik, dari grayscale sampai threshold Otsu. Setiap langkah bisa dinyalakan atau
dimatikan, supaya pengaruhnya bisa diukur. Saya membandingkan dua mesin OCR: EasyOCR yang umum, dan
fast-plate-ocr yang dilatih khusus pada plat nomor. Hasil bacaan lalu dirapikan ke pola plat
Indonesia; misalnya angka 8 di posisi huruf diubah menjadi B.

## Slide 7 · Ringkasan hasil (±45 detik)

Ini hasil utamanya. Jenis kendaraan benar 91,7 persen; kesalahannya terkumpul pada foto motor malam
yang tidak terdeteksi. Warna dengan CLIP mencapai 0,836 untuk mobil, bus, dan truk, dua kali lipat
aturan HSV. Untuk plat, 87,9 persen terbaca persis sama tanpa satu karakter pun salah, dan per
karakter akurasinya 97 persen.

## Slide 8 · Uji ablasi (±1 menit)

Ini tabel terpenting, yaitu uji ablasi. Langkah pengolahan ditambahkan satu per satu, dari atas ke
bawah. Polanya sama untuk kedua mesin OCR: grayscale sedikit membantu, tetapi CLAHE, pelurusan,
threshold Otsu, dan pemotongan justru menurunkan hasil. Threshold Otsu paling merusak, turun 0,259
pada fast-plate-ocr. Faktor terbesar justru pilihan mesin OCR: dari 0,466 menjadi 0,897.

## Slide 9 · Pembahasan (±45 detik)

Jadi, pengolahan klasik yang berat justru menurunkan hasil OCR. Penyebabnya: mesin OCR modern
dilatih pada foto plat apa adanya; binerisasi Otsu membuang gradasi tepi huruf dan menebalkan baut
serta bingkai; dan memotong bagian bawah bisa ikut memotong huruf pada plat miring. Implikasinya,
setiap langkah praproses perlu diukur pengaruhnya, bukan dipasang karena kebiasaan.

## Slide 10 · Warna kendaraan (±50 detik)

Untuk warna, cara klasik saya coba lebih dulu: white balance, k-means, lalu aturan ambang HSV.
Hasilnya hanya 0,29 sampai 0,38. Penyebabnya, klaster terbesar sering berupa ban, kaca, atau
bayangan, dan ambang HSV tidak cocok untuk kamera yang berbeda. Fitur klasik dengan kNN mencapai
0,57. Lompatan besar terjadi dengan CLIP, yang membandingkan gambar kendaraan dengan delapan kalimat
warna tanpa pelatihan ulang: 0,84 dengan ViT-L/14.

## Slide 11 · Aplikasi demo (±30 detik)

Semua tahap ini saya gabungkan dalam aplikasi Gradio. Pengguna mengunggah foto, lalu aplikasi
menampilkan kotak deteksi, nomor plat, jenis, warna, dan status bacaan: hijau, kuning, atau merah.
Bagian bawah aplikasi menjelaskan setiap tahap dengan gambar dari foto itu sendiri.

## Slide 12 · Contoh kasus gagal (±30 detik)

Beberapa contoh yang gagal. Kesalahan OCR biasanya hanya satu atau dua karakter yang bentuknya
mirip, seperti pada contoh pertama dan kedua. Kesalahan terbesar adalah foto malam yang terlalu
gelap, sehingga motor tidak terdeteksi sama sekali.

## Slide 13 · Keterbatasan (±30 detik)

Keterbatasannya: data uji masih kecil; beberapa pengaturan dipilih pada data uji yang sama, sehingga
angkanya sedikit optimistis; plat belum diuji pada foto gerbang karena resolusinya terlalu kecil; dan
label warna sebagian subjektif. Draf label uji juga dibuat dengan bantuan AI, lalu saya periksa
manual.

## Slide 14 · Kesimpulan (±50 detik)

Kesimpulannya, menjawab tiga rumusan masalah. Pertama, jenis, warna, dan plat dapat dikenali dari
satu foto dengan akurasi 0,917, 0,836, dan 0,879. Kedua, pengolahan klasik hanya membantu bila
ringan; threshold Otsu justru merusak, dan pilihan mesin OCR jauh lebih menentukan. Ketiga, CLIP
tanpa pelatihan dua kali lebih akurat daripada aturan HSV. Ke depan, saya menyarankan pengujian pada
foto gerbang beresolusi tinggi, augmentasi rotasi, dan lebih banyak foto malam.

## Slide 15 · Referensi (±5 detik, boleh dilewati)

Referensi lengkap ada di slide ini.

## Slide 16 · Penutup (±10 detik)

Demikian presentasi saya. Terima kasih, dan saya persilakan bila ada pertanyaan.

---

## Persiapan tanya jawab

**Mengapa model warna tidak dilatih ulang?**
CLIP tanpa pelatihan tambahan sudah mencapai 0,836 pada mobil, bus, dan truk. Data berlabel warna
juga sedikit (96 kendaraan), sehingga melatih ulang berisiko overfitting. Selain itu, teks prompt
ditetapkan sebelum pengujian, jadi angka warna tidak disetel pada data uji.

**Mengapa threshold Otsu menurunkan hasil, padahal sering diajarkan untuk OCR?**
Otsu cocok untuk OCR lama yang bekerja pada citra biner. OCR modern berbasis deep learning dilatih
pada foto alami, sehingga binerisasi membuang informasi yang dibutuhkan model, seperti gradasi tepi
huruf, dan menebalkan benda lain seperti baut dan bingkai plat.

**Bagaimana bila platnya miring?**
Bila plat tidak ditemukan, potongan kendaraan diperbesar lalu diputar ±15° dan ±30°, dan detektor
dijalankan ulang. Potongan plat untuk OCR diambil dari gambar yang sudah diputar, jadi platnya sudah
lurus saat dibaca.

**Apakah angka akurasinya bisa dipercaya?**
Angka-angkanya nyata dari skrip evaluasi, tetapi data uji kecil dan beberapa pengaturan dipilih pada
data uji yang sama, sehingga angkanya sedikit optimistis. Hal ini sudah saya sebutkan di slide
keterbatasan.

**Di mana kesalahan jenis kendaraan terjadi?** (matriks kebingungan tidak ada di slide)
Model hampir tidak pernah tertukar antarkelas. Dari 109 foto, 100 benar. Ketujuh kesalahan pada
motor semuanya berasal dari foto malam: 6 tidak terdeteksi dan 1 dikira mobil.

**Mengapa memilih kotak terluas sebagai kendaraan utama?**
Di gerbang parkir, kendaraan yang sedang lewat biasanya yang paling dekat ke kamera, sehingga
kotaknya paling besar.

**Mengapa memakai YOLO11n, bukan model yang lebih besar?**
Versi n adalah versi terkecil, sehingga bisa berjalan cepat di komputer biasa. Untuk deteksi plat,
model ini sudah mencapai recall 1,000 pada data uji.
