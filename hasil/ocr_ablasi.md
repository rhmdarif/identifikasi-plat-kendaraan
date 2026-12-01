# Ablasi pengolahan klasik sebelum OCR

Potongan plat dari kotak label dataset D1 (uji), n = 58. Langkah ditambahkan satu per satu dalam urutan baku. Terbaik (dengan perapian): **fast-plate-ocr, + grayscale**. Terbaik untuk EasyOCR: + perbesar.

| Mesin OCR | Konfigurasi | Perapian format | Plat persis sama | Akurasi karakter | n |
|---|---|---|---|---|---|
| easyocr | Tanpa pengolahan | tidak | 0.362 | 0.828 | 58 |
| easyocr | Tanpa pengolahan | ya | 0.397 | 0.767 | 58 |
| easyocr | + grayscale | tidak | 0.397 | 0.857 | 58 |
| easyocr | + grayscale | ya | 0.431 | 0.785 | 58 |
| easyocr | + perbesar | tidak | 0.431 | 0.872 | 58 |
| easyocr | + perbesar | ya | 0.466 | 0.822 | 58 |
| easyocr | + clahe | tidak | 0.345 | 0.855 | 58 |
| easyocr | + clahe | ya | 0.397 | 0.810 | 58 |
| easyocr | + luruskan | tidak | 0.328 | 0.847 | 58 |
| easyocr | + luruskan | ya | 0.362 | 0.772 | 58 |
| easyocr | + threshold | tidak | 0.155 | 0.691 | 58 |
| easyocr | + threshold | ya | 0.190 | 0.612 | 58 |
| easyocr | + potong_bawah | tidak | 0.155 | 0.698 | 58 |
| easyocr | + potong_bawah | ya | 0.190 | 0.626 | 58 |
| fast-plate-ocr | Tanpa pengolahan | tidak | 0.879 | 0.976 | 58 |
| fast-plate-ocr | Tanpa pengolahan | ya | 0.879 | 0.978 | 58 |
| fast-plate-ocr | + grayscale | tidak | 0.879 | 0.973 | 58 |
| fast-plate-ocr | + grayscale | ya | 0.897 | 0.976 | 58 |
| fast-plate-ocr | + perbesar | tidak | 0.879 | 0.973 | 58 |
| fast-plate-ocr | + perbesar | ya | 0.897 | 0.976 | 58 |
| fast-plate-ocr | + clahe | tidak | 0.793 | 0.945 | 58 |
| fast-plate-ocr | + clahe | ya | 0.793 | 0.943 | 58 |
| fast-plate-ocr | + luruskan | tidak | 0.776 | 0.933 | 58 |
| fast-plate-ocr | + luruskan | ya | 0.776 | 0.928 | 58 |
| fast-plate-ocr | + threshold | tidak | 0.517 | 0.791 | 58 |
| fast-plate-ocr | + threshold | ya | 0.517 | 0.779 | 58 |
| fast-plate-ocr | + potong_bawah | tidak | 0.431 | 0.778 | 58 |
| fast-plate-ocr | + potong_bawah | ya | 0.431 | 0.770 | 58 |
