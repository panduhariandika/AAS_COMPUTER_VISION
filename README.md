# AAS_COMPUTER_VISION

# OCR Plat Nomor Kendaraan Indonesia menggunakan Visual Language Model (VLM)

Program ini melakukan Optical Character Recognition (OCR) pada gambar plat nomor kendaraan Indonesia menggunakan Visual Language Model (Qwen2-VL-2B-Instruct) yang dijalankan melalui LM Studio, lalu diintegrasikan dengan Python. Hasil prediksi dievaluasi menggunakan metrik Character Error Rate (CER).

## Link File

- 📄 Source code: [main.py](https://github.com/panduhariandika/AAS_COMPUTER_VISION/blob/5a7af14657a63272c6b81d70ad36f908cae7a404/FILE%20AAS/main.py)
- 📊 Hasil OCR: [ocr_results.csv](https://github.com/panduhariandika/AAS_COMPUTER_VISION/blob/5a7af14657a63272c6b81d70ad36f908cae7a404/FILE%20AAS/ocr_results.csv)
- 🖼️ Setingan LM Studio: [TAMPILAN SETINGAN LMSTUDIO.png](https://github.com/panduhariandika/AAS_COMPUTER_VISION/blob/5a7af14657a63272c6b81d70ad36f908cae7a404/FILE%20AAS/TAMPILAN%20SETINGAN%20LMSTUDIO.png)
- 🖼️ Tampilan tes LM Studio: [Tampilan lmstudio.png](https://github.com/panduhariandika/AAS_COMPUTER_VISION/blob/5a7af14657a63272c6b81d70ad36f908cae7a404/FILE%20AAS/Tampilan%20lmstudio.png)

## Konsep Singkat

Alih-alih melatih model khusus deteksi karakter, program ini memanfaatkan VLM general-purpose yang sudah "melek visual". Setiap gambar plat dikirim ke model bersama prompt instruksi:

```
What is the license plate number shown in this image? 
```

Model memproses gambar dan mengembalikan teks plat nomor sebagai hasil prediksi.

## Struktur Folder

```
FILE AAS/
├── main.py                              # Program utama
├── ocr_results.csv                      # Output hasil (dibuat otomatis setelah run)
├── TAMPILAN SETINGAN LMSTUDIO.png        # Screenshot server LM Studio
├── Tampilan lmstudio.png                 # Screenshot tes chat LM Studio
├── requirements.txt                      # Daftar dependency Python
└── README.md
```

Dataset **tidak disertakan** di repo ini (ukurannya besar). Silakan unduh sendiri dan sesuaikan path-nya (lihat langkah 3 di bawah).

> Catatan: di komputer lokal, `main.py` bisa saja kamu taruh langsung di dalam folder dataset (misalnya di `.../images/test/`) supaya gampang testing. Itu tidak masalah untuk keperluan lokal — tapi untuk repo GitHub, sebaiknya hanya `main.py`, `README.md`, dan `requirements.txt` yang di-push, **tanpa** folder gambar dataset-nya, supaya repo tidak kebesaran.

## Dataset

Menggunakan **Indonesian License Plate Recognition Dataset**, khususnya folder `test`, dengan struktur:

```
<root_dataset>/
├── images/test/          # gambar plat nomor (.jpg/.png)
├── labels/test/          # label YOLO per-karakter (.txt)
└── classes.names         # daftar 35 karakter yang mungkin (0-9, A-Z tanpa I, O, P)
```

## Prasyarat

- Python 3.9+
- [LM Studio](https://lmstudio.ai/) sudah terinstal
- Model VLM **Qwen2-VL-2B-Instruct** (atau model vision lain yang kompatibel, mis. LLaVA/BakLLaVA) sudah di-download di LM Studio

## Tampilan LM Studio

Model **Qwen2-VL-2B-Instruct** yang sudah ter-load di LM Studio, dengan label **Vision** aktif menandakan model bisa menerima input gambar, dan Local Server sudah berjalan di `http://127.0.0.1:1234`:

![Tampilan setingan LM Studio](https://raw.githubusercontent.com/panduhariandika/AAS_COMPUTER_VISION/5a7af14657a63272c6b81d70ad36f908cae7a404/FILE%20AAS/TAMPILAN%20SETINGAN%20LMSTUDIO.png)

Uji coba manual di chat LM Studio sebelum diintegrasikan ke Python — model berhasil membaca dua plat nomor dengan benar:

![Tampilan tes chat LM Studio](https://raw.githubusercontent.com/panduhariandika/AAS_COMPUTER_VISION/5a7af14657a63272c6b81d70ad36f908cae7a404/FILE%20AAS/Tampilan%20lmstudio.png)

## Instruksi Eksekusi

### 1. Clone repository

```bash
git clone https://github.com/panduhariandika/AAS_COMPUTER_VISION.git
cd "AAS_COMPUTER_VISION/FILE AAS"
```

### 2. Install dependency Python

```bash
pip install -r requirements.txt
```

Isi `requirements.txt`:

```
openai
pandas
pillow
```

### 3. Siapkan dataset

Download dataset dari sumbernya, lalu edit path dataset di `main.py`:

```python
base_dataset_path = r"D:\path\ke\Indonesian License Plate Recognition Dataset"
```

Ganti dengan path lokal tempat kamu menyimpan folder dataset tersebut.

### 4. Jalankan LM Studio sebagai server lokal

1. Buka aplikasi LM Studio.
2. Load model **Qwen2-VL-2B-Instruct** (pastikan label **Vision** aktif, artinya model bisa menerima input gambar).
3. Buka tab **Local Server**, lalu klik **Start Server**.
4. Pastikan server berjalan di `http://127.0.0.1:1234/v1` (alamat ini sudah sesuai default di kode, sesuaikan bila kamu ubah port-nya).
5. *(Opsional, untuk validasi)* Upload salah satu gambar dari dataset ke chat LM Studio, kirim prompt yang sama seperti di atas, dan pastikan model menjawab dengan benar sebelum lanjut ke langkah berikutnya.

### 5. Jalankan program

```bash
python main.py/
py main.py
```

Program akan:
1. Mencari otomatis file daftar kelas (`classes.names` / `classes.txt` / `obj.names`).
2. Melakukan loop ke setiap gambar di `images/test`.
3. Membaca ground truth dari label YOLO yang bersesuaian.
4. Mengirim gambar ke LM Studio dan menerima prediksi teks plat.
5. Membersihkan hasil prediksi (hanya huruf & angka).
6. Menghitung CER per gambar dengan algoritma Levenshtein Distance.
7. Menyimpan seluruh hasil ke `ocr_results.csv`.
8. Mencetak ringkasan (rata-rata CER & akurasi exact-match) di terminal.

### 6. Lihat hasil

Buka `ocr_results.csv` — berisi kolom:

| Kolom | Keterangan |
|---|---|
| `image` | Nama file gambar |
| `ground_truth` | Teks plat asli dari label dataset |
| `prediction` | Teks plat hasil prediksi model VLM |
| `CER_score` | Character Error Rate = (S+D+I)/N |

## Metrik Evaluasi: Character Error Rate (CER)

```
CER = (S + D + I) / N
```

- **S** = jumlah karakter salah substitusi
- **D** = jumlah karakter yang hilang (deletion)
- **I** = jumlah karakter tambahan (insertion)
- **N** = jumlah karakter pada ground truth

Dihitung menggunakan Dynamic Programming (Levenshtein Distance) dengan backtrace.

## Contoh Hasil

Dari 197 gambar yang diproses:

- **Rata-rata CER**: 0.4416
- **Akurasi exact-match**: 76.65% (151/197 gambar)

> *(Opsional)* Kalau kamu punya screenshot ringkasan CER & akurasi di terminal, bisa ditambahkan di sini juga dengan cara yang sama seperti dua gambar di atas.

Cuplikan beberapa baris dari `ocr_results.csv` (hasil lengkap 197 baris ada di file CSV-nya):

| image | ground_truth | prediction | CER_score |
|---|---|---|---|
| test001_1.jpg | B9140BCD | B9140BCD | 0.0 |
| test001_2.jpg | B2407UZO | B2407UZ0 | 0.125 |
| test001_3.jpg | B2842PKM | B2842PKM | 0.0 |
| test002_1.jpg | BG1352AE | BG1352AE | 0.0 |
| test004_1.jpg | B9062VEH | 89062VEH | 0.125 |
| test005_1.jpg | DD8798KM | THELICENSEPLATENUMBERSHOWNINTHEIMAGEISDD3798KM | 4.875 |
| test006_1.jpg | T1329KC | THELICENSEPLATENUMBERSHOWNINTHEIMAGEIST1329KC | 5.4286 |
| test011_2.jpg | B9374RI | B937481 | 0.2857 |
| test016_1.jpg | E1517DQ | E1517DO | 0.1429 |
| test029_1.jpg | W1518WF | W1516 | 0.4286 |
| test080_2.jpg | B1861TOI | B1061TOL | 0.25 |
| test090_2.jpg | N9579U | N579 | 0.3333 |

Dari sampel di atas terlihat dua pola error yang paling sering muncul:

**Pola 1 — karakter mirip secara visual** (`test001_2.jpg`): ground truth `B2407UZO` → prediksi `B2407UZ0` (huruf O terbaca angka 0) → CER `0.125`

**Pola 2 — model tidak patuh instruksi** (`test006_1.jpg`): ground truth `T1329KC` → prediksi `THE LICENSE PLATE NUMBER SHOWN IN THE IMAGE IS T1329KC` → CER `5.4286`. Pola ini muncul di 15 dari 197 gambar.

## Catatan

- Model dijalankan sepenuhnya lokal lewat LM Studio, tidak ada data yang dikirim ke server eksternal.
- `temperature` diset ke `0.0` agar hasil prediksi konsisten (deterministik) antar percobaan.

Vidio yt penjelasan source code 
(https://youtu.be/22l7mb3Yhi8)
