# AAS_COMPUTER_VISION

# OCR Plat Nomor Kendaraan Indonesia menggunakan Visual Language Model (VLM)

Program ini melakukan Optical Character Recognition (OCR) pada gambar plat nomor kendaraan Indonesia menggunakan Visual Language Model (Qwen2-VL-2B-Instruct) yang dijalankan melalui LM Studio, lalu diintegrasikan dengan Python. Hasil prediksi dievaluasi menggunakan metrik Character Error Rate (CER).

## Konsep Singkat

Alih-alih melatih model khusus deteksi karakter, program ini memanfaatkan VLM general-purpose yang sudah "melek visual". Setiap gambar plat dikirim ke model bersama prompt instruksi:

```
What is the license plate number shown in this image? Respond only with the plate number.
```

Model memproses gambar dan mengembalikan teks plat nomor sebagai hasil prediksi.

## Struktur Folder

```
.
├── main.py                  # Program utama
├── ocr_results.csv          # Output hasil (dibuat otomatis setelah run)
├── requirements.txt         # Daftar dependency Python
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

## Instruksi Eksekusi

### 1. Clone repository

```bash
git clone https://github.com/<username-kamu>/<nama-repo>.git
cd <nama-repo>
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
python main.py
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

**Contoh sukses** (`test001_1.jpg`): ground truth `B9140BCD` → prediksi `B9140BCD` → CER `0.0`

**Contoh gagal — pola 1 (karakter mirip visual)** (`test001_2.jpg`): ground truth `B2407UZO` → prediksi `B2407UZ0` (huruf O terbaca angka 0) → CER `0.125`

**Contoh gagal — pola 2 (model tidak patuh instruksi)** (`test006_1.jpg`): ground truth `T1329KC` → prediksi `THE LICENSE PLATE NUMBER SHOWN IN THE IMAGE IS T1329KC` → CER `5.4286`. Pola ini muncul di 15 dari 197 gambar.

## Catatan

- Model dijalankan sepenuhnya lokal lewat LM Studio, tidak ada data yang dikirim ke server eksternal.
- `temperature` diset ke `0.0` agar hasil prediksi konsisten (deterministik) antar percobaan.
