import os
import base64
import re
import pandas as pd
from openai import OpenAI
from io import BytesIO
from PIL import Image

# Setup API LM Studio (Integrasi Python dan LMStudio)
client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="lm-studio")

# --- KONFIGURASI FOLDER ---
# SESUAIKAN PATH INI DENGAN LOKASI DATASET ANDA
base_dataset_path = r"D:\KULIAH FILE\SEMESTER 6\computer vision\AAS\Indonesian License Plate Recognition Dataset"
test_images_folder = os.path.join(base_dataset_path, "images", "test")
test_labels_folder = os.path.join(base_dataset_path, "labels", "test")

# Fitur Pencarian Otomatis File Kelas YOLO
possible_class_files = [
    os.path.join(base_dataset_path, "classes.names"),
    os.path.join(base_dataset_path, "classes.txt"),
    os.path.join(base_dataset_path, "obj.names"),
    os.path.join(test_images_folder, "classes.names"),
    os.path.join(test_images_folder, "classes.txt")
]

classes_file = next((path for path in possible_class_files if os.path.exists(path)), None)

if not classes_file:
    print("ERROR: File daftar kelas (classes.txt / classes.names) tidak ditemukan!")
    exit()


# ==========================================================================
# PERHITUNGAN CER 
# CER = (S + D + I) / N
#   S = substitusi, D = deletion (karakter hilang), I = insertion (karakter tambahan)
#   N = jumlah karakter ground truth
# ==========================================================================
def levenshtein_ops(ref: str, hyp: str):
    """Menghitung jarak edit antara ref (ground truth) dan hyp (prediksi),
    sekaligus memisahkan jumlah operasi Substitusi (S), Deletion (D), dan
    Insertion (I) melalui backtrace pada matriks DP."""
    n, m = len(ref), len(hyp)

    # dp[i][j] = jarak edit minimum antara ref[:i] dan hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # deletion
                    dp[i][j - 1],      # insertion
                    dp[i - 1][j - 1],  # substitution
                )

    # backtrace untuk hitung S, D, I satu per satu
    i, j = n, m
    S = D = I = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1]:
            i -= 1
            j -= 1
            continue
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            S += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            I += 1
            j -= 1
        else:
            break

    return S, D, I, dp[n][m]


def compute_cer(ground_truth: str, prediction: str):
    """Mengembalikan CER = (S + D + I) / N beserta rincian S, D, I, N."""
    ref = ground_truth.strip().upper()
    hyp = prediction.strip().upper()
    N = len(ref)

    if N == 0:
        # ground truth kosong: CER=0 jika prediksi juga kosong, else 1
        cer = 0.0 if len(hyp) == 0 else 1.0
        return {"S": 0, "D": 0, "I": len(hyp), "N": 0, "CER": cer}

    S, D, I, _ = levenshtein_ops(ref, hyp)
    cer = (S + D + I) / N
    return {"S": S, "D": D, "I": I, "N": N, "CER": round(cer, 4)}


# --- FUNGSI BANTUAN ---
def encode_image(image_path, max_size=(512, 512)):
    """Mengubah gambar ke format Base64 untuk dikirim ke VLM."""
    with Image.open(image_path) as img:
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img.thumbnail(max_size)
        buffer = BytesIO()
        img.save(buffer, format="JPEG")
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

def get_ground_truth(label_path, class_names):
    """Membaca teks asli dari label YOLO (urutan karakter berdasarkan posisi x_center)."""
    if not os.path.exists(label_path): return ""
    with open(label_path, "r") as f:
        lines = f.readlines()
    chars = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            class_id, x_center = int(parts[0]), float(parts[1])
            if class_id < len(class_names):
                chars.append((x_center, class_names[class_id]))
    chars.sort(key=lambda x: x[0])
    return "".join([c[1] for c in chars])

# --- PROSES UTAMA INFERENSI ---
results = []
with open(classes_file, "r") as f:
    classes = [line.strip() for line in f.readlines()]

for filename in os.listdir(test_images_folder):
    if filename.endswith((".png", ".jpg", ".jpeg")):
        image_path = os.path.join(test_images_folder, filename)
        label_path = os.path.join(test_labels_folder, f"{os.path.splitext(filename)[0]}.txt")

        ground_truth = get_ground_truth(label_path, classes)
        if not ground_truth: continue

        base64_image = encode_image(image_path)
        print(f"Memproses: {filename} (GT: {ground_truth})")

        try:
            # Mengirimkan prompt sesuai instruksi soal
            response = client.chat.completions.create(
                model="qwen2-vl-2b-instruct",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is the license plate number shown in this image? Respond only with the plate number."},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                    ]
                }],
                temperature=0.0,
                max_tokens=20
            )

            prediction = response.choices[0].message.content.strip().upper()
            prediction = re.sub(r'[^A-Z0-9]', '', prediction) # Pembersihan dasar

            # Evaluasi CER dihitung sesuai rumus soal
            cer_result = compute_cer(ground_truth, prediction)
            cer_score = cer_result["CER"]
            print(f"Prediksi: {prediction} | S={cer_result['S']} D={cer_result['D']} "
                  f"I={cer_result['I']} N={cer_result['N']} | CER: {cer_score:.4f}\n")

            # Format kolom sesuai soal: image, ground_truth, prediction, CER_score
            results.append({
                "image": filename,
                "ground_truth": ground_truth,
                "prediction": prediction,
                "CER_score": cer_score
            })
        except Exception as e:
            print(f"Gagal: {e}\n")

# --- SIMPAN KE CSV ---
if results:
    df = pd.DataFrame(results)
    df.to_csv("ocr_results.csv", index=False)
    print("Selesai! Hasil diekspor ke ocr_results.csv")
    print(f"\nRata-rata CER      : {df['CER_score'].mean():.4f}")
    print(f"Akurasi exact-match : {(df['CER_score'] == 0).mean() * 100:.2f}%")