
import pandas as pd

# Membaca dataset
df = pd.read_csv("dataset.csv", sep=None, engine="python")

# Daftar kolom emosi
emotion_columns = [
    'anger',
    'disgust',
    'fear',
    'joy',
    'sadness',
    'surprise'
]

# Menghitung jumlah emosi bernilai 1 pada setiap baris
df['total_emotion'] = df[emotion_columns].sum(axis=1)

# Mengambil baris yang hanya memiliki 1 emosi
df_filtered = df[df['total_emotion'] == 1].copy()

# Menghapus kolom bantuan total_emotion
df_filtered = df_filtered.drop(columns=['total_emotion'])

# Menghitung jumlah data hasil filter
total_data = len(df_filtered)

# Menampilkan hasil
print("Jumlah data sebelum filtering:", len(df))
print("Jumlah data setelah filtering:", total_data)

# Menyimpan hasil filtering
df_filtered.to_csv("dataset_single_emotion.csv", index=False)

print("\nData berhasil disimpan!")

# Menghitung jumlah setiap emosi setelah filtering
emotion_distribution = df_filtered[emotion_columns].sum()

print("\nDistribusi emosi setelah filtering:")
print(emotion_distribution)
