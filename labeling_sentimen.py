
import pandas as pd

# 1. Membaca dataset
df = pd.read_csv("dataset.csv", sep=None, engine="python")

# 2. Daftar kolom emosi
emotion_columns = [
    'anger',
    'disgust',
    'fear',
    'joy',
    'sadness',
    'surprise'
]

# 3. Menghitung jumlah emosi bernilai 1
df['total_emotion'] = df[emotion_columns].sum(axis=1)

# 4. Filter data yang hanya memiliki satu emosi
df_filtered = df[df['total_emotion'] == 1].copy()

# 5. Mengambil nama emosi
df_filtered['emosi'] = df_filtered[emotion_columns].idxmax(axis=1)

# 6. Mapping emosi ke sentimen
sentiment_mapping = {
    'joy': 'positif',
    'anger': 'negatif',
    'disgust': 'negatif',
    'fear': 'negatif',
    'sadness': 'negatif'
}

# 7. Menambahkan kolom sentimen
df_filtered['sentimen'] = df_filtered['emosi'].map(sentiment_mapping)

# 8. Menghapus data surprise (belum ditentukan sentimennya)
df_filtered = df_filtered.dropna(subset=['sentimen']).copy()

# 9. Memilih dan mengurutkan kolom
df_final = df_filtered[['id', 'text', 'emosi', 'sentimen']]

# 10. Menampilkan hasil
print("Jumlah data awal:", len(df))
print("Jumlah data akhir:", len(df_final))

print("\nDistribusi emosi:")
print(df_final['emosi'].value_counts())

print("\nDistribusi sentimen:")
print(df_final['sentimen'].value_counts())

# 11. Menyimpan dataset
df_final.to_csv("dataset_sentiment.csv", index=False)

print("\nDataset berhasil disimpan!")
