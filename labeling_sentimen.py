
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

# 4. Mengambil data yang hanya memiliki satu emosi
df_filtered = df[df['total_emotion'] == 1].copy()

# 5. Menentukan emosi dominan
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

# 8. Menghapus data surprise karena belum memiliki kategori sentimen
df_filtered = df_filtered.dropna(subset=['sentimen']).copy()

# 9. Menghapus kolom yang tidak diperlukan
df_filtered.drop(
    columns=emotion_columns + ['total_emotion', 'emosi'],
    inplace=True
)

# 10. Menghitung jumlah sentimen
print("Jumlah data awal:", len(df))
print("Jumlah data setelah filtering dan labeling:", len(df_filtered))

print("\nDistribusi sentimen:")
print(df_filtered['sentimen'].value_counts())

# 11. Menyimpan hasil
df_filtered.to_csv("dataset_sentiment.csv", index=False)

print("\nDataset berhasil disimpan sebagai dataset_sentiment.csv")
