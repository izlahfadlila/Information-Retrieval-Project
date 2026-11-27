
import pandas as pd
import os

# 1. Lokasi file dataset hasil preprocessing
input_file = "dataset_sentiment_preprocessed.csv"

# 2. Baca dataset
df = pd.read_csv(input_file)

# 3. Tentukan jumlah baris
total_rows = len(df)

# 4. Bagi menjadi 3 bagian sama banyak (selisih maksimal 1 baris)
split_1 = total_rows // 3
split_2 = (total_rows * 2) // 3

# 5. Bagi dataset tanpa mengubah urutan dan isi data
df_dinda = df.iloc[:split_1]
df_ciella = df.iloc[split_1:split_2]
df_izzy = df.iloc[split_2:]

# 6. Simpan menjadi 3 file CSV
df_dinda.to_csv("dataset_preprocessed_Dinda.csv", index=False, encoding="utf-8-sig")
df_ciella.to_csv("dataset_preprocessed_Ciella.csv", index=False, encoding="utf-8-sig")
df_izzy.to_csv("dataset_preprocessed_Izzy.csv", index=False, encoding="utf-8-sig")

# 7. Tampilkan hasil pembagian
print("PEMBAGIAN DATASET BERHASIL!")
print(f"Total data awal : {total_rows}")
print(f"Data Dinda      : {len(df_dinda)}")
print(f"Data Ciella     : {len(df_ciella)}")
print(f"Data Izzy       : {len(df_izzy)}")

# 8. Validasi jumlah data
assert len(df_dinda) + len(df_ciella) + len(df_izzy) == total_rows

print("\nSemua data berhasil dibagi tanpa ada baris yang hilang.")
print("Header kolom sudah disertakan pada setiap file.")
