
import pandas as pd
import re
import unicodedata
import emoji
from pathlib import Path

# ==========================================
# 1. KONFIGURASI FILE
# ==========================================

INPUT_FILE = "dataset_sentiment.csv"
OUTPUT_FILE = "dataset_sentiment_preprocessed.csv"
TEXT_COLUMN = "text"

# ==========================================
# 2. KAMUS NORMALISASI SLANG
# ==========================================

slang_dict = {
    "gak": "tidak",
    "ga": "tidak",
    "gk": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "enggak": "tidak",
    "engga": "tidak",
    "tdk": "tidak",

    "bgt": "banget",
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "krn": "karena",
    "karna": "karena",
    "tp": "tapi",
    "klo": "kalau",
    "kl": "kalau",
    "udh": "sudah",
    "udah": "sudah",
    "blm": "belum",
    "dr": "dari",
    "aja": "saja",
    "aj": "saja",
    "org": "orang",
    "sy": "saya",
    "trs": "terus",
    "dpt": "dapat",
    "jd": "jadi",
    "sm": "sama",
    "emg": "memang",
    "bkn": "bukan",
    "pdhl": "padahal",
    "skrg": "sekarang",
    "knp": "kenapa",
    "gmn": "bagaimana",
    "bgmn": "bagaimana",
    "makasih": "terima kasih",
    "thx": "terima kasih",
    "thanks": "terima kasih"
}

# ==========================================
# 3. FUNGSI MENGHAPUS EMOTICON
# ==========================================

def remove_emoticons(text):
    # Menghapus emoticon berbasis karakter
    emoticon_pattern = (
        r"[:;=8xX][-^']?[)(/DPpOo|]"
        r"|<3"
        r"|T_T|T\.T|:'\("
        r"|:'\)"
    )

    text = re.sub(emoticon_pattern, " ", text)

    # Menghapus emoji Unicode
    text = emoji.replace_emoji(text, replace=" ")

    return text


# ==========================================
# 4. FUNGSI MENGHAPUS TANDA BACA
# ==========================================

def remove_punctuation(text):
    result = []

    for char in text:
        # Menghapus karakter kategori punctuation
        if not unicodedata.category(char).startswith("P"):
            result.append(char)
        else:
            result.append(" ")

    return "".join(result)


# ==========================================
# 5. FUNGSI NORMALISASI SLANG
# ==========================================

def normalize_slang(text):
    words = text.split()

    normalized_words = [
        slang_dict.get(word, word)
        for word in words
    ]

    return " ".join(normalized_words)


# ==========================================
# 6. FUNGSI PREPROCESSING UTAMA
# ==========================================

def preprocess_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # A. Menghapus emoticon dan emoji
    text = remove_emoticons(text)

    # B. Lowercasing
    text = text.lower()

    # C. Menghapus tanda baca
    text = remove_punctuation(text)

    # D. Normalisasi whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # E. Normalisasi slang
    text = normalize_slang(text)

    # F. Normalisasi whitespace kembali
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================
# 7. MEMBACA DATASET
# ==========================================

print("Membaca dataset...")

df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

if TEXT_COLUMN not in df.columns:
    raise ValueError(
        f"Kolom '{TEXT_COLUMN}' tidak ditemukan. "
        f"Kolom tersedia: {list(df.columns)}"
    )

print(f"Jumlah data awal: {len(df)}")


# ==========================================
# 8. MELAKUKAN PREPROCESSING
# ==========================================

print("Melakukan preprocessing...")

df["text_clean"] = df[TEXT_COLUMN].apply(preprocess_text)


# ==========================================
# 9. MENYIMPAN HASIL
# ==========================================

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nPreprocessing selesai!")
print(f"Jumlah data: {len(df)}")
print(f"Jumlah teks kosong setelah preprocessing: "
      f"{(df['text_clean'] == '').sum()}")

print(f"\nFile berhasil disimpan: {OUTPUT_FILE}")


# ==========================================
# 10. MENAMPILKAN CONTOH HASIL
# ==========================================

print("\nContoh hasil preprocessing:")

print(
    df[[TEXT_COLUMN, "text_clean"]].head(10).to_string(index=False)
)
