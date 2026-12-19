"""Ekstrak evidence span verbatim dari kolom 'Ulasan' untuk sentimen dan emosi,
lalu tambahkan 2 kolom paling kanan: 'evidence_sentiment' dan 'evidence_emotion'.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

NEGATIONS = {
    "tidak", "tdk", "tak", "gak", "ga", "gk", "nggak", "ngga", "enggak", "engga",
    "bukan", "bkn", "belum", "blm", "kurang", "krg", "jangan", "jgn", "not", "no", "tanpa",
}

POS_WORDS = {
    "bagus", "mantap", "mantab", "mantul", "puas", "sesuai", "cepat", "cepet",
    "rapi", "rapih", "oke", "ok", "top", "baik", "recommended", "rekomen",
    "murah", "ori", "original", "berfungsi", "lancar", "awet", "keren", "sukses",
    "terimakasih", "makasih", "thanks", "thank", "luar", "biasa", "aman", "sempurna",
    "good", "nice", "best", "fast", "suka", "senang", "sip", "jos", "joss", "josss",
    "memuaskan", "semoga", "mudah2an",
}

NEG_WORDS = {
    "jelek", "rusak", "patah", "copot", "pecah", "bocor", "karatan", "berantakan",
    "lepas", "jatoh", "jatuh", "konslet", "kecewa", "menyesal", "nyesel", "malu",
    "parah", "buruk", "bad", "silent", "slow", "telat", "lama", "lambat", "mahal",
    "kw", "palsu", "bohong", "tipu", "penipuan", "salah", "cacat", "error",
    "meragukan", "bngung", "bingung", "curiga", "meletuk", "turun", "macet",
    "kecil", "tipis", "kasar", "hilang", "kosong", "kurang", "kotor", "bau",
    "aneh", "mengecewakan", "ribet", "susah", "sulit", "rugi", "kapok",
}

EMOTION_CUES = {
    "joy": {
        "puas", "senang", "suka", "mantap", "mantab", "mantul", "bagus", "sesuai",
        "cepat", "cepet", "rapi", "rapih", "top", "recommended", "rekomen", "oke",
        "ok", "keren", "memuaskan", "terimakasih", "makasih", "thanks", "sip",
        "joss", "josss", "lancar", "berfungsi", "good", "nice", "best", "murah",
    },
    "sadness": {
        "kecewa", "mengecewakan", "sedih", "menyesal", "nyesel", "sayang", "rugi",
        "jatoh", "jatuh", "lepas", "konslet", "rusak", "patah", "pecah", "cacat",
        "salah", "meragukan", "susah", "sulit", "telat", "lama", "tidak bisa",
        "ga bisa", "gk bisa", "tidak sesuai", "not support", "hilang",
    },
    "anger": {
        "parah", "bohong", "tipu", "penipuan", "kapok", "tolong", "perbaiki",
        "cek", "curiga", "bad", "silent", "meletuk", "ketidak telitian", "masalah",
        "komplain", "protes", "tidak baik", "gak nerima", "gk nerima", "blm nerima",
        "belum terima", "kenapa", "knp", "gmn", "gimana", "masa", "malah",
    },
    "disgust": {
        "jelek", "karatan", "malu", "sablon", "sablonan", "gk bngt", "gak banget",
        "tidak layak", "layak apa gak", "not ok", "tidak recommended", "tdk akan beli",
        "tidak akan beli", "copot", "berantakan", "kotor", "bau", "buruk", "parah",
        "kw", "palsu", "murahan", "abal", "tipis",
    },
    "fear": {
        "takut", "khawatir", "cemas", "bingung", "bngung", "semoga", "mudah2an",
        "belum di coba", "belum dicoba", "blm dicoba", "kurang percaya", "meragukan",
        "ori", "kw", "garansi", "terlanjur", "hati2", "hati-hati", "bahaya",
        "berbahaya", "aman", "ukuran nomer berapa", "apa ya",
    },
}

SLANG_NORM = {
    "tdk": "tidak", "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak",
    "ngga": "tidak", "enggak": "tidak", "engga": "tidak", "blm": "belum",
    "bgt": "banget", "bngt": "banget", "dgn": "dengan", "yg": "yang",
    "knp": "kenapa", "gmn": "gimana", "bngung": "bingung", "rapih": "rapi",
    "cepet": "cepat", "jatoh": "jatuh", "bs": "bisa", "jdi": "jadi", "jg": "juga",
    "pd": "pada", "utk": "untuk", "dlm": "dalam", "tnyt": "ternyata", "sgt": "sangat",
}


def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def split_clauses(text: str) -> list[tuple[int, int, str]]:
    """Pecah teks menjadi klausa kontigu dengan mempertahankan offset karakter asli."""
    spans = []
    # Pecah pada tanda baca kalimat/koma/newline atau kata sambung kontras.
    pattern = re.compile(r"(?:[.,!?\n]+|(?<!&#\d)(?<!&#\d\d)(?<!&#\d\d\d)(?<!&#\d\d\d\d);|\s+(?:tapi|tetapi|namun|cuma|tp|padahal)\s+)", re.IGNORECASE)
    last = 0
    for m in pattern.finditer(text):
        start, end = last, m.start()
        if m.group(0).strip().lower() in {"tapi", "tetapi", "namun", "cuma", "tp", "padahal"}:
            # Sertakan kata sambung pada klausa berikutnya agar konteks kontras utuh.
            seg = text[last:m.start()].strip()
            if seg:
                s_idx = text.find(seg, last)
                spans.append((s_idx, s_idx + len(seg), seg))
            last = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
        else:
            seg = text[start:end].strip()
            if seg:
                s_idx = text.find(seg, start)
                spans.append((s_idx, s_idx + len(seg), seg))
            last = m.end()
    if last < len(text):
        seg = text[last:].strip()
        if seg:
            s_idx = text.find(seg, last)
            spans.append((s_idx, s_idx + len(seg), seg))
    if not spans and text.strip():
        s = text.strip()
        idx = text.find(s)
        spans.append((idx, idx + len(s), s))
    return spans


def normalize_token(tok: str) -> str:
    clean = re.sub(r"[^\w]", "", tok.lower())
    return SLANG_NORM.get(clean, clean)


def score_sentiment_clause(clause: str, target_sentiment: str) -> float:
    toks = [normalize_token(t) for t, _, _ in tokenize_with_spans(clause)]
    raw_low = clause.lower()
    score = 0.0
    for i, w in enumerate(toks):
        prev_neg = i > 0 and toks[i - 1] in NEGATIONS
        prev2_neg = i > 1 and toks[i - 2] in NEGATIONS
        negated = prev_neg or prev2_neg
        if w in POS_WORDS:
            val = -1.5 if negated else 1.5
            score += val if target_sentiment == "positif" else -val
        elif w in NEG_WORDS:
            val = 1.0 if negated else -1.5
            score += val if target_sentiment == "positif" else -val
    if target_sentiment == "negatif" and any(n in raw_low for n in ("tidak sesuai", "tidak bisa", "ga bisa", "gk bisa", "not ok", "not support")):
        score += 2.5
    if target_sentiment == "positif" and any(p in raw_low for p in ("sesuai pesanan", "sesuai deskripsi", "cepat sampai", "barang bagus")):
        score += 2.5
    return score


def score_emotion_clause(clause: str, target_emotion: str) -> float:
    toks = [normalize_token(t) for t, _, _ in tokenize_with_spans(clause)]
    raw_low = clause.lower()
    cues = EMOTION_CUES.get(target_emotion, set())
    score = 0.0
    for phrase in cues:
        if " " in phrase and phrase in raw_low:
            score += 2.5
    for i, w in enumerate(toks):
        prev_neg = i > 0 and toks[i - 1] in NEGATIONS
        if w in cues:
            if target_emotion == "joy" and prev_neg:
                score -= 1.5
            else:
                score += 1.5
        if target_emotion in {"sadness", "anger", "disgust"} and prev_neg and w in POS_WORDS:
            score += 1.8
    return score


def trim_long_clause(clause: str, cue_words: set[str], max_words: int = 8) -> str:
    tokens = tokenize_with_spans(clause)
    if len(tokens) <= max_words:
        return clause
    best_idx = 0
    best_hit = -1.0
    for i, (tok, _, _) in enumerate(tokens):
        nw = normalize_token(tok)
        hit = 0.0
        if nw in cue_words:
            hit += 2.0
        if nw in NEGATIONS:
            hit += 1.2
        if hit > best_hit:
            best_hit = hit
            best_idx = i
    start_i = max(0, best_idx - 3)
    end_i = min(len(tokens), start_i + max_words)
    start_i = max(0, end_i - max_words)
    return clause[tokens[start_i][1]:tokens[end_i - 1][2]]


def extract_best_span(text: str, scorer, target: str, cue_words: set[str]) -> str:
    if not text.strip():
        return text
    clauses = split_clauses(text)
    best_clause = clauses[0][2]
    best_score = float("-inf")
    for idx, (_, _, cl) in enumerate(clauses):
        s = scorer(cl, target)
        # Sedikit preferensi klausa akhir jika skor seri (sering memuat konklusi).
        tie_break = idx * 0.01
        if s + tie_break > best_score:
            best_score = s + tie_break
            best_clause = cl
    span = trim_long_clause(best_clause, cue_words, max_words=8)
    assert span in text, f"Span bukan substring verbatim: {span!r}"
    return span


def main():
    parser = argparse.ArgumentParser(
        description="Tambahkan kolom evidence_sentiment dan evidence_emotion (substring verbatim) di paling kanan."
    )
    parser.add_argument(
        "--input",
        default="merged_emotion_gemini_qwen_fixxx.csv",
        help="File CSV input.",
    )
    parser.add_argument(
        "--output",
        default="merged_emotion_gemini_qwen_fixxx_evidence.csv",
        help="File CSV output dengan 2 kolom evidence di paling kanan.",
    )
    args = parser.parse_args()

    df = pd.read_csv(
        args.input,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={"Id Produk": "string", "label": "string"},
    )

    ev_sent = []
    ev_emo = []
    for _, row in df.iterrows():
        ulasan = str(row["Ulasan"])
        sent = str(row["sentimen"]).strip().lower()
        emo = str(row["emosi_gemini"]).strip().lower()

        sent_cues = POS_WORDS if sent == "positif" else NEG_WORDS
        emo_cues = EMOTION_CUES.get(emo, set())

        ev_sent.append(extract_best_span(ulasan, score_sentiment_clause, sent, sent_cues))
        ev_emo.append(extract_best_span(ulasan, score_emotion_clause, emo, emo_cues))

    df["evidence_sentiment"] = ev_sent
    df["evidence_emotion"] = ev_emo
    df.to_csv(args.output, index=False, encoding="utf-8-sig")

    # Validasi 100% substring verbatim
    valid_s = sum(s in u for s, u in zip(df["evidence_sentiment"], df["Ulasan"]))
    valid_e = sum(e in u for e, u in zip(df["evidence_emotion"], df["Ulasan"]))
    print(f"Total baris                 : {len(df)}")
    print(f"Kolom output                : {list(df.columns)}")
    print(f"evidence_sentiment verbatim : {valid_s}/{len(df)}")
    print(f"evidence_emotion verbatim   : {valid_e}/{len(df)}")
    print(f"Disimpan ke                 : {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
