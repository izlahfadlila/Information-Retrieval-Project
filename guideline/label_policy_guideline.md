# Label Policy and Annotation Guideline — Evidence-Aware Sentiment & Emotion (E-Commerce)

```yaml
doc_type: label_policy
guideline_version: v1.0
domain: ulasan_produk_ecommerce_indonesia
input_field: Ulasan (setelah pembersihan entitas HTML & whitespace; kolom Nama Produk tidak digunakan)
sentiment_labels: [positive, negative]
emotion_labels: [joy, sadness, anger, disgust, fear]
excluded_labels: [netral, surprise]
cardinality: single-label untuk sentimen, single-label untuk emosi
dataset_source: FIXXX_merged_emotion_evidence_clean.csv (982 baris; train=782, val=100, test/benchmark=100)
```

> **Konvensi asal aturan.** Setiap ketentuan di dokumen ini dibedakan menjadi:
> - **[SKEMA DATASET]** — struktur dan distribusi yang berasal dari `FIXXX_merged_emotion_evidence_clean.csv`.
> - **[ADAPTASI PROYEK]** — penyesuaian untuk kebutuhan sistem RAG dan TBP Use Case B (mis. normalisasi `positif`/`negatif` ke `positive`/`negative`).
> - **[ATURAN TIM]** — kesepakatan operasional tim untuk menangani ambiguitas, *tie-breaker*, dan *abstention*.

---

## A. Introduction and Scope

### A.1 Tujuan dan Penggunaan Guideline
`[chunk_id: A.1 | section: general_policy | subsection: scope_purpose | label_type: general_policy]`

Dokumen ini menetapkan aturan operasional untuk klasifikasi **sentimen** dan **emosi** pada ulasan produk e-commerce berbahasa Indonesia. Guideline ini digunakan secara seragam oleh empat pihak:
1. **Anotator manusia** saat meninjau atau menambah data.
2. **Sistem RAG & LLM** sebagai sumber pengetahuan (*label policy*) saat melakukan prediksi dan menyusun *rationale*.
3. **Evaluator** saat mengaudit kesesuaian prediksi, *evidence span*, dan *abstention*.
4. **Pipeline preprocessing/training** agar definisi label di model LoRA/QLoRA identik dengan definisi di RAG.

### A.2 Ruang Lingkup Data dan Skema Label
`[chunk_id: A.2 | section: general_policy | subsection: data_scope | label_type: general_policy]`

- **[SKEMA DATASET]** Objek anotasi adalah teks pada kolom **`Ulasan`** (ulasan produk e-commerce berbahasa Indonesia, termasuk bentuk informal, singkatan, typo, dan *code-mixing* Indonesia–Inggris). Kolom `Nama Produk` **tidak** digunakan sebagai fitur masukan maupun konteks retrieval.
- **[ADAPTASI PROYEK]** Teks input dan *evidence span* menggunakan teks yang sudah dibersihkan dari entitas HTML (seperti `&amp;` → `&`, `&#34;` → `"`, `&#40;` → `(`) dan spasi berlebih.
- **[SKEMA DATASET + ADAPTASI PROYEK]** Sistem menggunakan skema **single-label tertutup** untuk kedua dimensi:
  - **Sentimen** (maksimal 1 label): `positive`, `negative` (dinormalisasi dari `positif`/`negatif` pada data sumber; kelas `netral` tidak digunakan).
  - **Emosi** (maksimal 1 label): `joy`, `sadness`, `anger`, `disgust`, `fear` (kelas `surprise` dikeluarkan dari ruang lingkup).
- Pada `train.csv` (`782` baris), panjang `Ulasan` berkisar `1–117` kata (median `8` kata), dengan distribusi: `negative` `422`, `positive` `360`; `joy` `350`, `sadness` `253`, `anger` `111`, `disgust` `46`, `fear` `22`.

---

## B. Sentiment Label Policy

### B.1 Sentimen Positive (`positive`)
`[chunk_id: B.1 | section: sentiment | subsection: positive | label_type: sentiment | label_name: positive]`

- **Definisi konseptual**: Polaritas evaluatif keseluruhan penulis bersifat menyetujui, memuji, puas, atau menilai pengalaman/produk sebagai baik dan memenuhi ekspektasi.
- **Kriteria pemberian label**:
  1. Terdapat pujian eksplisit terhadap kualitas produk, kesesuaian deskripsi, fungsi, harga, atau layanan.
  2. Terdapat ungkapan kepuasan, terima kasih, atau niat membeli ulang (*repeat order*) yang tidak dibatalkan oleh keluhan utama.
  3. Apabila ada kritik minor, evaluasi keseluruhan tetap menyatakan produk layak atau memuaskan.
- **Indikator tekstual**: *bagus, mantap, puas, sesuai pesanan, sesuai deskripsi, cepat sampai, rapi, recommended, ori, berfungsi baik, harga bersahabat, terima kasih*.
- **Batasan dengan `negative`**: Jangan memberi label `positive` hanya karena ada kata sopan (*terima kasih*) jika inti ulasan mengeluhkan keterlambatan ekstrem atau kerusakan produk (lihat `ecom_0958`).
- **Contoh (`train.csv`)**: `ecom_0021` — *"Barang bagus harga murah"* → `positive` (`evidence_sentiment`: *"Barang bagus"*).

### B.2 Sentimen Negative (`negative`)
`[chunk_id: B.2 | section: sentiment | subsection: negative | label_type: sentiment | label_name: negative]`

- **Definisi konseptual**: Polaritas evaluatif keseluruhan penulis bersifat menolak, mengeluh, kecewa, menyalahkan, atau menilai produk/pengalaman sebagai buruk dan tidak memenuhi ekspektasi.
- **Kriteria pemberian label**:
  1. Produk rusak, cacat, tidak berfungsi, palsu/KW, atau tidak sesuai deskripsi/pesanan.
  2. Keluhan keras terhadap penjual (tidak responsif, salah kirim) atau pengiriman yang merugikan.
  3. Ungkapan penyesalan, kerugian, atau peringatan kepada pembeli lain.
- **Indikator tekstual**: *rusak, jelek, tidak berfungsi, tidak sesuai, cacat, patah, kecewa, sia-sia, karatan, copot, lama banget, bad response, kapok, tidak recommended*.
- **Batasan dengan `positive`**: Jika ulasan memuji kemasan/pengiriman di awal tetapi di bagian utama menyebut produk tidak berfungsi/cacat, sentimen dominan adalah `negative`.
- **Contoh (`train.csv`)**: `ecom_0732` — *"Touch screen tidak berfungi"* → `negative` (`evidence_sentiment`: *"tidak berfungi"*).

### B.3 Ulasan Tanpa Polaritas Sentimen yang Jelas
`[chunk_id: B.3 | section: sentiment | subsection: unclear_polarity | label_type: sentiment]`

- Karena skema tidak memiliki kelas `netral`, ulasan yang murni berupa pertanyaan tanpa evaluasi, teks rusak/tidak bermakna, atau pernyataan faktual tanpa penilaian baik/buruk **tidak dipaksakan** ke `positive` atau `negative`.
- Penanganan dan syarat penghentian prediksi (*abstain*) mengikuti aturan pada **Bagian G (Abstention Policy)**.

---

## C. Emotion Label Policy

### C.1 Emosi Joy (`joy`)
`[chunk_id: C.1 | section: emotion | subsection: joy | label_type: emotion | label_name: joy]`

- **Definisi konseptual [ATURAN TIM]**: Keadaan afektif menyenangkan berupa rasa puas, senang, bangga, berterima kasih, atau apresiasi terhadap produk maupun pengiriman.
- **Kriteria pemberian label**: Terdapat ekspresi kepuasan, kesenangan, atau pujian tanpa keluhan utama atas kualitas produk.
- **Indikator tekstual**: *puas, senang, suka, mantap, bagus, sesuai, pas dengan yang dicari, cepat, rapi, trims, recommended, bakal langganan*.
- **Batasan dengan emosi lain**: Berbeda dengan `fear` yang bernuansa harap-harap cemas (*semoga bagus, belum dicoba*), `joy` menyatakan kepuasan yang sudah dirasakan.
- **Contoh (`train.csv`)**: `ecom_0139` — *"pas dengan yang saya cari ... barang bagus"* → `joy` (`evidence_emotion`: *"pas dengan yang saya cari"*).

### C.2 Emosi Sadness (`sadness`)
`[chunk_id: C.2 | section: emotion | subsection: sadness | label_type: emotion | label_name: sadness]`

- **Definisi konseptual [ATURAN TIM]**: Keadaan afektif tidak menyenangkan berupa kekecewaan, penyesalan, atau rasa sedih karena produk atau pengalaman tidak sesuai harapan.
- **Kriteria pemberian label**: Fokus ungkapan ada pada rasa kecewa, kerugian yang dirasakan pembeli, barang cepat rusak/tidak berfungsi, atau salah beli tanpa nada serangan/kemarahan yang dominan.
- **Indikator tekstual**: *kecewa, menyesal, sia-sia, tidak berfungsi, langsung rusak, kekecilan, tidak bisa dipakai, lama banget, :(* .
- **Batasan dengan `anger` dan `disgust`**:
  - Dibanding `anger`: `sadness` berfokus pada **kekecewaan diri/hasil**, sedangkan `anger` menyerang/menyalahkan **agen (penjual/kurir)** dengan nada keras.
  - Dibanding `disgust`: `sadness` menyoroti fungsi gagal atau harapan tidak terpenuhi, sedangkan `disgust` menyoroti kualitas fisik yang dianggap **kotor, murahan, atau menjijikkan**.
- **Contoh (`train.csv`)**: `ecom_0631` — *"Di pake 1 kali doang langsung Bangkar. Ga bisa di cas sia sia dah beli nya juga"* → `sadness` (`evidence_emotion`: *"sia sia dah beli nya juga"*).

### C.3 Emosi Anger (`anger`)
`[chunk_id: C.3 | section: emotion | subsection: anger | label_type: emotion | label_name: anger]`

- **Definisi konseptual [ATURAN TIM]**: Keadaan afektif marah, kesal, atau bermusuhan yang diarahkan kepada penjual, merek, atau kurir dengan nada keras, protes, atau tuntutan.
- **Kriteria pemberian label**: Terdapat penyalahan langsung kepada pihak penjual/kurir, nada protes keras, sindiran tajam, huruf kapital penuh sebagai penekanan emosi, atau tuntutan perbaikan.
- **Indikator tekstual**: *HURUF KAPITAL PENUH, tanda tanya/seru berulang (??, !!), mending gausah diproses, barang rusak dijual, bad response, silent seller, penipuan, tidak teliti, tolong cek*.
- **Batasan dengan `sadness` dan `disgust`**: `anger` menargetkan **pelaku/layanan** (*penjual/kurir*), bukan sekadar mengeluhkan nasib (`sadness`) atau mengejek kualitas bahan (`disgust`).
- **Contoh (`train.csv`)**: `ecom_0880` — *"BARANG RUSAK DIJUAL, KIPAS KAGA MUTER"* → `anger` (`evidence_emotion`: *"KIPAS KAGA MUTER"*).

### C.4 Emosi Disgust (`disgust`)
`[chunk_id: C.4 | section: emotion | subsection: disgust | label_type: emotion | label_name: disgust]`

- **Definisi konseptual [ATURAN TIM]**: Keadaan afektif muak, jijik, atau penolakan keras terhadap kualitas produk yang dinilai sangat buruk, kotor, palsu, atau tidak layak pakai.
- **Kriteria pemberian label**: Penulis menilai produk sebagai tidak layak/murahan/kotor/karatan/abal-abal, menyatakan malu jika diberikan ke orang lain, atau menolak keras produk tersebut.
- **Indikator tekstual**: *jelek banget, karatan, kotor, berantakan, sablonan, ga ori, kualitas not ok, tidak recommended, kena lem, ancur banget, malu*.
- **Batasan dengan `sadness` dan `anger`**: `disgust` menekankan **penolakan estetis/kualitas fisik objek** (*barangnya jijik/abal-abal/tidak layak*), bukan kekecewaan pasif (`sadness`) atau konfrontasi ke penjual (`anger`).
- **Contoh (`train.csv`)**: `ecom_0479` — *"Tidak recommended, kaki tidak bisa masuk, sepatu seperti sablonan, kualitas not ok"* → `disgust` (`evidence_emotion`: *"sepatu seperti sablonan"*).

### C.5 Emosi Fear (`fear`)
`[chunk_id: C.5 | section: emotion | subsection: fear | label_type: emotion | label_name: fear]`

- **Definisi konseptual [ATURAN TIM]**: Keadaan afektif cemas, khawatir, ragu, atau takut bahwa produk rusak, berbahaya, tidak asli, tidak berfungsi, atau merupakan penipuan.
- **Kriteria pemberian label**: Terdapat kekhawatiran atas keselamatan/keaslian/fungsi produk (mis. produk meledak, trauma belanja online, ragu keaslian/garansi, belum dicoba sehingga berharap baik, atau kebingungan yang memicu keraguan fungsi).
- **Indikator tekstual**: *takut, khawatir, ngeri, trauma, berbahaya, meledak, kurang percaya, meragukan, ini ori apa kw, bingung ukuran, belum dicoba semoga bagus*.
- **Batasan dengan `sadness`**: `fear` berorientasi pada **risiko/ketidakpastian atau ancaman keselamatan**, sedangkan `sadness` berorientasi pada kerugian yang sudah terjadi.
- **Contoh (`train.csv`)**: `ecom_0893` — *"Barang baru 24 hari udah mledak.. Ngeriii"* → `fear` (`evidence_emotion`: *"Ngeriii"*).

---

## D. Relationship Between Sentiment and Emotion

### D.1 Dua Dimensi Independen dan Kombinasi Atipikal
`[chunk_id: D.1 | section: sentiment_emotion_relation | subsection: independence_and_atypical | label_type: general_policy]`

- **[ATURAN TIM]** Sentimen (arah evaluasi: `positive`/`negative`) dan emosi (jenis reaksi afektif: 5 kelas) adalah **dua dimensi yang berbeda**. Jangan menyamakan `positive = joy` atau `negative = emosi negatif` secara otomatis.
- **[SKEMA DATASET]** Pada `train.csv`, mayoritas data memang mengikuti pasangan tipikal (`positive`–`joy` `342`, `negative`–`sadness`/`anger`/`disgust`/`fear` `414`), **namun terdapat `26` baris kombinasi atipikal** yang sah karena ulasan e-commerce sering memisahkan evaluasi produk dari pengalaman lain:
  - `negative` + `joy` (`8` baris): memuji produk sesuai/puas, tetapi kecewa pada kurir/ekspedisi atau kekeliruan kecil (`ecom_0772`, `ecom_0810`).
  - `positive` + `sadness` (`13` baris): tetap menilai produk cukup baik/lumayan, tetapi menyesalkan ukuran salah beli atau kendala pemakaian (`ecom_0142`, `ecom_0409`).
  - `positive` + `fear` (`3` baris): menilai positif sambil berharap cemas produk yang belum dicoba berfungsi baik (`ecom_0002`).
- **Catatan audit data**: Pada `train.csv` juga ditemukan `2` baris `positive` + `anger` (mis. `ecom_0149`: *"Bad response...ga ada jawaban setiap di tanya..sangat sangat silent seller"*) yang merupakan *noise* label sentimen bawaan dari data sumber. Dalam anotasi baru dan evaluasi model, teks semacam ini harus dinilai `negative` sesuai Bagian B.2.

---

## E. Special Cases and Ambiguity Handling

### E.1 Sarkasme dan Ironi
`[chunk_id: E.1 | section: special_case | subsection: sarcasm_irony | label_type: general_policy]`

- Sarkasme terjadi ketika kata bernada pujian (*mantap, bagus, hebat, terima kasih*) digunakan untuk menyindir atau mengkritik kegagalan produk/layanan.
- **Aturan**: Tentukan sentimen dan emosi berdasarkan **maksud pragmatis**, bukan makna harfiah kata pujian. Petunjuk umum: kontras dengan fakta negatif di kalimat yang sama, tawa sinis (*hahaha*), atau pertanyaan retoris.
- **Contoh (`train.csv`)**: `ecom_0784` — *"Sekelas official store begini nih? Demi rating pengiriman? Hahaha mending gausah di proses deh, udah basi banget order kapan dikirim kapan"* → `negative`, `anger`.

### E.2 Bahasa Informal, Slang, Singkatan, Typo, dan Code-Mixing
`[chunk_id: E.2 | section: special_case | subsection: informal_and_codemix | label_type: general_policy]`

- Ulasan e-commerce banyak memakai singkatan (*ga/gk/tdk/blm/yg/dgn/bgt*), typo (*berfungi, didelivary, memuaaskan, bangkar, mledak*), serta *code-mixing* Indonesia–Inggris (*fast response, silent seller, not ok, bad response, recomended*).
- **Aturan**: Pahami makna sesuai konteks ulasan Indonesia–Inggris, tetapi **evidence span wajib disalin persis (verbatim)** sesuai ejaan pada `Ulasan` yang sudah dibersihkan (termasuk typo-nya, mis. *"tidak berfungi"*).

### E.3 Negasi dan Konjungsi Kontras
`[chunk_id: E.3 | section: special_case | subsection: negation_and_contrast | label_type: general_policy]`

- **Negasi** (*tidak, tdk, ga, gak, gk, blm, kurang, not*) membalik polaritas kata setelahnya: *tidak sesuai*, *ga ori*, *kurang rapi*, *not ok* → mengarah ke `negative`.
- **Konjungsi kontras** (*tapi, namun, cuma, walaupun, padahal*): klausa setelah kontras sering membawa penilaian utama (*"Barang agak telat tapi sudah saya terima..."*), namun tetap tunduk pada aturan prioritas kualitas produk pada **Bagian H**.
- **Aturan evidence**: Kata negasi **wajib ikut** di dalam `evidence_span` agar bukti tidak bermakna terbalik (tulis *"tidak berfungi"*, bukan *"berfungi"*).

### E.4 Opini Ganda, Ambiguitas, dan Domain Drift
`[chunk_id: E.4 | section: special_case | subsection: multi_opinion_drift | label_type: general_policy]`

- **Opini ganda** (mis. kurir cepat tetapi barang rusak, atau kemasan rapi tetapi barang tidak menyala): selesaikan menggunakan urutan prioritas di **Bagian H** (kualitas produk diutamakan).
- **Ambiguitas tanpa konteks**: sesuai **[ATURAN TIM]**, jika ulasan masih memiliki kecenderungan polaritas yang masuk akal meski agak ragu, **tidak perlu langsung di-*abstain* keduanya**—berikan prediksi terbaik dan tandai skor ketidakpastian (*uncertain*), kecuali memenuhi syarat *abstain* pada **Bagian G**.
- **Domain drift**: istilah baru produk/platform (*instant, same day, ori pabrik, kw super, flash sale*) dievaluasi dari fungsi evaluatifnya dalam konteks kalimat, bukan dari kata tunggal di luar konteks.

---

## F. Evidence Span Policy

### F.1 Input Evidence Span vs. Retrieval Evidence
`[chunk_id: F.1 | section: evidence | subsection: span_and_retrieval_evidence | label_type: general_policy]`

Sesuai kebutuhan TBP Use Case B, sistem membedakan dua jenis bukti:
1. **Input Evidence Span (`evidence_sentiment` dan `evidence_emotion`)**:
   - Potongan teks kontigu yang diambil **verbatim** dari `Ulasan` input (setelah pembersihan entitas HTML & spasi).
   - Panjang ideal `1–8` kata (pada `train.csv`: median `3` kata untuk sentimen dan `3` kata untuk emosi).
   - `evidence_sentiment` menyoroti alasan evaluatif (`positive`/`negative`); `evidence_emotion` menyoroti pemicu/ekspresi afektif. Keduanya boleh sama bila satu frasa memuat keduanya.
   - Kata negasi wajib disertakan.
2. **Knowledge Base Retrieval Evidence**:
   - Chunk aturan dari `label_policy_guideline.md` dan contoh berizin yang **hanya** diambil dari `data/splits/train.csv`.
   - Data dari `val.csv` dan `test.csv`/`benchmark.csv` **dilarang keras** masuk ke indeks RAG maupun contoh *few-shot* untuk mencegah *data leakage*.

### F.2 Penanganan Bukti Lemah atau Tidak Cukup
`[chunk_id: F.2 | section: evidence | subsection: insufficient_evidence | label_type: general_policy]`

- Jika tidak ada satu pun potongan teks verbatim yang mendukung label emosi (mis. ulasan hanya fakta datar *"barang sudah sampai"*), jangan mengarang evidence; terapkan *abstain* pada emosi sesuai **Bagian G**.
- Jika ada dua frasa terpisah yang sama-sama relevan, pilih frasa yang paling langsung mendukung label dominan sesuai **Bagian H**.

---

## G. Abstention Policy

### G.1 Aturan Abstain Asimetris dan Kondisi Wajib Abstain
`[chunk_id: G.1 | section: abstention | subsection: rules_and_conditions | label_type: general_policy]`

**[ATURAN TIM]** Penerapan *abstain* mengikuti aturan **asimetris** berikut:
1. **Abstain keduanya (`sentiment = abstain`, `emotion = abstain`)** — diperbolehkan bila tidak ada bukti polaritas maupun emosi.
2. **Sentimen ada, emosi abstain (`sentiment ∈ {positive, negative}`, `emotion = abstain`)** — diperbolehkan bila ulasan jelas menilai baik/buruk secara datar, tetapi tidak menunjukkan satu pun dari 5 emosi dengan cukup jelas.
3. **Sentimen abstain, emosi ada (`sentiment = abstain`, `emotion ∈ 5 kelas`) — DILARANG.** Jangan pernah mengeluarkan label emosi apabila sentimennya sendiri tidak dapat ditentukan. Jika sentimen tidak jelas, emosi juga harus `abstain`.

**Kondisi yang memicu `abstain`:**
- **Keduanya `abstain`**: teks kosong/rusak, hanya angka/simbol, pertanyaan informatif murni tanpa evaluasi maupun kecemasan, atau di luar cakupan ulasan produk.
- **Hanya emosi `abstain`**: ulasan mengandung penilaian singkat/datar tanpa ekspresi afektif yang memadai untuk membedakan 5 emosi, atau beberapa emosi bertentangan tanpa dapat diputuskan oleh **Bagian H**.
- **Pembedaan ketidakpastian vs. ketidakcukupan bukti**:
  - *Ketidakpastian klasifikasi* (`uncertain`): bukti ada, tetapi dua label sama-sama masuk akal → tetap beri prediksi terbaik + laporkan *confidence/uncertainty* rendah (tidak perlu *abstain* keduanya).
  - *Ketidakcukupan informasi* (`abstain`): bukti tekstual tidak ada atau terlalu minim untuk dipertanggungjawabkan.

---

## H. Annotation Decision Procedure

### H.1 Urutan Langkah Keputusan dan Aturan Tie-Breaker
`[chunk_id: H.1 | section: decision_procedure | subsection: step_by_step_and_tiebreaker | label_type: general_policy]`

Ikuti urutan langkah berikut untuk setiap `Ulasan`:
1. **Cek kelayakan teks**: pastikan teks bersih terbaca dan bukan di luar cakupan; jika tidak layak → `abstain` keduanya (Bagian G).
2. **Tentukan Sentimen (`positive` / `negative`)**: evaluasi polaritas dominan sesuai Bagian B dan aturan negasi/sarkasme (Bagian E). Jika tidak ada polaritas yang jelas → `abstain` keduanya (sentimen tidak boleh `abstain` sendirian).
3. **Ekstrak `evidence_sentiment`**: salin substring verbatim dari `Ulasan` yang paling mendukung keputusan sentimen (sertakan negasi).
4. **Tentukan Emosi (`joy` / `sadness` / `anger` / `disgust` / `fear`)**: identifikasi indikasi emosi sesuai Bagian C.
5. **Terapkan *Single-Emotion Tie-Breaker* jika muncul >1 indikasi emosi [ATURAN TIM]**:
   - **Prioritas 1 — Kualitas & fungsi produk**: emosi terkait kondisi/fungsi/keaslian **produk** mengalahkan emosi terkait pengiriman, kemasan, atau kecepatan respon penjual. *(Contoh: pengiriman cepat `joy` tetapi produk cacat `sadness` → pilih `sadness`.)*
   - **Prioritas 2 — Ekspresi eksplisit vs. implisit**: kata emosi atau reaksi afektif eksplisit (*kecewa, ngeri, puas, malu*) mengalahkan inferensi situasional semata.
   - **Prioritas 3 — Klausa utama setelah kontras**: jika masih imbang pada aspek yang sama, klausa setelah *tapi/namun/cuma* diprioritaskan.
   - **Prioritas 4 — Tidak terselesaikan**: jika tetap tidak dapat diputuskan secara meyakinkan → `emotion = abstain` (sementara `sentimen` tetap dipertahankan).
6. **Ekstrak `evidence_emotion`**: salin substring verbatim dari `Ulasan` yang paling mendukung emosi terpilih.
7. **Keluarkan output terstruktur**: sertakan `sentiment`, `emotion`, `evidence_sentiment`, `evidence_emotion`, `confidence`/`uncertainty`, `rationale`, dan `guideline_version: "v1.0"`.

---

## I. Annotation Examples and Edge Cases

### I.1 Contoh Terverifikasi dari Train Split (`data/splits/train.csv`)
`[chunk_id: I.1 | section: examples | subsection: train_verified_examples | label_type: general_policy]`

| ID (`train.csv`) | Ulasan (bersih) | Sentimen | Emosi | Evidence Sentimen | Evidence Emosi | Alasan Keputusan |
|---|---|---|---|---|---|---|
| `ecom_0021` | `Barang bagus harga murah` | `positive` | `joy` | `Barang bagus` | `harga murah` | Pujian kualitas produk dan harga yang memuaskan (B.1, C.1). |
| `ecom_0631` | `Di pake 1 kali doang langsung Bangkar. Ga bisa di cas sia sia dah beli nya juga` | `negative` | `sadness` | `langsung Bangkar` | `sia sia dah beli nya juga` | Produk langsung rusak dan memicu penyesalan pembelian (B.2, C.2). |
| `ecom_0784` | `Sekelas official store begini nih? Demi rating pengiriman? Hahaha mending gausah di proses deh, udah basi banget order kapan dikirim kapan` | `negative` | `anger` | `mending gausah di proses deh` | `mending gausah di proses deh` | Sindiran sarkastis dan protes keras ke penjual atas pengiriman (E.1, C.3). |
| `ecom_0479` | `Tidak recommended, kaki tidak bisa masuk, sepatu seperti sablonan, kualitas not ok` | `negative` | `disgust` | `kualitas not ok` | `sepatu seperti sablonan` | Penolakan keras atas kualitas fisik/bahan produk + negasi (E.3, C.4). |
| `ecom_0893` | `Barang baru 24 hari udah mledak.. Ngeriii` | `negative` | `fear` | `udah mledak` | `Ngeriii` | Ancaman keselamatan/kerusakan berat dan ekspresi ngeri (B.2, C.5). |
| `ecom_0772` | `Order pakai Jnt tapi dikirim pakai POS Barang sesuai pesanan dan packing rapi. Terimakasih` | `negative` | `joy` | `Order pakai Jnt tapi dikirim pakai POS` | `Barang sesuai pesanan dan packing rapi` | Kombinasi atipikal: keluhan ekspedisi (`negative`) namun puas pada barang & packing (`joy`) (D.1). |
| `ecom_0142` | `salah beli, kekecilan. kualitas lumayan lah` | `positive` | `sadness` | `kualitas lumayan lah` | `salah beli, kekecilan` | Kombinasi atipikal: kualitas produk dinilai cukup baik (`positive`), namun menyesal salah ukuran (`sadness`) (D.1). |
| `ecom_0002` | `Barang agak telat tapi sudah saya terima cuma belum di coba ,semoga bagus barang nya..` | `positive` | `fear` | `semoga bagus barang nya` | `Barang agak telat` | Harapan positif disertai kecemasan karena produk belum dicoba (D.1, C.5). |

### I.2 Contoh Ilustrasi Kasus Abstention (Bukan Data Asli Dataset)
`[chunk_id: I.2 | section: examples | subsection: abstention_illustrations | label_type: general_policy]`

> **Catatan:** Karena seluruh baris `FIXXX_merged_emotion_evidence_clean.csv` sudah memiliki label sentimen dan emosi, contoh di bawah ini merupakan **ilustrasi buatan** (bukan data asli) untuk memandu skenario *abstain* pada inferensi nyata.

1. **Keduanya `abstain` (pertanyaan informatif murni)**
   - Ulasan (ilustrasi): *"Ini panjang kabelnya berapa meter ya kak?"*
   - Keputusan: `sentiment = abstain`, `emotion = abstain`.
   - Alasan: Pertanyaan netral tanpa evaluasi kualitas maupun indikasi cemas/marah (G.1).
2. **Sentimen `negative`, emosi `abstain` (keluhan datar tanpa afek jelas)**
   - Ulasan (ilustrasi): *"Warna yang dikirim biru, padahal di foto hitam."*
   - Keputusan: `sentiment = negative` (`evidence_sentiment`: *"Warna yang dikirim biru, padahal di foto hitam"*), `emotion = abstain`.
   - Alasan: Ketidaksesuaian pesanan jelas bernilai `negative`, tetapi tidak cukup bukti afektif untuk memilih antara `sadness`, `anger`, atau `disgust` (G.1).
3. **Kasus dilarang (tidak boleh terjadi)**
   - Jika sentimen tidak dapat ditentukan (`sentiment = abstain`), maka emosi **wajib** `abstain` juga (G.1).
