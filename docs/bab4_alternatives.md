# BAB 4 — alternatif yang disimpan untuk revert

## §4.1.2 paragraf SMOTE: versi "perubahan AUPRC akibat SMOTE" (Varian A)

Disimpan 2026-12-15 atas permintaan penulis ("jaga-jaga ... ingat apabila saya ingin
revert nanti"). Varian ini diganti oleh Varian B (persentase AUPRC terhadap model
terbaik per seed, dipisah menurut SMOTE; `<fig-4-smote-stabilitas>`). Penulis meminta
agar, bila Varian A dipakai kembali, kalimat "FedXGBllr paling stabil secara
keseluruhan, sedangkan GBM paling tidak terpengaruh SMOTE" disertakan — sudah
ditambahkan di bawah.

Ukuran Varian A: perubahan AUPRC model itu sendiri, (AUPRC dengan SMOTE ÷ AUPRC tanpa
SMOTE − 1) × 100%, per seed, pada 5 blok federated berpasangan (50 titik per model).
Berbeda dari Gambar `<fig-4-stabilitas>` (persentase terhadap model terbaik) —
itulah alasan penulis beralih ke Varian B.

### Cara revert

1. Di `buku/content.typ` §4.1.2, ganti paragraf Varian B beserta blok
   `#figure(... ) <fig-4-smote-stabilitas>` dan komentar sumbernya dengan teks di bawah.
2. Di `analysis/figures/make_all.py` `GENERATORS`, ganti
   `"fig-4-smote-stabilitas.png": "fig_4_smote_stabilitas.py"` dengan
   `"fig-4-smote-change.png": "fig_4_smote_change.py"`.
3. `python analysis/figures/fig_4_smote_change.py` (skrip masih ada dan masih
   memeriksa setiap angka di paragraf), lalu `typst compile buku/thesis.typ buku/thesis.pdf`.
4. Perbarui peta gambar di `CLAUDE.md` (label dan caption Gambar 4.3).

### Teks Typst (sudah dengan kalimat tambahan)

```typst
Selain itu, SMOTE dapat membuat performa model federated kurang stabil karena pada sebagian eksekusi AUPRC turun drastis setelah SMOTE diterapkan. @fig-4-smote-change menyajikan perubahan AUPRC akibat SMOTE pada setiap seed untuk lima blok yang memiliki pasangan tanpa SMOTE dan dengan SMOTE. Penurunan terbesar terjadi pada FFD dan FT-Transformer, yaitu 70,9% dan 70,7%, yang keduanya menggunakan accuracy-weighted FedAvg. Sebaliknya, GBM tidak pernah turun lebih dari 0,8%, dan penurunan terbesar FedXGBllr sebesar 19,8%. Ketujuh penurunan yang melebihi 20% seluruhnya terjadi pada BAF Non-IID seed 2, 3, dan 42, yaitu tiga pada FFD, tiga pada FT-Transformer, dan satu pada LR. Adapun kenaikan besar FT-Transformer dan SVM pada PaySim berasal dari AUPRC tanpa SMOTE yang sangat rendah pada PaySim Non-IID seed 7 dan 6, yaitu 0,478 dan 0,431. Meskipun demikian, median perubahan AUPRC FFD dan FT-Transformer tetap positif, yaitu 2,2% dan 3,5%. Dengan kata lain, SMOTE tidak menurunkan performa secara umum, tetapi menambah risiko penurunan drastis pada partisi tertentu. Dengan demikian, FedXGBllr paling stabil secara keseluruhan, sedangkan GBM paling tidak terpengaruh SMOTE. Mekanisme penurunan tersebut dibahas pada Subbab 4.2.2.

#figure(
  image("resources/fig-4-smote-change.png"),
  caption: [Perubahan AUPRC akibat SMOTE pada setiap seed dan blok federated berpasangan],
) <fig-4-smote-change>

// Perubahan = AUPRC dengan SMOTE / AUPRC tanpa SMOTE − 1 pada seed, dataset, partisi, dan model yang sama (metrics_long.csv v2); 5 blok × 10 seed = 50 pasangan per model.
```

## §4.3.3 paragraf fitur BAF dan `<tab-4-rq3-baf-feature>`

Disimpan 2026-12-16. Diganti oleh draf contoh PaySim (`<tab-4-rq3-paysim-feature>`) atas usulan
penulis ("bagaimana jika menganalisa contoh dari paysim?"). Angka dicek oleh
`analysis/rq3_ten_seeds.py` sebelum diganti (kunci `baf_top5`, `baf_always`, kini dihapus dari
`STATED`; fungsi `top5(seed, "baf")` masih ada). Blok asli, letakkan kembali sebelum paragraf
"Secara keseluruhan" di §4.3.3:

```typst
BAF memiliki nama fitur yang dapat dibaca sehingga isi penjelasannya dapat diperiksa langsung. Fitur yang paling sering masuk lima fitur terpenting pada 10 seed adalah `prev_address_months_count_missing`, `phone_home_valid`, `has_other_cards`, dan `keep_alive_session`, yang masuk lima teratas pada seluruh sepuluh seed, sebagaimana disajikan pada @tab-4-rq3-baf-feature.

// TODO(penulis): tafsiran singkat apakah fitur tersebut masuk akal sebagai indikator fraud aplikasi rekening (placeholder draf).
// CLAUDE: "BAF merupakan satu-satunya dataset dengan nama fitur yang dapat dibaca" diubah karena fitur PaySim juga bernama
// (amount, type_*, saldo); hanya ULB yang berupa komponen PCA.
// Lima fitur per seed: aturan tab-4-fitur-baf (analysis/book_numbers.py top5_overall) pada 12 konfigurasi federated tanpa SMOTE.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Fitur], [Peringkat pada seed 42], [Jumlah seed dalam lima teratas]),
    [`prev_address_months_count_missing`], [1], [10],
    [`phone_home_valid`], [2], [10],
    [`has_other_cards`], [3], [10],
    [`housing_status_BA`], [4], [5],
    [`keep_alive_session`], [5], [10],
  ),
  caption: [Lima fitur terpenting pada BAF di 10 seed],
) <tab-4-rq3-baf-feature>
```
