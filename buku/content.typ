//=============================================================================
// ISI TUGAS AKHIR — Amadeo Yesa (5025231160)
// BAB 1–3 berasal dari Proposal TA v2.1 dan telah direvisi penulis; BAB 4–5 berdasarkan
// hasil sepuluh seed (SVM v2). Seluruh bab selesai ditinjau penulis pada 2026-12-19.
//
// Catatan teknis:
//   - Penomoran persamaan mengikuti nomor bab (mis. (2.1)) secara otomatis.
//   - Gambar & tabel memakai #figure; referensi silang memakai @label sehingga
//     nomor "Gambar 2.1" / "Tabel 3.1" dihasilkan otomatis oleh template.
//   - Sitasi memakai @key (parentetis) atau #cite(<key>, form: "prose")
//     (naratif "Penulis (Tahun)").
//=============================================================================

#counter(page).update(1)
#set page(numbering: "1")

// Penomoran persamaan per-bab: (nomor-bab . nomor-persamaan)
#set math.equation(supplement: [Persamaan], numbering: n => {
  let ch = counter(heading.where(level: 1)).get().first()
  numbering("(1.1)", ch, n)
})

// ---------------------------------------------------------------------------
// BAB 1 — PENDAHULUAN
// ---------------------------------------------------------------------------

= PENDAHULUAN

== Latar Belakang

Perkembangan transformasi digital sektor keuangan telah mendorong peningkatan
volume transaksi elektronik sekaligus memperluas ancaman kecurangan finansial
(financial fraud). Laporan Association of Certified Fraud Examiners (ACFE)
menunjukkan bahwa organisasi global kehilangan rata-rata 5% dari pendapatan
tahunan mereka akibat fraud dengan kerugian median per kasus mencapai
USD 145.000 @acfe2024. Di sisi lain, kompleksitas metode financial fraud terus
berkembang sehingga pendekatan deteksi tradisional berbasis rule-based menjadi
semakin tidak memadai karena keterbatasannya dalam menangkap pola anomali yang
dinamis dan terus beradaptasi @hilal2022. Maka dari itu, pendekatan berbasis
machine learning (ML) telah digunakan secara luas untuk mendeteksi pola fraud
melalui analisis data historis transaksi.

Adapun sebagian besar implementasi ML pada fraud detection masih bersifat
terpusat (centralized) yang mengharuskan agregasi data mentah dari berbagai
sumber institusi ke satu titik terpusat. Implementasi ini menimbulkan masalah
terkait privasi, kerahasiaan data nasabah, dan kepatuhan terhadap regulasi
seperti General Data Protection Regulation (GDPR) serta Undang-Undang Nomor 27
Tahun 2022 tentang Perlindungan Data Pribadi (PDP). Hal ini menghambat
kolaborasi antar lembaga keuangan untuk menghasilkan sumber data yang global
untuk membangun model deteksi fraud yang robust.

Federated Learning (FL) muncul sebagai pendekatan alternatif yang memungkinkan
beberapa pihak melatih model secara kolaboratif tanpa memindahkan data mentah
dari masing-masing sumber @mcmahan2023fedavg. Dalam pendekatan ini, training
model dilakukan secara lokal pada setiap client dan hanya parameter atau
model baru yang dipindahkan ke server pusat untuk diagregasi. Pendekatan
ini relevan dalam sektor keuangan karena memungkinkan kolaborasi antar institusi
dengan menghindari perpindahan data mentah selama training meskipun perpindahan
parameter atau model tetap memerlukan perhatian terhadap kebocoran informasi
@kairouz2021. Beberapa studi terkini telah mengeksplorasi penerapan FL dalam
fraud detection, seperti pendekatan berbasis Graph Neural Network @tang2024
serta integrasi Explainable Artificial Intelligence (XAI) untuk meningkatkan
transparansi model @aljunaid2025.

Walaupun demikian, implementasi FL untuk sektor keuangan masih menghadapi tiga
tantangan fundamental. Pertama, distribusi data antar institusi umumnya bersifat
non-independent and identically distributed (Non-IID) karena setiap bank
memiliki karakteristik nasabah, segmentasi pasar, dan profil risiko yang
berbeda. Heterogenitas data ini terbukti menurunkan performa model FL terutama
pada algoritma agregasi standar seperti FedAvg @li2021noniid. Kedua, fraud
detection juga menghadirkan permasalahan class imbalance yang ekstrem di mana
proporsi transaksi fraud terhadap transaksi sah sering kali kurang dari 1%
@lopezrojas2016paysim. Hal ini menjadi lebih parah dalam implementasi FL karena
beberapa client mungkin memiliki sangat sedikit atau bahkan tidak memiliki sampel
kelas minoritas. Ketiga, sebagian besar paradigma agregasi FL yang sudah ada
dirancang khusus untuk model berbasis gradient descent, sementara model berbasis
tree yang justru terbukti unggul untuk data tabular masih kurang terintegrasi
dalam implementasi FL @grinsztajn2022.

Model berbasis tree, khususnya Extreme Gradient Boosting (XGBoost), telah
menjadi pilihan utama untuk klasifikasi pada data tabular karena kemampuannya
menangani missing value, fitur heterogen, dan interaksi non-linear secara
efisien @chen2016xgboost. Karakteristik yang dimiliki model berbasis tree ini
sangat relevan untuk fraud detection yang umumnya berbasis data transaksional
terstruktur. Namun, implementasi XGBoost dalam FL mengalami masalah yang
mendasar di mana training XGBoost konvensional dalam FL mengharuskan pertukaran
gradient dan hessian per-node. Hal ini mengakibatkan risiko kebocoran privasi
karena gradient dapat digunakan untuk merekonstruksi data mentah dan juga
mengakibatkan frekuensi komunikasi yang sangat tinggi bergantung pada kedalaman
dan jumlah tree @zhu2019deepleakage. Sebagai solusi,
#cite(<ma2023fedxgbllr>, form: "prose") memperkenalkan FedXGBllr (Federated
XGBoost with Learnable Learning Rates), yaitu sebuah kerangka gradient-less yang
mengagregasi tree ensembles antar client dan mempelajari bobot kontribusi setiap
pohon melalui one-layer 1D Convolutional Neural Network. Pendekatan ini terbukti
menurunkan communication overhead hingga 25--700 kali lipat sekaligus
menghilangkan kebutuhan untuk berbagi gradient.

Meskipun FedXGBllr menawarkan kontribusi yang signifikan sebagai solusi dalam
implementasi FL untuk fraud detection, evaluasi asli FedXGBllr dilakukan
pada dataset publik berskala umum seperti HIGGS, SUSY, dan a9a yang tidak
memiliki karakteristik sektor keuangan. Dataset-dataset tersebut tidak memiliki
class imbalance ekstrem maupun struktur fitur transaksional pada fraud detection
sehingga performa FedXGBllr pada kondisi partisi Non-IID dengan rasio kelas
minoritas di bawah 1% masih belum dieksplorasi. Selain itu, studi lainnya
seperti #cite(<aljunaid2025>, form: "prose") yang telah menerapkan FL untuk
fraud detection dengan model konvensional seperti Logistic Regression, Support
Vector Machine, dan Gradient Boosting Machine dengan agregasi best-model
selection belum membandingkan dengan kerangka berbasis tree modern seperti
FedXGBllr.

Selain model parametrik dan model berbasis tree, implementasi model deep
learning pada FL juga dipertimbangkan untuk financial fraud detection. Model deep
learning yang digunakan adalah FFD yang menggunakan arsitektur 1D Convolutional
Neural Network dan model tabular Transformer, yaitu FT-Transformer
@gorishniy2021fttransformer.
Penambahan kedua model tersebut memperluas perbandingan agar mencakup
karakteristik model parametrik, model berbasis tree, dan model berbasis deep
learning dalam menghadapi distribusi data yang heterogen dalam konteks financial
fraud.

Dalam sektor keuangan, aspek lain yang juga menjadi perhatian adalah
explainability. Model fraud detection tidak cukup hanya akurat tetapi juga harus
dapat dijelaskan kepada auditor, regulator, dan juga nasabah @bussmann2021.
SHapley Additive exPlanations (SHAP) telah menjadi standar interpretasi model ML
karena dasar game theory yang konsisten @lundberg2017shap. Namun, penerapan SHAP
pada lingkungan FL menimbulkan pertanyaan terkait stabilitas hasil interpretasi
antar client ketika model dilatih di bawah kondisi data yang heterogen dan juga
terkait pengaruh distribusi data antar client pada feature importance yang
diperoleh.
#cite(<aljunaid2025>, form: "prose") telah mempertimbangkan XAI pada FL namun
belum menganalisis secara spesifik bagaimana paradigma agregasi yang berbeda memengaruhi stabilitas interpretasi antar client di bawah heterogenitas data.

Berdasarkan penjelasan tersebut, terdapat tiga celah penelitian yang saling
terkait. Pertama, minimnya eksplorasi model berbasis tree dalam FL untuk
financial fraud detection khususnya pada kerangka gradient-less seperti
FedXGBllr. Kedua, belum adanya perbandingan sistematis antara model dengan
agregasi gradient (LR dan SVM dengan FedAvg), GBM dengan agregasi best-model
selection, model deep learning dengan agregasi accuracy-weighted FedAvg, dan model dengan tree ensemble aggregation (FedXGBllr) dalam satu kerangka eksperimen yang terkontrol. Ketiga, belum adanya
analisis mengenai dampak FL pada kondisi Non-IID dan class imbalance ekstrem
terhadap stabilitas interpretasi SHAP antar client.

Penelitian ini dilakukan untuk menjawab ketiga celah tersebut melalui evaluasi
komparatif yang sistematis. Dataset PaySim @lopezrojas2016paysim, yang merupakan
simulasi transaksi mobile money dengan rasio fraud sekitar 0,13%, digunakan
sebagai benchmark karena karakteristiknya yang merepresentasikan tantangan nyata
deteksi fraud pada sektor keuangan. Selain itu, digunakan pula dataset ULB
Credit Card yang bersifat riil namun dengan fitur yang dianonimkan, serta
dataset Bank Account Fraud (BAF) @jesus2022baf, yaitu data sintetis yang
dikembangkan berdasarkan data nyata dengan fitur bermakna sehingga memperkuat
interpretabilitas. Skenario Non-IID dibentuk melalui partisi Dirichlet untuk
merefleksikan heterogenitas data antar institusi dan kerangka kerja Flower
@beutel2022flower digunakan sebagai infrastruktur simulasi FL.

== Rumusan Masalah

Berdasarkan latar belakang yang telah diuraikan, penelitian ini merumuskan tiga
pertanyaan penelitian sebagai berikut:

+ Bagaimana perbandingan performa model Federated Learning berbasis tree, model
  berbasis gradient, dan model deep learning dalam mendeteksi financial fraud?
+ Bagaimana pengaruh heterogenitas distribusi data (IID dan Non-IID) serta
  penanganan class imbalance (SMOTE) terhadap performa model dalam Federated
  Learning?
+ Bagaimana karakteristik explainability model Federated Learning berbasis
  tree, model berbasis gradient, dan model deep learning, ditinjau dari
  konsistensi feature importance berbasis SHAP antar client dan stabilitasnya
  di bawah kondisi Non-IID?

== Batasan Masalah

Agar penelitian ini terfokus, terarah, dan dapat dipertanggungjawabkan secara
metodologis, ditetapkan sejumlah batasan masalah sebagai berikut:

+ Penelitian ini dibatasi pada deteksi financial fraud dengan paradigma
  training cross-silo Federated Learning (FL) yang disimulasikan dengan
  menggunakan kerangka kerja Flower @beutel2022flower. Validation set dan test set
  dipertahankan secara terpusat sebagai penyederhanaan simulasi dengan training
  set dipartisikan kepada lima client.
+ Model yang dievaluasi dalam penelitian ini terbatas pada enam algoritma, yaitu
  Logistic Regression (LR), Support Vector Machine (SVM), Gradient Boosting
  Machine (GBM), Financial Fraud Detection network (FFD), dan tabular
  Transformer (FT-Transformer), serta FedXGBllr
  @ma2023fedxgbllr.
+ Paradigma agregasi yang digunakan dalam penelitian ini terbatas pada empat paradigma, yaitu FedAvg untuk model parametrik (LR, SVM), best-model selection
  untuk GBM, accuracy-weighted FedAvg untuk model deep learning (FFD, FT-Transformer),
  serta tree ensemble aggregation dengan learnable learning rates untuk
  FedXGBllr.
+ Heterogenitas data antar client disimulasikan melalui partisi Dirichlet dengan
  eksperimen membandingkan kondisi IID dengan Non-IID pada
  $alpha$ = 0,5.
+ Teknik penanganan class imbalance yang dibandingkan sebagai perlakuan
  eksperimen adalah SMOTE (Synthetic Minority Oversampling Technique) dan tanpa
  SMOTE. SMOTE diterapkan pada data training masing-masing client untuk
  skenario federated secara lokal serta pada training set terpusat untuk
  baseline. Target rasio minoritas terhadap mayoritas ditetapkan sebesar 1:100
  dengan K-Nearest Neighbors $k = 5$.
+ Analisis explainability dibatasi pada SHapley Additive exPlanations (SHAP)
  @lundberg2017shap, lebih tepatnya LinearSHAP, TreeSHAP, dan KernelSHAP.
  Variasi estimator KernelSHAP diperiksa melalui pengulangan seed dan
  pemeriksaan dilakukan secara post-hoc dalam lingkungan simulasi.

== Tujuan

Berdasarkan rumusan masalah yang telah ditetapkan, penelitian ini memiliki tiga
tujuan utama yang saling terkait, yaitu:

+ Mengevaluasi dan membandingkan performa model Federated Learning berbasis
  tree, model berbasis gradient, dan model deep learning dalam mendeteksi
  financial fraud.
+ Menganalisis pengaruh heterogenitas distribusi data (IID dan Non-IID) serta
  penanganan class imbalance (SMOTE) terhadap performa model dalam Federated
  Learning.
+ Menganalisis karakteristik explainability model Federated Learning berbasis
  tree, model berbasis gradient, dan model deep learning, ditinjau dari
  konsistensi feature importance berbasis SHAP antar client dan stabilitasnya
  di bawah kondisi Non-IID.

== Manfaat

Penelitian ini diharapkan memberikan manfaat baik secara teoretis maupun praktis
sebagai berikut:

+ Memperkaya literatur Federated Learning dengan menyediakan benchmark
  komparatif yang mencakup empat paradigma agregasi, yaitu FedAvg untuk model
  parametrik, best-model selection untuk GBM, accuracy-weighted FedAvg untuk
  model deep learning, dan tree ensemble aggregation berbasis learnable learning
  rates untuk FedXGBllr dalam satu kerangka eksperimen pada tiga dataset deteksi
  financial fraud.
+ Memberikan bukti empiris mengenai performa FedXGBllr pada data fraud dengan
  class imbalance dan partisi Dirichlet Non-IID sebagai perluasan evaluasi dari
  dataset publik berskala umum yang digunakan pada penelitian asalnya.
+ Memberikan kontribusi awal terhadap kajian Explainable Federated Learning
  melalui analisis stabilitas interpretasi SHAP antar client dan antar paradigma
  agregasi yang masih jarang ditelaah dalam literatur.
+ Menjadi dasar metodologis bagi pengembangan kerangka evaluasi yang
  menggabungkan performa deteksi dan stabilitas interpretasi pada model FL
  parametrik, berbasis tree, dan deep learning untuk data tabular, termasuk
  pemeriksaan variasi estimator SHAP sebelum menarik kesimpulan mengenai
  perbedaan antar client.

= TINJAUAN PUSTAKA

== Hasil Penelitian Terdahulu

=== Deteksi Financial Fraud Berbasis Machine Learning dan Deep Learning Terpusat

Penelitian deteksi fraud secara terpusat telah berkembang pesat selama satu
dekade terakhir yang berfokus pada arsitektur deep
learning. #cite(<sharma2022>, form: "prose") mengembangkan pendekatan credit
card fraud detection berbasis Auto-Encoder yang digabungkan dengan klasifikasi
deep neural network. Auto-encoder digunakan untuk mempelajari representasi
laten dari pola transaksi normal sedangkan transaksi yang menunjukkan
rekonstruksi dengan error tinggi diklasifikasikan sebagai anomali. Pendekatan
ini berhasil meningkatkan kemampuan deteksi pada data dengan class imbalance
namun tetap dalam kondisi terpusat di mana seluruh data transaksi dikumpulkan
pada satu titik komputasi.

Pengembangan lebih lanjut dilakukan oleh #cite(<baghdadi2024>, form: "prose")
yang mengusulkan pendekatan ensemble learning yang menggabungkan energy-based
Restricted Boltzmann Machine (RBM) dengan extended Long Short-Term Memory
(xLSTM) untuk predictive analytics pada deteksi fraud kartu kredit. Hasil
eksperimen menunjukkan bahwa kombinasi pembelajaran representasi berbasis
energi dengan arsitektur sekuensial mampu menangkap pola temporal yang kompleks
pada transaksi finansial. Meskipun kedua penelitian tersebut menunjukkan
keunggulan performa, keduanya beroperasi dalam kondisi terpusat. Selain itu,
model-model berbasis deep learning tersebut bersifat black-box sehingga aspek
interpretabilitas menjadi sulit dipenuhi tanpa metode XAI tambahan.

Ringkasan kedua penelitian tersebut beserta hubungannya dengan penelitian ini disajikan pada @tab-2-terpusat.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Penelitian], [Penjelasan singkat], [Hubungan dengan penelitian ini]),
    [#cite(<sharma2022>, form: "prose")],
    [Auto-Encoder mempelajari pola transaksi normal, lalu transaksi dengan reconstruction error tinggi diklasifikasikan sebagai anomali oleh deep neural network. Pendekatan ini meningkatkan deteksi pada data dengan class imbalance.],
    [Menunjukkan kemampuan deep learning pada data fraud yang tidak seimbang, tetapi dalam kondisi terpusat. Penelitian ini melatih model deep learning, yaitu FFD dan FT-Transformer, secara federated dan menjelaskannya dengan SHAP.],

    [#cite(<baghdadi2024>, form: "prose")],
    [Ensemble energy-based RBM dan xLSTM digunakan untuk menangkap pola temporal yang kompleks pada transaksi kartu kredit.],
    [Model dilatih secara terpusat dan bersifat black-box. Penelitian ini menggunakan pelatihan terpusat sebagai pembanding bagi pelatihan federated dan menerapkan SHAP pada setiap model.],
  ),
  caption: [Penelitian terdahulu tentang deteksi fraud terpusat],
) <tab-2-terpusat>

=== Penerapan Federated Learning untuk Deteksi Financial Fraud

Sebagai jawaban atas keterbatasan kondisi terpusat atau centralized, sejumlah
peneliti mulai mengeksplorasi penerapan Federated Learning untuk deteksi
financial fraud. #cite(<suvarna2020>, form: "prose") merupakan salah satu
kontributor awal yang mendemonstrasikan penerapan FL pada credit card fraud
detection. Penelitian tersebut menggunakan model konvensional yang dilatih
secara federated dengan FedAvg dan menunjukkan bahwa pendekatan FL mampu
memberikan performa yang sebanding dengan pendekatan terpusat dengan tetap
menjaga privasi data pelanggan. Namun, penelitian tersebut belum
mempertimbangkan kompleksitas distribusi data Non-IID yang merupakan kondisi
nyata pada kolaborasi antar institusi keuangan.

Penelitian yang lebih lanjut oleh #cite(<venkatakrishna2024>, form: "prose")
memperluas eksplorasi tersebut dengan mengintegrasikan arsitektur deep learning
ke dalam kerangka FL untuk deteksi fraud kartu kredit. Pendekatan ini berhasil
meningkatkan akurasi deteksi melalui pemanfaatan kapasitas representasi deep
neural network namun masih memiliki kelemahan model deep learning dalam hal
interpretabilitas dan tetap mengandalkan agregasi berbasis FedAvg yang sensitif
terhadap heterogenitas data.

Perkembangan paling menjanjikan datang dari #cite(<tang2024>, form: "prose")
yang mengusulkan kerangka federated graph learning untuk deteksi fraud kartu
kredit. Penelitian tersebut memanfaatkan struktur graf untuk memodelkan
hubungan antar entitas transaksi kemudian melatih Graph Neural Network (GNN)
secara federated di atas kerangka tersebut. Hasilnya menunjukkan bahwa
pendekatan berbasis graf mampu menangkap pola fraud yang bersifat relasional
yang sulit dideteksi oleh model konvensional. Walaupun demikian, pendekatan ini
menambahkan kompleksitas komputasi yang signifikan dan belum mengeksplorasi
kemungkinan penggunaan model berbasis tree.

#cite(<aljunaid2025>, form: "prose") memberikan kontribusi penting dengan
mengusulkan kerangka FL berbasis XAI untuk deteksi fraud perbankan. Penelitian
tersebut menggunakan tiga model konvensional, yaitu Logistic Regression (LR),
Support Vector Machine (SVM), dan Gradient Boosting Machine (GBM) dengan skema
agregasi best-model selection, yaitu pemilihan model dengan akurasi terbaik di
antara seluruh client. Hasilnya menunjukkan bahwa model GBM mencapai performa
terbaik dan integrasi SHAP berhasil memberikan transparansi terhadap keputusan
model. Meskipun pendekatan ini telah memperkenalkan dimensi explainability ke
dalam FL, penelitian tersebut belum membandingkan hasilnya dengan model FL
berbasis tree yang lebih modern seperti FedXGBllr dan belum mengkaji secara
spesifik bagaimana paradigma agregasi yang berbeda memengaruhi stabilitas
interpretasi SHAP di bawah kondisi Non-IID.

Ringkasan keempat penelitian tersebut beserta hubungannya dengan penelitian ini disajikan pada @tab-2-fl.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Penelitian], [Penjelasan singkat], [Hubungan dengan penelitian ini]),
    [#cite(<suvarna2020>, form: "prose")],
    [Model konvensional dilatih secara federated dengan FedAvg dan mencapai performa yang sebanding dengan pendekatan terpusat.],
    [Penelitian ini juga membandingkan pelatihan federated dengan pelatihan terpusat dan menggunakan FedAvg untuk LR dan SVM. Perbedaannya, penelitian ini menguji kondisi Non-IID ($alpha$ = 0,5) dan class imbalance ekstrem.],

    [#cite(<venkatakrishna2024>, form: "prose")],
    [Arsitektur deep learning diintegrasikan ke dalam FL dengan agregasi FedAvg sehingga akurasi deteksi meningkat.],
    [Penelitian ini juga melatih model deep learning secara federated, yaitu FFD dan FT-Transformer dengan accuracy-weighted FedAvg. Kedua model tersebut dibandingkan dengan model berbasis tree dan dijelaskan dengan SHAP.],

    [#cite(<tang2024>, form: "prose")],
    [GNN dilatih secara federated di atas graf hubungan antar entitas transaksi sehingga mampu menangkap pola fraud relasional, tetapi dengan kompleksitas komputasi yang tinggi.],
    [Penelitian ini tidak memodelkan graf, tetapi memperlakukan setiap sampel sebagai satu baris data tabular. Model berbasis tree yang belum dieksplorasi pada penelitian tersebut, yaitu GBM dan FedXGBllr, disertakan dalam perbandingan.],

    [#cite(<aljunaid2025>, form: "prose")],
    [LR, SVM, dan GBM dilatih secara federated dengan best-model selection dan dijelaskan dengan SHAP. GBM mencapai performa terbaik.],
    [Penelitian ini menggunakan ketiga model tersebut, dengan best-model selection untuk GBM dan FedAvg untuk LR dan SVM. Selain itu, penelitian ini menambahkan FFD, FT-Transformer, dan FedXGBllr serta kondisi Non-IID.],
  ),
  caption: [Penelitian terdahulu tentang penerapan Federated Learning untuk deteksi fraud],
) <tab-2-fl>

=== Integrasi Model Berbasis Tree ke dalam Kerangka Federated Learning

Eksplorasi model berbasis tree dalam paradigma FL relatif terbatas dibandingkan
model berbasis gradient. Hal ini disebabkan oleh karakteristik struktur pohon
yang dapat berbeda antar client sehingga paradigma agregasi standar seperti FedAvg
tidak dapat diterapkan secara langsung pada struktur
tersebut. #cite(<ma2023fedxgbllr>, form: "prose") mengusulkan FedXGBllr
(Federated XGBoost with Learnable Learning Rates), sebuah kerangka training
XGBoost secara federated dalam horizontal setting yang tidak bergantung pada
pertukaran gradient dan hessian antar client. Setiap client melatih tree
ensemble secara lokal kemudian server mengagregasi seluruh tree ensemble dan
melatih one-layer 1D Convolutional Neural Network (CNN) untuk mempelajari
learning rate setiap pohon secara global. Pendekatan ini terbukti menurunkan
communication overhead hingga 25--700 kali lipat dibandingkan metode sebelumnya
sekaligus menghilangkan risiko kebocoran privasi melalui gradient.

Pada tahap berikutnya, output dari kumpulan pohon tersebut menjadi input bagi
one-layer 1D Convolutional Neural Network (CNN) untuk mempelajari kontribusi
pohon terhadap prediksi akhir. Dengan demikian, komponen CNN pada FedXGBllr
bekerja atas representasi output pohon dan bukan atas urutan transaksi nasabah.
Pendekatan ini memungkinkan penggabungan informasi dari tree ensemble lokal
tanpa merata-ratakan struktur pohon secara langsung @ma2023fedxgbllr.

Walaupun demikian, evaluasi asli FedXGBllr dilakukan pada dataset publik
berskala umum seperti HIGGS, SUSY, dan a9a yang tidak merefleksikan
karakteristik domain finansial. Dataset-dataset tersebut tidak memiliki class
imbalance ekstrem maupun struktur fitur transaksional yang khas pada deteksi
fraud. Selain itu, evaluasi asli menggunakan partisi data yang seimbang dan
tidak menguji performa pada skenario Non-IID. Aspek explainability model juga
belum dieksplorasi dalam penelitian #cite(<ma2023fedxgbllr>, form: "prose")
di mana FedXGBllr memiliki potensi interpretasi melalui struktur pohon yang
transparan dan bobot learning rate yang dapat dipelajari.

=== Explainable AI untuk Deteksi Financial Fraud

Aspek explainability menjadi krusial dalam domain keuangan karena keputusan
model harus dapat dipertanggungjawabkan kepada auditor, regulator, dan nasabah
yang terdampak. #cite(<doshivelez2017>, form: "prose") memberikan fondasi
konseptual mengenai pentingnya interpretable machine learning dengan
mengusulkan kerangka evaluasi yang sistematis untuk mengukur kualitas
interpretasi. Mereka menekankan bahwa interpretabilitas tidak hanya bermanfaat
untuk transparansi, tetapi juga untuk identifikasi bias, validasi pengetahuan domain, serta peningkatan kepercayaan pengguna terhadap sistem berbasis
ML.

#cite(<bussmann2021>, form: "prose") mengaplikasikan kerangka tersebut pada
manajemen risiko kredit dengan memanfaatkan SHAP (SHapley Additive
exPlanations) untuk menjelaskan keputusan model XGBoost. Hasil penelitian
mereka menunjukkan bahwa SHAP mampu memberikan feature importance yang
konsisten dan dapat diaudit sehingga cocok untuk diadopsi pada domain
finansial. Penelitian tersebut menjadi pijakan penting bahwa kombinasi model
berbasis tree dengan SHAP merupakan pasangan yang efektif untuk skenario
keuangan.

#cite(<aljunaid2025>, form: "prose") telah memperkenalkan integrasi XAI ke
dalam kerangka FL untuk deteksi fraud perbankan. Namun, analisis SHAP yang
mereka lakukan belum menganalisis bagaimana variasi distribusi data antar
client memengaruhi konsistensi feature importance. Oleh karena itu, penelitian
ini menganalisis stabilitas interpretasi SHAP pada kondisi IID dan Non-IID
dengan membandingkan model parametrik, model berbasis tree, dan model deep
learning. Perbandingan tersebut mencakup FedAvg untuk LR dan SVM, best-model
selection untuk GBM, accuracy-weighted FedAvg untuk FFD dan FT-Transformer, serta tree
ensemble aggregation dengan learnable learning rates untuk FedXGBllr.

Ringkasan ketiga penelitian tersebut beserta hubungannya dengan penelitian ini disajikan pada @tab-2-xai.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Penelitian], [Penjelasan singkat], [Hubungan dengan penelitian ini]),
    [#cite(<doshivelez2017>, form: "prose")],
    [Kerangka konseptual untuk mengevaluasi interpretabilitas secara sistematis melalui tiga tingkat evaluasi, yaitu application-grounded, human-grounded, dan functionally-grounded.],
    [Menjadi dasar bahwa interpretasi perlu dievaluasi, bukan hanya ditampilkan. Penelitian ini mengevaluasi interpretasi secara kuantitatif melalui konsistensi feature importance antar client tanpa melibatkan pengguna.],

    [#cite(<bussmann2021>, form: "prose")],
    [SHAP digunakan untuk menjelaskan keputusan XGBoost terpusat pada manajemen risiko kredit dan menghasilkan feature importance yang konsisten serta dapat diaudit.],
    [Mendasari penggunaan SHAP pada domain finansial. Penelitian ini menerapkan SHAP pada keenam model dan memeriksa apakah feature importance tetap konsisten antar client pada pelatihan federated.],

    [#cite(<aljunaid2025>, form: "prose")],
    [SHAP diintegrasikan ke dalam FL untuk memberikan transparansi keputusan model, tetapi pengaruh variasi distribusi data antar client terhadap feature importance belum dianalisis.],
    [Penelitian ini mengukur konsistensi feature importance antar client dengan korelasi peringkat berbobot pada kondisi IID dan Non-IID untuk enam model dengan empat skema agregasi.],
  ),
  caption: [Penelitian terdahulu tentang Explainable AI untuk deteksi fraud],
) <tab-2-xai>

=== Rangkuman Penelitian Terdahulu

Berdasarkan kajian di atas, penelitian ini menganalisis penerapan FL untuk
deteksi financial fraud dengan class imbalance ekstrem dan distribusi Non-IID,
integrasi model berbasis tree, khususnya FedXGBllr yang bersifat gradient-less,
dan stabilitas interpretasi SHAP antar paradigma agregasi FL. @tab-2-1
merangkum gap penelitian terdahulu terhadap penelitian ini pada setiap aspek
penelitian.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Aspek], [Penelitian terdahulu], [Gap dengan penelitian ini]),
    [Paradigma pelatihan],
    [Terpusat, seluruh data dikumpulkan pada satu titik komputasi @sharma2022 @baghdadi2024 @bussmann2021],
    [Pelatihan federated pada lima client, dengan pelatihan terpusat sebagai pembanding],

    [Model yang dibandingkan],
    [Satu kelompok model, yaitu model konvensional @suvarna2020 @aljunaid2025, deep learning @venkatakrishna2024, atau GNN @tang2024],
    [Model parametrik, berbasis tree, dan deep learning dibandingkan dalam satu kerangka eksperimen],

    [Skema agregasi],
    [Satu skema per penelitian, yaitu FedAvg @suvarna2020 @venkatakrishna2024, best-model selection @aljunaid2025, atau tree ensemble aggregation @ma2023fedxgbllr],
    [Empat skema dibandingkan, yaitu FedAvg, best-model selection, accuracy-weighted FedAvg, dan tree ensemble aggregation],

    [FedXGBllr],
    [Dievaluasi pada dataset umum HIGGS, SUSY, dan a9a dengan partisi data yang seimbang @ma2023fedxgbllr],
    [Dievaluasi pada tiga dataset fraud, yaitu PaySim, ULB, dan BAF],

    [Distribusi data antar client],
    [Belum mempertimbangkan kondisi Non-IID @suvarna2020 @venkatakrishna2024 @ma2023fedxgbllr],
    [Kondisi IID dan Non-IID ($alpha$ = 0,5)],

    [Class imbalance],
    [Ditangani pada kondisi terpusat @sharma2022 atau belum dipertimbangkan dalam tingkat ekstrem @suvarna2020 @ma2023fedxgbllr],
    [Class imbalance ekstrem, tanpa SMOTE dan dengan SMOTE lokal pada setiap client],

    [Explainability],
    [Tanpa XAI @sharma2022 @baghdadi2024 @venkatakrishna2024 @ma2023fedxgbllr, SHAP pada kondisi terpusat @bussmann2021, atau SHAP pada FL tanpa analisis antar client @aljunaid2025],
    [Konsistensi feature importance antar client diukur pada kondisi IID dan Non-IID untuk keenam model],
  ),
  caption: [Rangkuman gap penelitian terdahulu terhadap penelitian ini],
) <tab-2-1>

== Dasar Teori <sec-dasar-teori>

=== Financial Fraud Detection

Financial fraud didefinisikan sebagai tindakan disengaja yang dilakukan oleh
seseorang atau kelompok untuk memperoleh keuntungan finansial secara tidak sah
melalui penipuan, manipulasi, atau penyalahgunaan kepercayaan dalam sistem
keuangan @hilal2022. Bentuk fraud yang umum meliputi penyalahgunaan kartu
kredit, money laundering, identity theft, dan transaksi yang mencurigakan.
Karakteristik utama yang membedakan deteksi fraud dari permasalahan klasifikasi
lainnya adalah ketidakseimbangan kelas yang ekstrem (extreme class imbalance) di
mana proporsi transaksi fraud terhadap transaksi sah sering kali kurang dari
1%.

Pendekatan deteksi fraud secara umum dapat dikelompokkan menjadi tiga kategori.
Pendekatan rule-based menggunakan aturan yang ditetapkan oleh ahli domain namun
kurang adaptif terhadap pola fraud baru. Pendekatan machine learning
memanfaatkan algoritma pembelajaran untuk mengidentifikasi pola dari data
historis transaksi. Adapun pendekatan deep learning menggunakan arsitektur
jaringan saraf dalam untuk menangkap pola non-linear yang kompleks. Penelitian
ini membandingkan model parametrik, model berbasis tree, dan model deep learning
untuk mengamati perbedaan kemampuan deteksi serta karakteristik interpretasinya
pada data tabular finansial.

=== Federated Learning

Federated Learning (FL) adalah paradigma pembelajaran mesin terdistribusi yang
memungkinkan beberapa pihak (client) melatih model bersama tanpa memindahkan
data mentah dari masing-masing pemiliknya @mcmahan2023fedavg. Training
dilakukan secara lokal di setiap client, dan hanya parameter atau pembaruan
model yang dikomunikasikan ke server pusat untuk diagregasi menjadi model
global. Mekanisme tersebut membatasi perpindahan data mentah selama training,
meskipun pertukaran parameter atau model tidak dengan sendirinya memberikan
jaminan privasi terhadap seluruh bentuk serangan.

#figure(
  image("resources/fig-2-1-fl-architecture.png"),
  caption: [Arsitektur umum Federated Learning. Sumber: #cite(<sabuhi2024microfl>, form: "prose").],
) <fig-2-1>

Berdasarkan distribusi data, FL diklasifikasikan menjadi tiga jenis utama, yaitu
Horizontal Federated Learning (HFL) ketika client memiliki ruang fitur yang sama
tetapi sampel yang berbeda, Vertical Federated Learning (VFL) ketika client
memiliki ruang sampel yang sama tetapi fitur yang berbeda, dan Federated
Transfer Learning (FTL) ketika ruang fitur dan ruang sampel berbeda. Penelitian
ini menggunakan paradigma HFL karena setiap institusi keuangan diasumsikan
memiliki struktur fitur transaksi yang sama tetapi sampel nasabah yang berbeda.

Berdasarkan skala dan jumlah client, FL juga dibedakan menjadi cross-device FL
(jutaan perangkat seperti telepon genggam) dan cross-silo FL (puluhan organisasi
seperti bank atau rumah sakit). Penelitian ini berada pada konteks cross-silo FL
dengan asumsi honest-but-curious clients, yaitu client mengikuti protokol
training dengan jujur namun mungkin mencoba menyimpulkan informasi dari pesan
yang diterima. Proses training FL secara umum mengikuti empat tahapan iteratif
@kairouz2021:

+ Inisialisasi: Server menginisialisasi model global $w_0$ dan
  mendistribusikannya kepada seluruh client.
+ Pelatihan Lokal: Setiap client $k$ melatih model menggunakan data lokalnya
  $D_k$ untuk menghasilkan model lokal $w_t^k$.
+ Agregasi: Client mengirimkan parameter atau pembaruan model ke server, yang
  kemudian mengagregasi seluruh kontribusi menjadi model global $w_(t+1)$.
+ Iterasi: Model global terbaru dikirim kembali ke client untuk putaran
  berikutnya hingga convergence tercapai atau jumlah putaran maksimum terpenuhi.

Adapun Federated Averaging (FedAvg) yang diperkenalkan oleh
#cite(<mcmahan2023fedavg>, form: "prose") merupakan algoritma agregasi paling
fundamental dalam FL. FedAvg melakukan rata-rata berbobot terhadap parameter
model dari seluruh client berdasarkan ukuran data lokal masing-masing,
sebagaimana dirumuskan pada @eq-fedavg:

$ w_(t+1) = sum_(k=1)^K n_k / n w_t^k $ <eq-fedavg>

dengan $w_(t+1)$ sebagai parameter global pada putaran ke-$(t + 1)$, $K$ sebagai
jumlah client, $n_k$ sebagai jumlah sampel pada client ke-$k$, $n = sum n_k$
sebagai total sampel, dan $w_t^k$ sebagai parameter lokal client ke-$k$ pada
putaran ke-$t$. FedAvg cocok untuk model parametrik yang dilatih dengan optimasi
berbasis gradient seperti Logistic Regression dan Support Vector Machine namun tidak dapat
diterapkan secara natural untuk model berbasis tree karena struktur pohon tidak
dapat dirata-ratakan secara element-wise.

Untuk model yang tidak kompatibel dengan agregasi berbobot seperti FedAvg,
#cite(<aljunaid2025>, form: "prose") memperkenalkan skema best-model selection
yang merumuskan agregasi sebagai pemilihan model dengan performa terbaik di
antara seluruh client, sebagaimana dirumuskan pada @eq-bestmodel:

$ W^* = op("arg max", limits: #true)_(W_i) A(W_i, V_i) $ <eq-bestmodel>

dengan $W^*$ sebagai bobot model global terpilih, $W_i$ sebagai bobot model dari
client ke-$i$, $A(dot)$ sebagai fungsi evaluasi performa (misalnya akurasi atau
AUPRC), dan $V_i$ sebagai validation set. Skema ini cocok untuk model Gradient
Boosting Machine (GBM) yang strukturnya tidak dapat dirata-ratakan dengan
trade-off berupa penyederhanaan agregasi dan potensi kehilangan informasi dari
client yang tidak terpilih.

Selain ukuran data lokal, kontribusi client dalam agregasi dapat juga
mempertimbangkan performa model lokal. Pada varian accuracy-weighted FedAvg yang
digunakan dalam penelitian ini, AUPRC lokal digunakan sebagai komponen
pembobotan bersama ukuran data client. Dengan demikian, istilah accuracy-weighted
pada nama skema tidak merujuk pada penggunaan metrik accuracy sebagai bobot.
Penyesuaian ini relevan pada data dengan class imbalance karena accuracy yang
tinggi masih dapat diperoleh oleh model yang gagal mendeteksi kelas fraud.

Perbandingan antar paradigma agregasi juga perlu mempertimbangkan model yang
digunakan. FedAvg, best-model selection, dan tree ensemble aggregation diterapkan
pada struktur model yang berbeda. Maka dari itu, perbedaan performa antar
kelompok dalam penelitian ini menggambarkan konfigurasi model dan agregasinya
secara bersamaan sehingga tidak seluruhnya dapat diatribusikan pada paradigma
agregasi saja.

=== Model Parametrik (Gradient-Based)

Logistic Regression adalah model klasifikasi linear yang memodelkan probabilitas
output biner menggunakan fungsi sigmoid. Model ini bekerja dengan mempelajari
sebuah vektor bobot $w$ yang merepresentasikan pengaruh setiap fitur terhadap
kemungkinan kelas tertentu. Hasil kombinasi linear antara fitur input dan
bobot kemudian ditransformasikan oleh fungsi sigmoid agar menghasilkan
probabilitas pada rentang 0 hingga 1.

Training LR dilakukan dengan meminimalkan binary cross-entropy loss dan
parameternya berupa vektor koefisien serta bias sehingga kompatibel dengan
agregasi FedAvg. Implementasi penelitian ini menggunakan solver lbfgs yang
merupakan metode quasi-Newton bermemori terbatas dan bukan gradient descent.
Output training-nya tetap berupa koefisien linear yang dapat dirata-ratakan
antar client. Keunggulan utama LR adalah interpretabilitas koefisien yang
langsung menunjukkan arah dan besarnya pengaruh setiap fitur. Namun, LR memiliki
keterbatasan dalam menangkap interaksi non-linear antar fitur sehingga kurang
optimal untuk pola fraud yang kompleks.

Adapun Support Vector Machine (SVM) merupakan algoritma klasifikasi yang mencari
hyperplane pemisah optimal dengan margin maksimum antara dua kelas
@cortes1995svm. Secara intuitif, SVM berusaha menggambar garis pemisah yang
sejauh mungkin dari titik-titik data terdekat di kedua kelas, sehingga model
lebih robust terhadap data baru.

Pada training SVM, terdapat parameter regularisasi yang mengontrol trade-off
antara lebar margin dan toleransi terhadap kesalahan klasifikasi. Untuk data
yang tidak dapat dipisahkan secara linear, SVM dapat diperluas dengan kernel
trick yang memetakan data ke ruang berdimensi lebih tinggi. Pada konteks
penelitian ini, SVM linear digunakan agar parameternya dapat diagregasi
menggunakan FedAvg.

Parameter SVM linear dapat dipelajari menggunakan stochastic gradient descent (SGD) dengan hinge loss, yaitu fungsi loss yang memberi penalti pada sampel yang salah diklasifikasikan atau terlalu dekat dengan hyperplane. SGD memperbarui bobot model secara bertahap, dan setiap langkah pembaruan hanya menggunakan satu sampel training. Besar setiap langkah ditentukan oleh learning rate. Pada FL, langkah-langkah tersebut dijalankan secara lokal oleh setiap client sebelum parameternya dirata-ratakan menggunakan FedAvg. #cite(<li2020fedavgconv>, form: "prose") menunjukkan bahwa FedAvg dengan beberapa langkah lokal memerlukan learning rate yang menurun antar putaran agar model global mencapai convergence pada data Non-IID. Dengan learning rate yang tetap, model global hanya mendekati titik optimum hingga jarak yang sebanding dengan besar learning rate tersebut.

Selain itu, bobot hasil SGD dapat distabilkan melalui averaged SGD @polyak1992averaging. Pada averaged SGD, bobot akhir adalah rata-rata bobot dari seluruh langkah pembaruan, bukan bobot pada langkah terakhir. Secara intuitif, rata-rata tersebut meredam lompatan bobot yang timbul karena setiap langkah hanya melihat satu sampel. Pada penelitian ini, learning rate yang menurun antar putaran dan averaged SGD digunakan pada training lokal SVM sebagaimana dirancang pada Subbab 3.3.4.

=== Model Berbasis Tree

Gradient Boosting Machine (GBM) adalah model ensemble yang membangun pohon
keputusan secara aditif dan berurutan dengan setiap pohon dilatih untuk
memperbaiki kesalahan pohon sebelumnya. Prediksi akhir model adalah jumlah
berbobot dari prediksi seluruh pohon dalam ensemble dengan kontribusi setiap
pohon dikontrol oleh learning rate. Mekanisme ini memungkinkan GBM membangun
model yang kuat dari banyak weak learner berupa pohon-pohon dangkal.

GBM unggul dalam menangani fitur heterogen, interaksi non-linear, dan missing
value sehingga sangat cocok untuk data tabular transaksional. Namun, struktur
pohonnya yang berupa urutan kondisi percabangan tidak dapat dirata-ratakan
secara langsung sehingga GBM memerlukan paradigma agregasi alternatif seperti
best-model selection dalam konteks FL.

Extreme Gradient Boosting (XGBoost) merupakan implementasi GBM yang dioptimalkan
oleh #cite(<chen2016xgboost>, form: "prose") dengan penambahan regularisasi
eksplisit, dukungan komputasi paralel, dan penanganan missing value yang
efisien. XGBoost menambahkan komponen regularisasi pada fungsi loss-nya untuk
mengontrol kompleksitas pohon sehingga model lebih tahan terhadap overfitting
dibandingkan GBM klasik.

Untuk membangun setiap pohon, XGBoost menggunakan informasi turunan pertama dan
turunan kedua dari fungsi loss untuk mengevaluasi kualitas setiap kandidat split
di tiap node. Pendekatan berbasis turunan inilah yang membuat XGBoost sangat
efisien namun sekaligus menjadi tantangan utama saat hendak diintegrasikan ke
dalam FL karena dalam skema federated tradisional, client harus saling bertukar
informasi turunan tersebut, yang berimplikasi pada frekuensi komunikasi yang
sangat tinggi dan potensi kebocoran privasi karena informasi turunan dapat
dieksploitasi untuk merekonstruksi data training @zhu2019deepleakage.

FedXGBllr yang diusulkan oleh #cite(<ma2023fedxgbllr>, form: "prose") merupakan
kerangka horizontal federated XGBoost yang dirancang untuk mengatasi
keterbatasan XGBoost konvensional dalam FL. Inovasi utamanya terletak pada sifat
gradient-less di mana client tidak perlu bertukar informasi turunan apa pun
melainkan hanya mengirimkan tree ensemble yang sudah jadi.

#figure(
  image("resources/fig-2-2-fedxgbllr-architecture.jpg"),
  caption: [Arsitektur FedXGBllr. Sumber: #cite(<ma2023fedxgbllr>, form: "prose"). (a) tahap tree ensemble aggregation dari seluruh client dan (b) struktur one-layer 1D CNN untuk mempelajari learning rate setiap pohon.],
) <fig-2-2>

Mekanismenya terdiri atas dua tahap utama. Tahap pertama, setiap client melatih
XGBoost tree ensemble lokal menggunakan datanya sendiri kemudian mengirimkan
seluruh tree ensemble tersebut ke server. Server lalu menggabungkan seluruh tree
ensemble dari semua client menjadi satu kumpulan pohon agregat yang besar.

Tahap kedua, server tidak hanya menggabungkan prediksi pohon-pohon tersebut
secara naif melainkan mempelajari bobot kontribusi (learning rate) untuk setiap
pohon melalui sebuah one-layer 1D Convolutional Neural Network (CNN) yang
dilatih secara federated dengan FedAvg. Dengan kata lain, FedXGBllr membiarkan
setiap client berkontribusi melalui struktur pohonnya namun seberapa besar
pengaruh setiap pohon terhadap prediksi akhir ditentukan secara adaptif oleh CNN
tersebut.

Karakteristik gradient-less pada FedXGBllr menghilangkan kebutuhan pertukaran
informasi turunan dalam pembentukan ensemble tetapi tidak dapat diartikan
sebagai jaminan bahwa model yang dipertukarkan bebas dari seluruh risiko
kebocoran informasi. Selain itu, jumlah putaran komunikasi tidak bergantung pada
kedalaman atau jumlah pohon sehingga communication overhead berkurang secara
signifikan hingga 25--700 kali lebih efisien dibandingkan metode FL berbasis
tree sebelumnya.

=== Model Deep Learning

Model deep learning mempelajari representasi fitur melalui beberapa lapisan
transformasi non-linear. Pada data tabular, struktur input tersebut berbeda
dari citra maupun teks karena setiap kolom dapat memiliki arti dan skala yang
berbeda. Oleh karena itu, arsitektur model perlu disesuaikan dengan bentuk fitur
yang digunakan dalam penelitian.

Model FFD pada penelitian ini menggunakan 1D Convolutional Neural Network.
Operasi konvolusi diterapkan pada representasi fitur transaksi untuk membentuk
pola yang kemudian digunakan dalam klasifikasi fraud. Penggunaan konvolusi satu
dimensi tersebut tidak menunjukkan bahwa penelitian memodelkan urutan waktu
transaksi. Prediksi tetap diberikan pada setiap baris data tabular yang menjadi
input model.

Model FT-Transformer pada penelitian ini merupakan tabular Transformer yang
mengembangkan representasi token dari fitur tabular dan menggunakan
self-attention untuk mempelajari hubungan antar fitur
@gorishniy2021fttransformer.

=== Distribusi Data Non-IID dan Partisi Dirichlet

Pada lingkungan FL, data antar client umumnya bersifat non-independent and
identically distributed (Non-IID) yang berarti setiap client memiliki distribusi
data yang berbeda. Kondisi ini mencerminkan situasi nyata pada institusi
keuangan di mana setiap bank memiliki segmentasi nasabah, profil risiko, dan pola
transaksi yang khas. Heterogenitas data antar client terbukti menurunkan
performa dan convergence model FL terutama pada algoritma agregasi seperti FedAvg
yang mengasumsikan distribusi data relatif seragam @li2021noniid.

Untuk mensimulasikan kondisi Non-IID secara terkontrol dan dapat direplikasi,
partisi berbasis distribusi Dirichlet umum digunakan dalam literatur FL
@hsu2019. Secara intuitif, distribusi Dirichlet dengan parameter konsentrasi
$alpha$ mengontrol seberapa heterogen distribusi label antar client. Nilai
$alpha$ kecil menghasilkan distribusi yang sangat heterogen di mana setiap
client cenderung hanya memiliki sampel dari beberapa kelas saja sehingga
merepresentasikan kondisi Non-IID yang ekstrem. Sebaliknya, nilai $alpha$ besar
menghasilkan distribusi yang mendekati IID di mana proporsi setiap kelas relatif
serupa antar client.

#figure(
  image("resources/fig-2-3-dirichlet-alpha.jpg"),
  caption: [Visualisasi pengaruh parameter $alpha$ pada distribusi label antar client. Sumber: #cite(<hsu2019>, form: "prose").],
) <fig-2-3>

=== Synthetic Minority Oversampling Technique (SMOTE)

SMOTE merupakan teknik penanganan class imbalance yang menghasilkan sampel
sintetis dari kelas minoritas untuk menyeimbangkan distribusi kelas
@chawla2002smote. Berbeda dengan teknik oversampling sederhana yang hanya
menduplikasi sampel minoritas, SMOTE membuat sampel baru dengan cara melakukan
interpolasi antara satu sampel minoritas dan tetangga terdekatnya di ruang
fitur. Hasilnya adalah sampel sintetis yang berada di antara dua sampel asli,
sehingga lebih variatif dibandingkan sekadar duplikasi.

Pada penelitian ini, SMOTE diterapkan secara lokal pada setiap client sebelum
proses pelatihan federated dimulai, agar prinsip privasi FL tetap terjaga.
Penerapan SMOTE secara global akan mengharuskan agregasi data mentah ke satu
titik komputasi, yang melanggar paradigma FL.

#figure(
  image("resources/fig-2-4-smote-illustration.jpg"),
  caption: [Ilustrasi mekanisme SMOTE. Sumber: #cite(<chawla2002smote>, form: "prose").],
) <fig-2-4>

Efektivitas SMOTE bergantung pada sebaran sampel kelas minoritas di ruang fitur.
Pembentukan sampel melalui interpolasi didasarkan pada anggapan bahwa area di
antara sampel minoritas yang berdekatan dapat merepresentasikan kelas yang sama.
Namun, SMOTE tidak secara khusus membedakan sampel yang mewakili pola umum kelas
minoritas dari outlier. Apabila interpolasi melibatkan outlier atau melewati
wilayah kelas mayoritas, sampel sintetis yang dihasilkan berpotensi memperbesar
tumpang tindih antar kelas dan menyulitkan pembentukan batas keputusan. Oleh
karena itu, penambahan sampel minoritas melalui SMOTE tidak selalu menghasilkan
peningkatan performa klasifikasi karena manfaatnya turut ditentukan oleh
struktur kelas pada data.

Proporsi kelas minoritas sendiri belum sepenuhnya menggambarkan kesulitan
klasifikasi, karena dua dataset dengan rasio fraud yang serupa dapat memiliki
tingkat tumpang tindih kelas yang berbeda sehingga separabilitas kelasnya juga
berbeda.
#cite(<napierala2016types>, form: "prose") membedakan sampel minoritas menjadi
safe, borderline, rare, dan outlier berdasarkan lingkungan lokalnya. Tipologi
ini digunakan untuk memeriksa struktur kesulitan data yang tidak terlihat dari rasio kelas saja: kelas minoritas yang didominasi kategori rare dan outlier
memiliki dukungan lokal yang terbatas sehingga tidak membentuk pola yang
bermakna meskipun jumlah sampelnya besar. Interpretasi tipologi tersebut
bergantung pada representasi fitur dan ukuran jarak yang digunakan sehingga
proporsi kategori diperlakukan sebagai diagnosis terhadap ruang fitur
penelitian, bukan sebagai ukuran kesulitan intrinsik yang terlepas dari
preprocessing.

Selain sebaran kelas, ketersediaan sampel minoritas asli juga perlu
diperhatikan. #cite(<weiss2004rarity>, form: "prose") membedakan kelangkaan
relatif (relative rarity), yaitu rendahnya proporsi suatu kelas dibandingkan
kelas lainnya, dan kelangkaan absolut (absolute rarity), yaitu terbatasnya
jumlah sampel yang tersedia untuk mempelajari karakteristik kelas tersebut.
Dalam konteks SMOTE, perbedaan ini menunjukkan bahwa penambahan jumlah sampel
sintetis tidak dapat disamakan dengan penambahan pengamatan nyata yang
independen. Karena sampel sintetis dibentuk berdasarkan sampel yang telah
tersedia, keragaman pola yang dapat direpresentasikan tetap bergantung pada
cakupan sampel minoritas asli. Dengan demikian, distribusi kelas yang lebih
seimbang setelah oversampling belum menjamin bahwa karakteristik kelas minoritas
telah terwakili secara memadai.

=== Metrik Evaluasi untuk Imbalanced Classification

Pada konteks imbalanced classification, metrik accuracy tidak dapat diandalkan
karena bias terhadap kelas mayoritas. Penelitian ini menggunakan AUPRC sebagai
metrik utama, disertai Recall\@5%FPR untuk mengukur kemampuan deteksi pada batas
false positive rate tertentu.

Confusion Matrix. Matriks ini menyajikan empat komponen dasar evaluasi: True
Positive (TP), True Negative (TN), False Positive (FP), dan False Negative (FN),
di mana kelas positif merepresentasikan transaksi fraud.

Precision mengukur proporsi prediksi positif yang benar (@eq-precision):

$ "Precision" = "TP" / ("TP" + "FP") $ <eq-precision>

Recall mengukur proporsi sampel positif yang berhasil dideteksi (@eq-recall):

$ "Recall" = "TP" / ("TP" + "FN") $ <eq-recall>

F1-score merupakan rata-rata harmonik dari Precision dan Recall (@eq-f1):

$ F_1 = 2 dot ("Precision" dot "Recall") / ("Precision" + "Recall") $ <eq-f1>

AUPRC (Area Under the Precision-Recall Curve) merangkum kemampuan model dalam
mendeteksi kelas positif pada berbagai ambang klasifikasi. Perubahan ambang
menghasilkan pasangan nilai Precision dan Recall yang berbeda yang kemudian
membentuk kurva Precision-Recall. Kurva ini menggambarkan hubungan antara
banyaknya kasus positif yang berhasil ditemukan dan ketepatan prediksi positif
model. Dalam penelitian ini, AUPRC dihitung menggunakan average precision, yaitu
penjumlahan nilai Precision yang masing-masing dibobot berdasarkan besarnya
peningkatan Recall. Dengan demikian, model memperoleh nilai yang tinggi apabila
mampu menemukan lebih banyak kasus positif sambil mempertahankan Precision yang
tinggi. Perhitungan ini berbeda dari metode trapezoidal yang menghitung luas
dengan menghubungkan titik-titik kurva menggunakan garis lurus.
#cite(<saito2015>, form: "prose") menunjukkan bahwa AUPRC lebih informatif
dibandingkan AUC-ROC pada data dengan class imbalance ekstrem, karena AUC-ROC
cenderung optimistis ketika kelas negatif jauh lebih banyak dari kelas positif.
Oleh karena itu, AUPRC dipilih sebagai metrik utama dalam penelitian ini.

Recall\@5%FPR mengukur proporsi kasus fraud yang berhasil dideteksi ketika false
positive rate (FPR) berada pada tingkat 5%. FPR merupakan proporsi transaksi sah
yang keliru diklasifikasikan sebagai fraud, sebagaimana ditunjukkan pada
@eq-fpr. Sebagai contoh, nilai Recall\@5%FPR sebesar 0,80 berarti model mampu
mendeteksi 80% kasus fraud dengan tingkat kesalahan penandaan sebesar 5% dari
seluruh transaksi sah.

$ "FPR" = "FP" / ("FP" + "TN") $ <eq-fpr>

Jika AUPRC merangkum performa model pada berbagai ambang klasifikasi,
Recall\@5%FPR menunjukkan kemampuan deteksi pada tingkat kesalahan yang sama.
Metrik ini membantu menilai seberapa banyak fraud yang dapat ditemukan ketika
kesalahan deteksi terhadap transaksi sah dibatasi. Oleh karena itu,
Recall\@5%FPR digunakan sebagai metrik pelengkap untuk membandingkan kemampuan
deteksi model pada kondisi operasional yang lebih spesifik.

Ambang klasifikasi merupakan batas skor yang digunakan untuk menentukan apakah
suatu transaksi dikategorikan sebagai fraud. Perubahan ambang dapat mengubah
Precision, Recall, dan F1-score meskipun skor prediksi model tetap sama.
Penurunan ambang memungkinkan lebih banyak fraud terdeteksi, tetapi juga dapat
meningkatkan jumlah transaksi sah yang keliru ditandai. Sebaliknya, AUPRC
merangkum kurva Precision-Recall pada berbagai ambang sehingga tidak bergantung
pada pemilihan satu ambang tertentu. Oleh karena itu, evaluasi perlu membedakan
kemampuan model dalam mengurutkan transaksi berdasarkan risiko dan hasil
klasifikasi pada ambang yang dipilih.

=== Explainable Artificial Intelligence (XAI) dan SHAP

Explainable Artificial Intelligence (XAI) merujuk pada serangkaian metode dan
teknik yang bertujuan membuat keputusan model machine learning dapat dipahami
oleh manusia @doshivelez2017. Pada domain keuangan, explainability tidak hanya
berfungsi sebagai sarana validasi teknis tetapi juga sebagai prasyarat regulasi
dan transparansi terhadap auditor, regulator, dan nasabah.
#cite(<doshivelez2017>, form: "prose") mengusulkan tiga taksonomi evaluasi
explainability, yaitu application-grounded yang melibatkan evaluasi pada
aplikasi nyata oleh praktisi domain, human-grounded yang menggunakan tugas
eksperimental dengan partisipan manusia, dan functionally-grounded yang
menggunakan proksi formal tanpa keterlibatan manusia.

SHAP @lundberg2017shap adalah kerangka untuk interpretasi prediksi model yang
berlandaskan teori permainan kooperatif. Bagi setiap fitur $j$ pada sampel $x$,
Shapley value $phi_j$ mengukur kontribusi rata-rata fitur tersebut terhadap
prediksi model dibandingkan dengan rata-rata prediksi baseline. Nilai Shapley
dirumuskan pada @eq-shapley:

$ phi_j = sum_(S subset.eq F without {j}) (|S|! (|F| - |S| - 1)!) / (|F|!) [f_x (S union {j}) - f_x (S)] $ <eq-shapley>

dengan $F$ sebagai himpunan seluruh fitur, $S$ sebagai subset fitur tanpa fitur
$j$, dan $f_x (S)$ sebagai nilai prediksi ketika fitur dalam $S$ dipertahankan
serta fitur lainnya diperlakukan menurut distribusi referensi. Distribusi
referensi tersebut disebut background data. Pemilihannya memengaruhi
nilai dasar dan kontribusi fitur sehingga penjelasan SHAP selalu perlu dibaca
dalam hubungannya dengan referensi yang digunakan.

Komputasi SHAP memerlukan dua himpunan data yang berbeda peran. Yang pertama
adalah background data, yaitu sampel referensi yang digunakan untuk
mengaproksimasi nilai model $E[f(z)]$ ketika subset fitur tertentu diasumsikan
tidak teramati. Background data secara konseptual merepresentasikan
distribusi data "normal" yang menjadi acuan baseline interpretasi. Yang kedua
adalah explanation data, yaitu himpunan sampel yang akan dijelaskan kontribusi
fiturnya melalui Shapley values $phi_j$. Pemilihan kedua himpunan ini
memengaruhi validitas interpretasi di mana background yang tidak representatif
menghasilkan baseline yang bias sedangkan explanation data yang berbeda antar
konteks evaluasi membuat hasil interpretasi sulit dibandingkan secara langsung.

Properti local accuracy pada SHAP menyatakan bahwa jumlah kontribusi fitur dan
nilai dasar menghasilkan kembali output model yang dijelaskan. Namun,
pemenuhan hubungan penjumlahan tersebut saja belum membuktikan bahwa seluruh
kontribusi fitur telah dihitung secara eksak. Dua himpunan nilai SHAP yang berbeda
masih dapat menghasilkan jumlah yang sama. Oleh karena itu, pemeriksaan penjelasan perlu mempertimbangkan jenis explainer dan variasi estimasinya. Contoh penyajian
nilai SHAP dalam bentuk summary plot ditunjukkan pada @fig-2-5.

#figure(
  image("resources/fig-2-5-shap-summary-plot.jpg"),
  caption: [Contoh visualisasi SHAP dalam bentuk summary plot. Sumber: #cite(<lundberg2017shap>, form: "prose").],
) <fig-2-5>

LinearSHAP digunakan untuk model linear sedangkan TreeSHAP memanfaatkan struktur
model berbasis tree. Algoritma TreeSHAP diperkenalkan oleh
#cite(<lundberg2019treeshap>, form: "prose") dan menghitung Shapley value pada
model pohon dalam waktu polinomial. Keduanya memberikan pengukuran deterministik
untuk model, input, dan referensi yang tetap. Adapun KernelSHAP digunakan
karena penjelasan diberikan terhadap keseluruhan fungsi prediksi model.
KernelSHAP menggunakan regresi berbobot atas koalisi fitur dan dapat melibatkan
pengambilan sampel koalisi ketika seluruh kombinasi tidak dienumerasi.

Pada penjelasan linear interventional, kontribusi fitur mengikuti hubungan
$phi_j (x) = w_j (x_j - mu_j)$ dengan $w_j$ sebagai koefisien model dan $mu_j$
sebagai rata-rata fitur pada background. Dengan demikian, perubahan rata-rata
background dapat mengubah nilai SHAP meskipun koefisien model tetap. Adapun pada
model non-linear, perubahan bentuk distribusi background juga dapat memengaruhi
penjelasan. Perbedaan tersebut perlu dipertimbangkan ketika membandingkan
stabilitas antar keluarga model.

Untuk merangkum penjelasan sejumlah sampel, feature importance dihitung melalui
rata-rata nilai absolut SHAP. Bagi client $c$ dan fitur $j$, nilai tersebut
dinyatakan pada @eq-gcj:

$ g_(c,j) = 1 / N_c sum_(i=1)^(N_c) |phi_(c,j) (x_i)| $ <eq-gcj>

dengan $N_c$ sebagai jumlah sampel yang dijelaskan pada client $c$. Penggunaan
nilai absolut menunjukkan besar kontribusi fitur tanpa membedakan arah
pengaruhnya. Dengan demikian, dua client dapat memiliki feature importance yang
serupa meskipun kontribusi positif dan negatif pada masing-masing sampel tidak
identik.

Pada konteks evaluasi stabilitas interpretasi antar client, perbandingan nilai
SHAP secara langsung kurang tepat karena setiap client memiliki distribusi fitur
lokal yang berbeda di bawah kondisi Non-IID sehingga rentang nilai $|phi_j|$
tidak setara antar client. Sebagai ilustrasi, suatu client yang memiliki
proporsi transaksi fraud lebih tinggi dapat menghasilkan nilai SHAP yang lebih
besar pada fitur tertentu dibandingkan client lain padahal urutan kepentingan
fitur antar keduanya bisa jadi serupa. Untuk menetralkan perbedaan skala semacam
ini, penelitian ini menggunakan metrik berbasis peringkat (rank-based metrics)
yang bekerja pada urutan kepentingan fitur dan bukan pada nilai absolutnya.

Konsistensi peringkat fitur diukur menggunakan korelasi Spearman, yaitu korelasi
antara peringkat dua vektor importance. Setiap client mengurutkan fitur
berdasarkan $g_(c,j)$ dari fitur paling berpengaruh hingga paling tidak
berpengaruh, sehingga setiap fitur memperoleh nilai peringkat. Korelasi Spearman
antara dua vektor peringkat tersebut dirumuskan pada @eq-spearman:

$ rho_s = 1 - (6 sum_(j=1)^d d_j^2) / (d (d^2 - 1)) $ <eq-spearman>

dengan $d_j$ sebagai selisih peringkat fitur ke-$j$ antara dua client yang
dibandingkan, dan $d$ sebagai jumlah fitur. Nilai positif yang mendekati satu
menunjukkan urutan fitur yang semakin serupa, sedangkan nilai negatif
menunjukkan kecenderungan urutan yang berlawanan. Nilai nol menunjukkan tidak
adanya hubungan monoton yang terukur dan bukan bahwa seluruh fitur berbeda.
Fitur dengan nilai yang sama memperoleh peringkat rata-rata. Pada vektor
konstan, korelasi peringkat tidak terdefinisi dan tidak boleh dilaporkan sebagai
kesepakatan sempurna.

Korelasi Spearman dipilih sebagai metrik stabilitas karena tiga alasan. Pertama,
metrik ini menggunakan informasi peringkat penuh (full ranking information) dari
seluruh fitur sehingga memberikan gambaran menyeluruh mengenai kesesuaian
interpretasi pada semua tingkat kepentingan. Kedua, metrik ini scale-invariant
sehingga tetap valid meskipun nilai SHAP berbeda antar client akibat
heterogenitas data. Ketiga, korelasi peringkat memiliki interpretasi statistik dan dapat diuji signifikansinya sehingga klaim stabilitas dapat dipertanggungjawabkan
secara statistik.

Selain korelasi tanpa bobot, penelitian ini menggunakan korelasi peringkat berbobot agar perbedaan pada fitur dengan kontribusi lebih besar mendapat
perhatian lebih tinggi. Ukuran ini dihitung sebagai korelasi Pearson berbobot
atas kedua vektor peringkat. Bobotnya adalah satu vektor tunggal per sel
pengukuran, yaitu rata-rata $|phi|$ setiap fitur atas seluruh vektor importance
client dan seed pada sel tersebut yang dinormalisasi agar berjumlah satu dan
dipakai identik untuk setiap pasangan di dalam sel. Pembobotan ini melengkapi
Spearman tanpa bobot yang memperlakukan seluruh posisi peringkat secara setara.
Kedua ukuran tetap menilai kesamaan peringkat, bukan kesamaan angka SHAP secara
langsung.

Kesamaan himpunan fitur terpenting dapat diukur melalui Jaccard similarity,
yaitu ukuran irisan kedua himpunan dibagi ukuran gabungannya. Jaccard similarity
pada top-$K$ fitur dirumuskan pada @eq-jaccard:

$ J_K = (|T_a (K) inter T_b (K)|) / (|T_a (K) union T_b (K)|) $ <eq-jaccard>

dengan $T_a (K)$ dan $T_b (K)$ masing-masing sebagai himpunan $K$ fitur teratas
pada client $a$ dan client $b$. Berbeda dari korelasi Spearman yang menilai
keseluruhan urutan, Jaccard similarity hanya menilai kesepakatan mengenai
identitas himpunan fitur teratas tanpa memperhatikan urutan internal di antara
fitur-fitur tersebut. Dua client yang sepakat bahwa lima fitur tertentu adalah
yang paling penting akan memperoleh $J_5 = 1$ meskipun urutan internal kelima
fitur tersebut berbeda.

Kedua metrik dilaporkan bersama karena kombinasinya memungkinkan deteksi kondisi
yang tidak dapat ditangkap oleh metrik tunggal. Dua client dapat memiliki
korelasi Spearman yang tinggi namun Jaccard similarity yang rendah apabila
sebagian besar fitur memiliki peringkat yang konsisten tetapi fitur-fitur
teratasnya berbeda. Sebaliknya, dua client dapat memiliki Jaccard similarity
yang tinggi namun korelasi Spearman yang rendah apabila himpunan fitur
teratasnya identik tetapi urutan keseluruhan fiturnya berbeda. Namun,
perbandingan antar dataset juga perlu memperhitungkan peluang kesamaan yang
dipengaruhi jumlah fitur. Untuk itu, digunakan indeks Kuncheva
@kuncheva2007stability. Apabila dua client memilih $k$ fitur dari $M$ fitur dan
memiliki $r$ fitur yang sama, indeks tersebut dinyatakan pada @eq-kuncheva:

$ I_K = (r - k^2 / M) / (k - k^2 / M), quad 0 < k < M $ <eq-kuncheva>

Indeks ini memperhitungkan irisan yang dapat terjadi secara kebetulan. Nilai
satu menunjukkan himpunan fitur yang identik, nilai nol menunjukkan kesamaan
pada tingkat acuan kebetulan, dan nilai negatif menunjukkan irisan yang lebih
rendah daripada acuan tersebut. Nilai satu tidak menyatakan bahwa urutan atau
besarnya kontribusi fitur di dalam himpunan juga identik. Penelitian ini
menggunakan lima fitur terpenting sebagai ringkasan.

Pada KernelSHAP tersampel, perbedaan vektor importance dapat muncul walaupun
model, background, dan sampel yang dijelaskan tidak berubah. Oleh karena itu,
kesepakatan antar client dibandingkan dengan kesepakatan dari pengulangan
estimator di dalam client yang sama. Pengukuran dalam client menggambarkan
variasi estimator pada konfigurasi yang sedang diperiksa. Perbedaan antar client
yang belum dapat dibedakan dari variasi tersebut tidak langsung menunjukkan
bahwa interpretasinya stabil.

Pengujian stabilitas perlu membedakan perbedaan antar client dari variasi
estimator. Uji exchangeability membentuk distribusi pembanding melalui
pertukaran pemasangan vektor importance di bawah hipotesis nol bahwa pemasangan
tersebut dapat dipertukarkan. Seluruh pemasangan dapat dienumerasi ketika jumlah
vektor cukup kecil. Enumerasi memberikan distribusi pengujian yang lengkap untuk
statistik dan input tersebut tetapi interpretasinya tetap bergantung pada
asumsi exchangeability.

Karena pengujian dilakukan pada beberapa konfigurasi, nilai p disesuaikan
menggunakan prosedur Benjamini--Hochberg. Prosedur ini ditujukan untuk
mengendalikan false discovery rate pada suatu keluarga pengujian di bawah asumsi
yang sesuai sehingga keputusan tidak hanya bergantung pada nilai p mentah setiap
konfigurasi @benjamini1995fdr. Konfigurasi yang tidak menunjukkan perbedaan
signifikan tetap tidak dapat disimpulkan memiliki interpretasi yang identik.

=== Kerangka Kerja Flower

Flower (Friendly Federated Learning Research Framework) merupakan kerangka kerja
open-source yang dikembangkan oleh #cite(<beutel2022flower>, form: "prose")
untuk simulasi dan implementasi sistem Federated Learning. Flower menyediakan
abstraksi tingkat tinggi yang memungkinkan peneliti mengimplementasikan berbagai paradigma agregasi dan model dengan kompatibilitas terhadap backend populer seperti
PyTorch, TensorFlow, dan scikit-learn. Penelitian ini menggunakan Flower sebagai
infrastruktur simulasi FL dengan implementasi mengikuti baseline hfedxgboost
pada repositori resmi Flower. Arsitektur Flower disajikan pada @fig-2-6.

#figure(
  image("resources/fig-2-6-arsitektur-flower.png"),
  caption: [Arsitektur Flower. Sumber: #cite(<beutel2022flower>, form: "prose").],
) <fig-2-6>

= METODOLOGI

== Metode yang Digunakan

Penelitian ini mengintegrasikan seluruh tahapan
deteksi financial fraud ke dalam satu pipeline terpadu, mulai dari akuisisi data
hingga analisis explainability. Pendekatan ini dipilih karena karakteristik
penelitian yang bertujuan membandingkan beberapa konfigurasi sistem Federated
Learning (FL) secara end-to-end. Dengan demikian, kerangka metodologi disusun
mengikuti alur kerja sistem yang reproducible dan dapat dievaluasi secara
objektif pada setiap tahapnya. Adapun pelaksanaan penelitian mengikuti alur yang
disajikan pada @fig-3-1.

#figure(
  image("resources/fig-3-1-alur-penelitian.png"),
  caption: [Alur pelaksanaan penelitian],
) <fig-3-1>

Penelitian dimulai dengan studi literatur terutama pada bidang Federated
Learning untuk financial fraud detection. Studi literatur diawali dengan
meninjau penelitian seputar Federated Learning secara umum terutama model serta
paradigma agregasi terbaru dalam lingkungan FL, seperti FedXGBllr. Setelah
proses ini, dilakukan identifikasi celah dan rumusan masalah di mana ditemukan
belum adanya perbandingan komprehensif antar model dan paradigma agregasi pada
lingkungan FL untuk financial fraud detection. Selain itu, penelitian terkait
Explainability dalam lingkungan FL juga masih minim sehingga juga menjadi celah
yang dapat ditelusuri.

Kemudian perancangan metodologi dilakukan dengan menentukan model-model yang
akan dievaluasi, kondisi heterogenitas data, penanganan class imbalance, dan
dataset yang akan digunakan dalam eksperimen. Setelah itu dilakukan persiapan
data yang digunakan dalam training dimulai dengan akuisisi data dari dataset
yang digunakan yang kemudian dibagi menjadi training set, validation set, dan
test set dengan proporsi 70:15:15. Data tersebut kemudian diproses sesuai dengan
karakteristik fitur masing-masing dataset. Selanjutnya implementasi model-model
yang akan digunakan dilakukan dengan menggunakan kerangka kerja simulasi cross-silo
FL yang sama agar hasil evaluasi dapat dibandingkan.

Pelatihan utamanya dilakukan secara federated tetapi juga secara terpusat
sebagai perbandingan. Pelatihan secara federated dilakukan menggunakan data dari
training set yang dipartisikan kepada seluruh client. Evaluasi performa
deteksi dilakukan terhadap kedua pelatihan terpusat dan juga federated sedangkan
evaluasi explainability (SHAP) hanya dilakukan terhadap pelatihan federated.

Pembahasan dilakukan terhadap hasil performa deteksi maupun hasil analisis
explainability tiap-tiap model pada tiap dataset dan skenario penelitian.
Analisis dan pembahasan ini disusun dengan menjawab rumusan masalah yang telah
ditentukan pada tahap awal penelitian. Setelah menjawab rumusan masalah yang
ada, penelitian ditutup dengan penarikan kesimpulan terhadap eksperimen yang
telah dilakukan serta saran untuk penelitian selanjutnya.

== Dataset yang Digunakan

Penelitian ini menggunakan tiga dataset deteksi financial fraud dengan
karakteristik domain yang berbeda. Dataset utama adalah Financial Fraud Detection Dataset yang merupakan
turunan simulator PaySim, yaitu simulasi transaksi mobile money. Dataset kedua
adalah ULB Credit Card Fraud Detection Dataset, yaitu transaksi kartu kredit
riil yang fiturnya telah dianonimkan melalui Principal Component Analysis (PCA).
Dataset ketiga adalah Bank Account Fraud (BAF), yaitu data sintetis aplikasi
pembukaan rekening bank yang berbeda dengan kedua dataset lainnya karena
menyediakan fitur bernama dan bermakna semantik. Penggunaan ketiga dataset
memungkinkan perbandingan hasil pada beberapa kondisi data namun tidak berarti
bahwa suatu model dapat digeneralisasikan ke seluruh domain fraud.

=== Karakteristik Dataset PaySim

Dataset utama penelitian ini adalah Financial Fraud Detection Dataset yang
dipublikasikan pada platform Kaggle oleh Sriharsha Eedala. Dataset tersebut
merupakan turunan dari simulator PaySim @lopezrojas2016paysim, yaitu simulator
transaksi mobile money yang dikembangkan berdasarkan log transaksi nyata dari
sebuah perusahaan jasa keuangan di Afrika. Dataset ini dipilih karena memenuhi
tiga kriteria yang relevan dengan konteks penelitian, yaitu class imbalance yang
ekstrem dengan rasio fraud sekitar 0,13%, struktur fitur transaksional tabular
yang mewakili karakteristik nyata sektor keuangan, dan skala data yang memadai
untuk simulasi federated dengan beberapa client. Karakteristik utama dataset
disajikan pada @tab-3-1.

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Atribut], [Nilai]),
    [Sumber], [Kaggle (Sriharsha Eedala)],
    [Jenis data], [Transaksi mobile money tabular],
    [Jumlah baris], [6.362.620 transaksi],
    [Jumlah kolom mentah], [11, termasuk label target],
    [Label target], [isFraud (1 = fraud, 0 = sah)],
    [Rasio fraud], [± 0,13% (8.213 transaksi fraud)],
    [Tipe fitur], [Numerik dan kategorikal],
  ),
  caption: [Karakteristik dataset PaySim],
) <tab-3-1>

Deskripsi setiap fitur disajikan pada @tab-3-2.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Nama Fitur], [Tipe], [Deskripsi]),
    [step], [Numerik], [Unit waktu transaksi],
    [type], [Kategorikal], [Jenis transaksi (CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER)],
    [amount], [Numerik], [Nominal transaksi dalam mata uang lokal],
    [nameOrig], [Kategorikal], [Identitas pengirim],
    [oldbalanceOrg], [Numerik], [Saldo pengirim sebelum transaksi],
    [newbalanceOrig], [Numerik], [Saldo pengirim setelah transaksi],
    [nameDest], [Kategorikal], [Identitas penerima],
    [oldbalanceDest], [Numerik], [Saldo penerima sebelum transaksi],
    [newbalanceDest], [Numerik], [Saldo penerima setelah transaksi],
    [isFraud], [Biner], [Label target (1 = fraud, 0 = sah)],
    [isFlaggedFraud], [Biner], [Flag deteksi rule-based legacy],
  ),
  caption: [Deskripsi fitur dataset PaySim],
) <tab-3-2>

=== Karakteristik Dataset ULB Credit Card

Dataset kedua pada penelitian ini adalah Credit Card Fraud Detection Dataset yang
dipublikasikan pada platform Kaggle oleh Machine Learning Group Université Libre
de Bruxelles (ULB). Dataset tersebut berisi transaksi kartu kredit riil nasabah
di Eropa selama dua hari pada September 2013. Berbeda dengan PaySim yang
bersifat sintetis, dataset ini merepresentasikan pola fraud kartu kredit yang
nyata sehingga berfungsi sebagai pembanding untuk menilai generalisasi model
pada domain fraud yang berbeda. Karakteristik utama dataset disajikan pada
@tab-3-3.

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Atribut], [Nilai]),
    [Sumber], [Kaggle (mlg-ulb/creditcardfraud, ULB)],
    [Jenis data], [Transaksi kartu kredit tabular (fitur ter-PCA)],
    [Jumlah baris], [284.807 transaksi],
    [Jumlah kolom mentah], [31 kolom (30 fitur + 1 label)],
    [Label target], [Class (1 = fraud, 0 = sah)],
    [Rasio fraud], [± 0,17% (492 transaksi fraud)],
    [Tipe fitur], [Numerik (Time, Amount, dan V1–V28 hasil PCA)],
  ),
  caption: [Karakteristik dataset ULB Credit Card],
) <tab-3-3>

Struktur fitur dataset ini berbeda secara fundamental dari PaySim. Fitur V1
hingga V28 merupakan komponen hasil transformasi PCA yang telah dianonimkan
untuk menjaga kerahasiaan informasi nasabah sehingga makna aslinya tidak
dipublikasikan. Komponen PCA bersifat tidak berkorelasi dan terurut menurut
besarnya variansi. Hanya dua fitur yang tersaji dalam skala asli, yaitu Time
(selisih waktu dalam detik terhadap transaksi pertama) dan Amount (nominal
transaksi). Maka dari itu, tahap preprocessing untuk dataset ini jauh lebih
ringkas karena tidak diperlukan pembersihan kolom identifier, one-hot encoding,
maupun feature engineering. Fitur V1--V28 digunakan sebagaimana tersedia dalam
dataset tanpa transformasi tambahan, sedangkan fitur Time dan Amount dinormalisasi.
Setelah proses ini, dataset menghasilkan vektor berdimensi 30 fitur yang
dikonsumsi oleh seluruh model secara identik dengan pipeline PaySim.

=== Karakteristik Dataset Bank Account Fraud (BAF)

Dataset ketiga penelitian ini adalah Bank Account Fraud (BAF) yang
dipublikasikan oleh Feedzai pada NeurIPS 2022 @jesus2022baf dan tersedia di
platform Kaggle. BAF berisi data aplikasi pembukaan rekening bank daring dengan
label fraud yang menandai aplikasi yang teridentifikasi sebagai penipuan
identitas. Penelitian ini menggunakan varian Base, yaitu data sintetis yang
dibangkitkan berdasarkan data nyata sehingga tidak diperlakukan sebagai
publikasi langsung atas catatan nasabah asli. Karakteristik utama dataset
disajikan pada @tab-baf-char.

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Atribut], [Nilai]),
    [Sumber], [Feedzai, varian Base; diakses melalui Kaggle (sgpjesus/bank-account-fraud-dataset-neurips-2022)],
    [Jenis data], [Data sintetis aplikasi pembukaan rekening bank, dibangkitkan berdasarkan data nyata],
    [Jumlah baris], [1.000.000 aplikasi],
    [Jumlah kolom mentah], [32 kolom (31 fitur + 1 label)],
    [Label target], [fraud_bool (1 = fraud, 0 = sah)],
    [Rasio fraud], [± 1,10% (11.029 aplikasi fraud)],
    [Tipe fitur], [Numerik dan kategorikal, dengan nama fitur yang bermakna semantik],
  ),
  caption: [Karakteristik dataset Bank Account Fraud (BAF)],
) <tab-baf-char>

Berbeda dengan PaySim yang memiliki sedikit fitur dan ULB yang fiturnya
teranonimkan melalui PCA, BAF menyediakan fitur bernama yang bermakna secara
semantik, seperti `income`, `customer_age`, `credit_risk_score`,
`proposed_credit_limit`, serta sejumlah fitur velocity dan riwayat alamat.
Kondisi ini menjadikan BAF sebagai dataset yang paling relevan untuk analisis
interpretabilitas berbasis SHAP karena kontribusi setiap fitur dapat ditafsirkan
secara langsung dalam konteks aplikasi pembukaan rekening. Makna semantik
tersebut melekat pada definisi kolomnya dan bukan pada klaim bahwa nilainya
merupakan catatan nasabah yang sebenarnya. Dataset ini memuat lima fitur
kategorikal (`payment_type`, `employment_status`, `housing_status`, `source`,
dan `device_os`) dan selebihnya merupakan fitur numerik.

== Perancangan Sistem

Sistem yang dirancang dalam penelitian ini terdiri atas lima lapisan yang saling terkait. Kelima lapisan tersebut adalah lapisan data dan preprocessing, lapisan partisi client, lapisan class imbalance handling, lapisan training model dengan paradigma agregasi FL masing-masing, serta lapisan evaluasi yang mencakup pengukuran performa dan analisis explainability. Setiap lapisan dibahas secara berurutan pada Subbab 3.3.1 hingga Subbab 3.3.5. Arsitektur umum sistem disajikan pada @fig-3-2.

#figure(
  image("resources/fig-3-2-lapisan-sistem.png"),
  caption: [Arsitektur umum sistem],
) <fig-3-2>

=== Perancangan Pembagian Data dan Tahap Preprocessing

Pembagian data dan preprocessing dirancang untuk dua tujuan. Pertama, seluruh model pada dataset yang sama harus menerima representasi numerik yang identik. Kedua, hasil pelatihan terpusat dan Federated Learning harus dapat dibandingkan menggunakan data evaluasi yang sama. Untuk itu, pembagian data dilakukan dalam dua tingkat, yaitu pembagian global menjadi training set, validation set, dan test set, kemudian partisi training set ke seluruh client pada skenario federated. Subbab ini membahas tingkat pertama beserta preprocessing, sedangkan partisi client dibahas pada Subbab 3.3.2.

Pada tingkat pertama, setiap dataset dibagi menjadi training set sebesar 70%, validation set sebesar 15%, dan test set sebesar 15%. Pembagian menggunakan stratified sampling, dan proporsi yang sama diterapkan pada ketiga dataset. Stratifikasi diperlukan karena kasus fraud sangat jarang. Dengan stratifikasi, proporsi fraud pada setiap subset tetap mendekati proporsi pada dataset aslinya. Pembagian ini bergantung pada random seed sehingga setiap seed menghasilkan training set, validation set, dan test set yang berbeda dengan proporsi fraud yang sama.

Ketiga subset tersebut memiliki fungsi yang berbeda. Training set merupakan satu-satunya sumber data training, baik untuk baseline terpusat maupun untuk model federated setelah dipartisi ke client. Validation set dipertahankan secara terpusat di server simulasi. Subset ini digunakan untuk memilih model GBM pada skema best-model selection serta memantau convergence dan early stopping. Test set juga dipertahankan secara terpusat dan hanya digunakan untuk evaluasi akhir setelah model ditetapkan. Dengan demikian, nilai pada test set mengukur kemampuan model terhadap data yang tidak memengaruhi keputusan apa pun selama training maupun pemilihan hyperparameter.

Urutan pembagian dan preprocessing juga diatur untuk mencegah data leakage. Pembagian global dilakukan lebih dulu, baru kemudian parameter preprocessing yang bergantung pada data dihitung. Nilai imputasi dan parameter scaling dipelajari hanya dari training set, lalu diterapkan pada validation set dan test set tanpa dihitung ulang. Adapun operasi dengan aturan tetap, seperti penghapusan fitur tertentu dan pembentukan fitur dari rumus per transaksi, tidak memerlukan estimasi parameter sehingga dapat diterapkan langsung pada setiap subset.

Pada PaySim, tiga fitur dihapus. Fitur `nameOrig` dan `nameDest` merupakan identitas akun pengirim dan penerima, sedangkan `isFlaggedFraud` merupakan penanda dari aturan deteksi yang digunakan sebelumnya. Fitur `isFraud` dipisahkan sebagai label target. Selanjutnya, dua fitur baru dibentuk untuk merepresentasikan ketidaksesuaian antara perubahan saldo dan nominal transaksi. Fitur `errorBalanceOrig` didefinisikan sebagai `newbalanceOrig` − `oldbalanceOrg` + `amount`, sedangkan `errorBalanceDest` didefinisikan sebagai `oldbalanceDest` + `amount` − `newbalanceDest`. Secara intuitif, pada transaksi yang tercatat wajar, saldo pengirim berkurang tepat sebesar nominal transaksi dan saldo penerima bertambah sebesar nominal yang sama sehingga kedua fitur bernilai nol. Nilai selain nol menandakan perubahan saldo yang tidak sesuai dengan nominal transaksi.

Fitur kategorikal `type` kemudian diubah menggunakan one-hot encoding menjadi lima fitur biner sesuai jenis transaksi. Seluruh matriks fitur ditransformasikan menggunakan StandardScaler dengan parameter yang dihitung dari training set. Representasi akhir PaySim terdiri atas 13 fitur, yaitu delapan fitur numerik dan lima fitur hasil one-hot encoding.

Preprocessing ULB Credit Card jauh lebih sederhana karena fitur V1--V28 telah melalui transformasi PCA. Fitur tersebut dipertahankan sebagaimana tersedia sehingga tidak diperlukan penghapusan identifier, pembentukan fitur turunan, maupun one-hot encoding. StandardScaler hanya diterapkan pada `Time` dan `Amount`, yaitu dua fitur yang masih berada pada skala aslinya, dengan parameter yang dihitung dari training set. Representasi akhir ULB Credit Card terdiri atas 30 fitur.

Pada BAF, preprocessing paling lengkap karena dataset ini memuat fitur kategorikal dan missing value. Fitur `device_fraud_count` dihapus karena bernilai nol pada seluruh baris sehingga tidak membawa informasi. Fitur `month` dikeluarkan dari himpunan fitur dan hanya disimpan sebagai informasi pendamping. Lima fitur kategorikal, yaitu `payment_type`, `employment_status`, `housing_status`, `source`, dan `device_os`, diubah menggunakan one-hot encoding. Daftar kategori setiap fitur ditetapkan di awal agar susunan kolom tetap sama pada seluruh subset dan client, termasuk ketika suatu client tidak memiliki kategori tertentu.

Lima fitur BAF menggunakan nilai −1 sebagai penanda missing value, yaitu `prev_address_months_count`, `bank_months_count`, `current_address_months_count`, `session_length_in_minutes`, dan `device_distinct_emails_8w`. Missing value handling dilakukan dalam tiga langkah. Pertama, indikator biner missing ditambahkan pada setiap fitur agar informasi mengenai missing value tetap tersimpan. Kedua, nilai −1 diganti menjadi nilai kosong. Ketiga, nilai kosong tersebut diimputasi menggunakan median dari training set. Indikator ini sangat berperan pada `prev_address_months_count` yang memiliki missing value pada sekitar 71% baris. Setelah imputasi median, fitur tersebut menjadi hampir konstan sehingga sebagian besar sinyalnya justru terkandung pada indikator missing. Kondisi ini merupakan sifat data yang telah diketahui, bukan kesalahan preprocessing.

Sebaliknya, nilai negatif pada `intended_balcon_amount`, `velocity_6h`, dan `credit_risk_score` dipertahankan karena tidak berfungsi sebagai penanda missing value. Setelah encoding dan imputasi, seluruh matriks fitur ditransformasikan menggunakan StandardScaler dengan parameter yang dihitung dari training set. Representasi akhir BAF terdiri atas 55 fitur, yaitu 24 fitur asli, 5 indikator missing, dan 26 fitur hasil one-hot encoding.

Dengan demikian, seluruh model pada dataset yang sama menerima matriks fitur yang identik, yaitu 13 fitur pada PaySim, 30 fitur pada ULB Credit Card, dan 55 fitur pada BAF.

=== Perancangan Skema Partisi Client

Partisi client dilakukan terhadap training set hasil preprocessing pada Subbab 3.3.1. Sebanyak lima client digunakan untuk merepresentasikan lingkungan simulasi federated. Pembagian data dirancang dalam dua skema, yaitu Independent and Identically Distributed (IID) dan Non-IID, untuk mengevaluasi pengaruh perbedaan distribusi data antar client terhadap performa model.

Pada skema IID, training set dibagi ke seluruh client dengan jumlah sampel yang relatif merata dan proporsi label yang mendekati distribusi training set secara keseluruhan. Skema ini berfungsi sebagai baseline federated ketika perbedaan distribusi data antar client relatif kecil. Perbandingan skema IID dengan baseline terpusat digunakan untuk mengamati perubahan performa akibat pelatihan federated pada kondisi tersebut.

Pada skema Non-IID, sampel setiap kelas dibagi ke seluruh client menggunakan distribusi Dirichlet. Parameter konsentrasi $alpha$ mengatur tingkat heterogenitas pembagian. Semakin kecil nilai $alpha$, semakin besar perbedaan proporsi kelas antar client. Eksperimen menggunakan $alpha$ = 0,5 untuk membentuk kondisi distribusi data yang heterogen. Hubungan antara pembagian global dan partisi client disajikan pada @fig-3-3.

#figure(
  image("resources/fig-3-3-pembagian-dua-tingkat.png"),
  caption: [Skema pembagian data dua tingkat],
) <fig-3-3>

=== Perancangan Skema Class Imbalance Handling

Class imbalance handling dirancang dalam dua konfigurasi, yaitu tanpa SMOTE sebagai baseline dan dengan SMOTE. Pada skenario federated, SMOTE diterapkan secara lokal pada setiap client setelah partisi dan sebelum training. Dengan cara ini, pembentukan sampel sintetis tidak memerlukan penggabungan data mentah antar client. Pada baseline terpusat, aturan yang sama diterapkan pada training set terpusat. Validation set dan test set tidak menerima sampel sintetis agar distribusi kelas pada data evaluasi tetap asli.

Parameter SMOTE pada @tab-3-smote berlaku sama untuk ketiga dataset. Nilai `sampling_strategy` sebesar 0,01 berarti sampel minoritas hanya ditambah hingga 1:100 terhadap mayoritas, bukan hingga seimbang 1:1, agar jumlah sampel sintetis tetap terbatas. Namun, parameter yang sama tidak menghasilkan jumlah maupun proporsi sampel sintetis yang sama karena distribusi kelas awal berbeda antar dataset dan antar client.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Parameter], [Nilai], [Keterangan]),
    [`sampling_strategy`], [0,01], [Rasio minoritas terhadap mayoritas setelah SMOTE (1:100)],
    [`k_neighbors`], [5], [Jumlah tetangga minoritas untuk interpolasi],
    [`random_state`], [seed + nomor client], [Agar dapat direproduksi dan berbeda antar client],
  ),
  caption: [Konfigurasi parameter SMOTE],
) <tab-3-smote>

Sebelum oversampling, jumlah sampel minoritas dan rasio kelas pada data training diperiksa terlebih dahulu. SMOTE dilewati pada dua kondisi. Pertama, jumlah sampel minoritas kurang dari enam karena `k_neighbors` sebesar 5. Kedua, rasio minoritas terhadap mayoritas telah mencapai atau melampaui 0,01.

Pada skenario Non-IID, pemeriksaan tersebut dilakukan secara terpisah untuk setiap client. Akibatnya, satu konfigurasi dengan SMOTE dapat mencakup client yang menerima sampel sintetis dan client yang datanya tidak berubah. Pengaruh SMOTE dievaluasi dengan membandingkan konfigurasi dengan dan tanpa SMOTE pada dataset, model, dan skema partisi yang sama. Pembagian data, parameter model, dan prosedur evaluasi pada setiap pasangan konfigurasi juga dipertahankan sama. Dengan demikian, perbedaan hasil dapat dikaitkan dengan penerapan SMOTE, dengan tetap memperhatikan status penerapannya pada setiap client.

=== Perancangan Pelatihan Model dan Skema Agregasi

Pelatihan federated dirancang untuk membandingkan enam model, yaitu Logistic Regression (LR), Support Vector Machine (SVM), Gradient Boosting Machine (GBM), FFD, FT-Transformer, dan FedXGBllr. Setiap model menggunakan paradigma agregasi yang disesuaikan dengan bentuk parameter dan arsitekturnya. Empat paradigma yang digunakan adalah FedAvg, best-model selection, accuracy-weighted FedAvg, serta tree ensemble aggregation dengan learnable learning rates melalui jaringan 1D CNN.

Pada LR dan SVM linear, setiap client melatih model menggunakan data lokal, lalu mengirimkan koefisien dan bias ke server. Server menggabungkan parameter tersebut menggunakan FedAvg, yaitu rata-rata berbobot berdasarkan jumlah sampel training setiap client. Parameter hasil agregasi kemudian digunakan untuk melanjutkan pelatihan lokal pada putaran berikutnya. LR menggunakan solver lbfgs yang optimasi lokalnya dibatasi oleh jumlah iterasi solver, bukan oleh local epochs seperti pada neural network.

Training lokal SVM menggunakan SGD dengan tiga langkah. Pertama, urutan sampel training diacak pada setiap putaran menggunakan seed yang berasal dari gabungan random seed, nomor putaran, dan nomor client. Kedua, client mengirimkan bobot hasil averaged SGD, yaitu rata-rata bobot selama training lokal pada putaran tersebut. Ketiga, learning rate bernilai konstan selama satu putaran dan menurun antar putaran sesuai @eq-svm-lr, sejalan dengan syarat convergence FedAvg pada data Non-IID @li2020fedavgconv.

$ eta_r = eta_0 / (1 + delta r) $ <eq-svm-lr>

dengan $eta_r$ sebagai learning rate pada putaran ke-$r$ ($r = 1, 2, dots, R$), $eta_0$ sebagai learning rate dasar, dan $delta$ sebagai laju penurunan learning rate. Nilai $delta = 0$ menghasilkan learning rate yang sama pada seluruh putaran.

Nilai $eta_0$ dan $delta$ dipilih secara terpisah untuk setiap konfigurasi dataset, skema partisi, dan SMOTE. Pemilihan didasarkan pada AUPRC validasi model global pada putaran terakhir pada seed 42, lalu nilai terpilih digunakan pada sembilan seed lainnya. Test set tidak digunakan dalam pemilihan tersebut.

Pada GBM, setiap client melatih ensemble pohon secara lokal. Server kemudian mengevaluasi seluruh model client menggunakan validation set terpusat dan memilih model dengan AUPRC tertinggi sebagai model global. Dengan demikian, agregasi GBM tidak merata-ratakan parameter maupun menggabungkan pohon dari seluruh client.

Pada FFD dan FT-Transformer, setiap client melatih jaringan selama $E$ local epochs, lalu mengirimkan parameternya ke server. Agregasi menggunakan accuracy-weighted FedAvg, yaitu FedAvg dengan bobot client yang mempertimbangkan jumlah sampel lokal dan AUPRC lokal client tersebut.

Training FedXGBllr dilakukan dalam dua tahap. Pada putaran ke-0, setiap client membentuk ensemble pohon XGBoost lokal, lalu server menggabungkan seluruh ensemble tersebut menjadi satu ensemble gabungan. Pada putaran 1 hingga $R$, output ensemble gabungan menjadi input bagi jaringan 1D CNN yang mempelajari bobot kontribusi setiap pohon. Parameter jaringan tersebut dilatih secara lokal dan diagregasi menggunakan FedAvg.

Sebagai pembanding, pelatihan terpusat dilakukan menggunakan LR, SVM linear, GBM, FFD, FT-Transformer, dan XGBoost pada training set yang tidak dipartisi ke client. XGBoost terpusat menjadi pembanding berbasis tree untuk FedXGBllr namun tanpa CNN. Pemetaan model, skema agregasi, dan pembanding terpusat disajikan pada @tab-3-4.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto),
    table.header([Model federated], [Kategori], [Skema Agregasi], [Pembanding terpusat]),
    [Logistic Regression (LR)], [Parametrik], [FedAvg], [LR],
    [Support Vector Machine (SVM)], [Parametrik (linear)], [FedAvg], [SVM linear],
    [Gradient Boosting Machine (GBM)], [Tree ensemble (histogram-based)], [Best-model selection], [GBM],
    [FFD], [Deep learning (1D CNN)], [Accuracy-weighted FedAvg], [FFD],
    [FT-Transformer], [Deep learning (tabular Transformer)], [Accuracy-weighted FedAvg], [FT-Transformer],
    [FedXGBllr], [Tree ensemble + CNN], [Tree ensemble aggregation + Learnable LR], [XGBoost],
  ),
  caption: [Pemetaan model dengan skema agregasi Federated Learning dan model pembanding terpusat],
) <tab-3-4>

=== Perancangan Modul Evaluasi

Modul evaluasi dirancang untuk mengukur dua aspek, yaitu performa deteksi dan karakteristik explainability model. Evaluasi performa menggunakan test set terpusat yang sama untuk seluruh konfigurasi pada setiap dataset. AUPRC digunakan sebagai metrik utama, sedangkan Recall\@5%FPR digunakan sebagai metrik pelengkap. Recall\@5%FPR mengukur proporsi kasus fraud yang berhasil dideteksi ketika False Positive Rate dibatasi paling banyak 5%.

Setiap konfigurasi dijalankan dengan sepuluh random seed. Seed menentukan pembagian data tingkat pertama, partisi client, pembentukan sampel sintetis SMOTE, dan inisialisasi model. Dengan demikian, variasi antar seed mencakup perbedaan test set sekaligus perbedaan partisi client. Performa setiap konfigurasi diringkas menggunakan rata-rata AUPRC sepuluh seed, sedangkan nilai per seed digunakan untuk menganalisis sumber variasi.

Perbandingan antar model dilakukan per blok, yaitu kombinasi dataset, skema partisi, dan konfigurasi SMOTE. Di dalam setiap blok, keenam model diurutkan berdasarkan rata-rata AUPRC sepuluh seed, lalu peringkatnya dirata-ratakan antar blok @demsar2006statistical. Rata-rata peringkat digunakan karena AUPRC antar dataset memiliki batas bawah yang berbeda sehingga tidak dapat dirata-ratakan secara langsung. Selain peringkat, persentase AUPRC terhadap model terbaik pada blok yang sama digunakan untuk mengukur stabilitas model.

// Ukuran yang dipakai BAB 4 (Gambar 4.10, 4.12, 4.16 dan <tab-4-smote-uji>). Kriteria uji dari analysis/smote_wilcoxon.py.

Perubahan antar kondisi, yaitu dari terpusat ke IID, dari IID ke Non-IID, dan dari tanpa SMOTE ke dengan SMOTE, dinyatakan sebagai persentase perubahan rata-rata AUPRC sepuluh seed pada model dan dataset yang sama. Selain itu, pengaruh SMOTE pada setiap model federated dan kondisi partisi diuji menggunakan uji Wilcoxon signed-rank dua arah atas sepuluh pasangan seed, yaitu AUPRC tanpa SMOTE dan dengan SMOTE pada seed yang sama. SMOTE dikategorikan membantu apabila nilai p di bawah 0,05 dan median selisihnya positif, merugikan apabila nilai p di bawah 0,05 dan median selisihnya negatif, serta tidak signifikan pada kondisi lainnya.

Pengaruh partisi Non-IID terhadap agregasi diukur menggunakan fraud weight, yaitu besar bobot ukuran data client yang jatuh pada kasus fraud, sebagaimana dirumuskan pada @eq-3-fraud-weight.

$ w_"fraud" = sum_(k=1)^K n_k / N dot f_k / F $ <eq-3-fraud-weight>

dengan $n_k$ sebagai jumlah sampel training client ke-$k$, $N$ sebagai total sampel training, $f_k$ sebagai jumlah fraud pada client ke-$k$, dan $F$ sebagai total fraud. Pada partisi IID dengan lima client yang sama besar, fraud weight bernilai 0,20.

Evaluasi explainability dirancang untuk mengukur kesepakatan antar client mengenai kepentingan fitur, serta perubahan kesepakatan tersebut dari kondisi IID ke Non-IID. Pengukuran dilakukan dengan menjelaskan satu model global akhir yang sama menggunakan dua komponen. Pertama, background data sebagai distribusi referensi. Kedua, explanation data sebagai sampel yang dijelaskan. Model dan explanation data dipertahankan sama sehingga perbandingan antar client mengukur pengaruh perbedaan background lokal. Dengan kata lain, mengukur kesepakatan fitur penting antar client yang menggunakan datanya sendiri sebagai acuan.

Background data setiap client terdiri atas 100 sampel dari data training lokal, termasuk sampel hasil SMOTE apabila oversampling diterapkan. Ukuran yang seragam ini digunakan untuk menyamakan referensi antar client. Explanation data terdiri atas 500 sampel tetap dari test set terpusat yang identik bagi seluruh client. Sampel diambil sesuai dengan rasio fraud pada test set. Jumlah sampel fraud yang terpilih turut dicatat karena rasio fraud yang rendah dapat menghasilkan sangat sedikit sampel fraud dalam explanation data.

Nilai SHAP menyatakan besar kontribusi setiap fitur terhadap prediksi model pada satu sampel. Nilai ini dihitung menggunakan explainer yang disesuaikan dengan jenis model, sebagaimana diringkas pada @tab-3-explainer.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Model], [Explainer], [Background]),
    [LR], [LinearSHAP], [100 sampel lokal (interventional)],
    [SVM], [LinearSHAP], [100 sampel lokal (interventional)],
    [GBM], [TreeSHAP], [100 sampel lokal (interventional)],
    [FFD], table.cell(rowspan: 3)[KernelSHAP], table.cell(rowspan: 3)[100 sampel lokal yang diringkas menjadi 10 titik dengan k-means],
    [FT-Transformer],
    [FedXGBllr],
  ),
  caption: [Pemetaan explainer per model],
) <tab-3-explainer>

LR dan SVM linear menggunakan LinearSHAP yang menghitung nilai SHAP secara eksak untuk model linear. GBM menggunakan TreeSHAP dengan mode interventional agar nilai SHAP dihitung berdasarkan background data setiap client. FFD, FT-Transformer, dan FedXGBllr menggunakan KernelSHAP, yaitu explainer yang dapat diterapkan pada model apa pun karena hanya membutuhkan output prediksi. FedXGBllr menggunakan KernelSHAP karena modelnya merupakan gabungan ensemble pohon dan jaringan CNN.

Nilai SHAP setiap sampel kemudian diringkas menjadi satu vektor feature importance untuk setiap client. Feature importance suatu fitur adalah rata-rata nilai absolut SHAP fitur tersebut pada seluruh explanation data, sebagaimana dinyatakan pada @eq-3-gcj.

$ g_(c,j) = 1 / N sum_(i=1)^N |phi_(c,j) (x_i)|, $ <eq-3-gcj>

dengan $g_(c,j)$ sebagai feature importance fitur $j$ pada client $c$, $N$ sebagai jumlah sampel pada explanation data, dan $phi_(c,j) (x_i)$ sebagai nilai SHAP fitur $j$ pada sampel $x_i$ yang dihitung menggunakan background data client $c$.

Vektor feature importance setiap client kemudian dibandingkan menggunakan beberapa ukuran yang terbagi dalam tiga kelompok. Pertama, rata-rata feature importance antar client menunjukkan fitur yang secara umum paling berkontribusi terhadap prediksi. Kedua, kesesuaian urutan kepentingan fitur antar client diukur menggunakan korelasi Spearman dan korelasi peringkat berbobot. Pembobotan pada korelasi peringkat berbobot dilakukan agar fitur dengan pengaruh yang kecil tidak berdampak besar pada keseluruhan peringkat. Ketiga, kesamaan himpunan fitur yang dianggap paling penting diukur menggunakan Jaccard similarity pada lima fitur teratas (Jaccard\@5) dan indeks Kuncheva. Indeks Kuncheva mengoreksi kesamaan himpunan fitur terhadap peluang terpilih secara acak. Koreksi ini diperlukan karena ketiga dataset memiliki jumlah fitur yang berbeda sehingga Jaccard\@5 tidak dapat langsung dibandingkan lintas dataset.

Ketidakpastian KernelSHAP diperiksa dengan mengulang perhitungan menggunakan dua seed koalisi pada setiap client, dengan model, background, dan explanation data yang tetap. Rata-rata korelasi Spearman pada lima pasangan dalam client, yaitu pasangan dua pengulangan dari client yang sama, digunakan sebagai acuan reliabilitas estimator atau noise floor. Kesepakatan antar client dihitung dari 20 pasangan, yaitu sepuluh pasangan client pada setiap seed. Kedua ukuran dihitung pada setiap konfigurasi agar variasi estimator diperiksa sesuai kondisi model dan data yang dievaluasi. Secara intuitif, noise floor menunjukkan seberapa mirip dua hasil KernelSHAP pada input yang sama persis. Apabila kesepakatan antar client setara dengan nilai tersebut, perbedaan antar client belum dapat dibedakan dari variasi estimator. Skema pengukuran tersebut disajikan pada @fig-3-4.

#figure(
  image("resources/fig-3-4-skema-dua-seed.png"),
  caption: [Skema pengukuran dua seed],
) <fig-3-4>

Perbedaan antara kesepakatan dalam client dan antar client diuji menggunakan sepuluh vektor importance yang berasal dari lima client dan dua seed. Seluruh 945 perfect matching dari sepuluh vektor tersebut dienumerasi. Setiap matching membentuk lima pasangan, dan statistik ujinya adalah selisih antara rata-rata korelasi kelima pasangan tersebut dan rata-rata korelasi 40 pasangan lainnya. Statistik ini berbeda dari ringkasan kesepakatan antar client yang menggunakan 20 pasangan dengan seed yang sama. Pada pemasangan asli, setiap pasangan menghubungkan dua pengulangan dari client yang sama. Nilai p dihitung sebagai proporsi matching dengan statistik sekurang-kurangnya sebesar statistik pemasangan asli. Secara intuitif, apabila client tidak berbeda, pasangan dua pengulangan dari client yang sama tidak akan tampak lebih mirip dibandingkan pasangan acak lainnya. Koreksi Benjamini--Hochberg diterapkan pada kelompok pengujian KernelSHAP multi-client dengan batas nilai p terkoreksi sebesar 0,05.

Hasil dilaporkan untuk setiap kombinasi dataset, model, skema partisi, dan konfigurasi SMOTE pada sepuluh seed. Perubahan kesepakatan dari kondisi IID ke Non-IID dibandingkan pada pasangan konfigurasi dengan model, dataset, dan konfigurasi SMOTE yang sama, menggunakan persentase perubahan rata-rata sepuluh seed. Perbandingan yang sama digunakan untuk perubahan kesepakatan dari tanpa SMOTE ke dengan SMOTE. Perubahan tersebut dianalisis dengan mempertimbangkan perbedaan background lokal dan ketidakpastian estimator agar variasi komputasi tidak langsung dianggap sebagai perbedaan interpretasi antar client.

== Implementasi Perancangan Sistem

Subbab ini menjelaskan implementasi komponen sistem yang telah dirancang pada Subbab 3.3. Urutan pembahasannya sama dengan perancangan, yaitu pembagian data dan preprocessing, partisi client, class imbalance handling, training dan agregasi model, serta evaluasi performa dan explainability. Implementasi menggunakan Python dengan library pendukung untuk simulasi Federated Learning, training model, analisis SHAP, dan pengelolaan eksperimen. Rincian perangkat lunak yang digunakan disajikan pada @tab-3-5.

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Komponen], [Spesifikasi]),
    [Bahasa pemrograman], [Python 3.10.x],
    [Framework FL], [Flower (flwr) 1.5.0 dengan simulasi berbasis Ray],
    [Deep learning], [PyTorch 2.8.0, torchmetrics 1.8.2],
    [Orkestrasi konfigurasi], [Hydra 1.3.2 (FedXGBllr); YAML + argparse (model lain)],
    [Library ML klasik], [scikit-learn 1.5.0, XGBoost 2.0.0],
    [Penanganan class imbalance], [imbalanced-learn (SMOTE)],
    [Library XAI], [SHAP (shap) 0.49.1],
    [Library numerik & DataFrame], [NumPy, Pandas, SciPy],
    [Library visualisasi], [Matplotlib, Seaborn],
    [Pelacakan eksperimen], [Weights & Biases (wandb 0.15.12)],
    [Pengujian regresi], [pytest],
  ),
  caption: [Spesifikasi lingkungan pengembangan],
) <tab-3-5>

=== Implementasi Tahap Preprocessing

Preprocessing diimplementasikan secara terpisah untuk setiap dataset. Setiap implementasi menghasilkan matriks fitur numerik, label target, dan daftar nama fitur hasil transformasi. Data dibagi terlebih dahulu menjadi training set, validation set, dan test set. Parameter transformasi kemudian dihitung hanya dari training set dan digunakan kembali pada validation set dan test set tanpa dihitung ulang.

Pada PaySim, implementasi meliputi penghapusan fitur yang tidak digunakan, pembentukan `errorBalanceOrig` dan `errorBalanceDest`, one-hot encoding pada `type`, serta scaling terhadap seluruh matriks fitur. Pada ULB Credit Card, StandardScaler hanya diterapkan pada `Time` dan `Amount`. Pada BAF, implementasi mencakup penghapusan fitur, penggantian nilai −1 menjadi nilai kosong, pembentukan indikator missing, imputasi median, one-hot encoding, dan scaling.

Hasil transformasi digunakan sebagai input yang sama bagi seluruh model pada dataset yang sama sehingga dimensi dan urutan fitur tetap konsisten. Nama fitur turut disimpan untuk menghubungkan nilai SHAP dengan fitur yang dijelaskan. Dimensi input setiap dataset setelah preprocessing disajikan pada @tab-3-dimensi.

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Dataset], [Dimensi input]),
    [PaySim], [13 fitur],
    [ULB Credit Card], [30 fitur],
    [BAF], [55 fitur],
  ),
  caption: [Dimensi input setiap dataset setelah preprocessing],
) <tab-3-dimensi>

=== Implementasi Modul Partisi Client

Modul partisi menerima training set hasil preprocessing dan menghasilkan indeks sampel untuk lima client. Pada skema IID, sampel dibagi dengan jumlah yang relatif merata dan proporsi label yang mendekati distribusi training set. Pada skema Non-IID, pembagian dilakukan secara terpisah untuk setiap kelas menggunakan distribusi Dirichlet dengan parameter konsentrasi $alpha$ yang ditetapkan pada Subbab 3.3.2. Untuk setiap kelas, distribusi Dirichlet menghasilkan lima proporsi dan setiap client menerima sampel kelas tersebut sebanyak proporsinya.

Partisi dibentuk menggunakan random seed yang tetap agar pembagian dapat direplikasi. Indeks partisi yang sama digunakan oleh seluruh model pada kombinasi dataset dan skema partisi yang sama. Konfigurasi dengan dan tanpa SMOTE juga menggunakan partisi awal yang sama sehingga perbandingan keduanya tidak dipengaruhi oleh perbedaan alokasi sampel ke client.

Validation set dan test set tidak dipartisi dan tetap berada di server simulasi. Setiap client memperoleh subset training lokal $D_k subset D_"train"$ tanpa pembagian tambahan menjadi local validation set. Pada konfigurasi dengan SMOTE, subset tersebut diteruskan ke modul oversampling lokal sebelum digunakan untuk training. Pada konfigurasi tanpa SMOTE, data lokal digunakan secara langsung.

=== Implementasi Modul SMOTE Lokal

Modul SMOTE lokal diimplementasikan menggunakan library imbalanced-learn. Modul menerima matriks fitur dan label dari partisi setiap client, lalu melakukan oversampling sebelum data digunakan untuk pelatihan lokal. Parameter yang digunakan sesuai dengan @tab-3-smote. Sebelum oversampling, modul menjalankan pemeriksaan kelayakan sebagaimana dirancang pada Subbab 3.3.3. Apabila salah satu kondisi pelewatan terpenuhi, modul mengembalikan data asli tanpa perubahan.

Setiap pemanggilan modul mencatat jumlah sampel fraud dan sampel sah sebelum oversampling, jumlah sampel sintetis yang dihasilkan, serta status penerapan atau alasan SMOTE dilewati. Modul juga mencatat multiplier sintesis, yaitu rasio jumlah sampel sintetis terhadap jumlah sampel fraud asli. Ukuran ini menunjukkan seberapa besar penambahan data sintetis dibandingkan sampel minoritas yang benar-benar tersedia.

=== Implementasi Pelatihan Model dan Skema Agregasi <sec-impl-pelatihan>


Pelatihan federated diimplementasikan menggunakan kerangka kerja Flower. Empat skema agregasi pada @tab-3-4 diimplementasikan melalui strategi yang disesuaikan dengan karakteristik parameter setiap model. Komponen client menjalankan pelatihan lokal dan mengirimkan hasilnya ke server, sedangkan komponen server mengatur agregasi, evaluasi model global, dan penghentian training. Pada setiap eksekusi, seluruh proses yang mengandung unsur random, seperti pembagian data, pembentukan partisi, pengambilan sampel, dan inisialisasi model, diambil dari satu random seed. Sepuluh seed yang digunakan tercantum pada @tab-3-hp-umum. Versi library dan konfigurasi eksperimen juga dicatat untuk mendukung reproduksibilitas. Adapun hyperparameter ditetapkan sesuai dengan nilai acuan dari library atau implementasi baseline, kecuali $eta_0$ dan $delta$ SVM yang dipilih melalui grid search. Konfigurasi umum seluruh model disajikan pada @tab-3-hp-umum.

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Parameter], [Nilai]),
    [Jumlah client (K)], [5],
    [Dirichlet $alpha$], [0,5],
    [Random seed], [1, 2, 3, 4, 5, 6, 7, 42, 123, 2024],
    [`k_neighbors` (SMOTE)], [5],
    [`sampling_strategy` (SMOTE)], [0,01],
  ),
  caption: [Konfigurasi umum eksperimen],
) <tab-3-hp-umum>

LR diimplementasikan menggunakan LogisticRegression dari scikit-learn dengan solver lbfgs, sedangkan SVM linear menggunakan SGDClassifier dengan loss hinge. Koefisien dan bias setiap client digabungkan menggunakan FedAvg sesuai rancangan pada Subbab 3.3.4. Hyperparameter LR disajikan pada @tab-3-hp-lr.

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Parameter], [Nilai]),
    [Global rounds (R)], [20],
    [Local epochs (E)], [1],
    [C], [1,0],
    [max_iter], [1000],
  ),
  caption: [Konfigurasi hyperparameter LR],
) <tab-3-hp-lr>

Pada SVM, setiap client membentuk SGDClassifier baru pada setiap putaran, lalu bobot awalnya diisi dengan parameter model global melalui `warm_start`. Parameter `random_state` diisi dengan seed putaran dan client, `average` bernilai `True`, dan `learning_rate` bernilai `constant` dengan `eta0` sebesar $eta_r$ pada @eq-svm-lr. Nilai $eta_0$ dan $delta$ dipilih melalui grid search. Setiap titik grid dijalankan sebagai satu training federated lengkap, lalu titik dengan AUPRC validasi tertinggi pada putaran terakhir dipilih. Hyperparameter SVM beserta kandidat nilai tersebut disajikan pada @tab-3-hp-svm, sedangkan nilai terpilih setiap konfigurasi disajikan pada @tab-3-svm-lr. Adapun SVM terpusat menggunakan LinearSVC dengan C sebesar 1,0 dan max_iter 1000, yaitu solver batch yang dilatih sekali pada seluruh training set, sehingga prosedur optimasinya berbeda dari SVM federated.

// LinearSVC: experiments/centralized_baseline/run_svm.py; BAB 4 Subbab 4.2.1 menyebut
// perbedaan prosedur optimasi dengan SVM terpusat.

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Parameter], [Nilai]),
    [Global rounds (R)], [20],
    [Local epochs (E)], [1],
    [max_iter (epoch SGD per putaran)], [5],
    [alpha (regularisasi L2)], [0,0001],
    [loss], [hinge (linear SVM)],
    [average], [True (averaged SGD)],
    [learning_rate], [$eta_r$],
    [Kandidat $eta_0$], [0,00001; 0,0001; 0,001; 0,01; 0,1; 1],
    [Kandidat $delta$], [0; 0,1; 0,5; 2,5],
  ),
  caption: [Konfigurasi hyperparameter SVM],
) <tab-3-hp-svm>

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto),
    table.header([Dataset], [Skema partisi], [SMOTE], [$eta_0$], [$delta$]),
    table.cell(rowspan: 4)[PaySim],
    [IID], [Tanpa SMOTE], [0,1], [2,5],
    [IID], [SMOTE], [0,01], [2,5],
    [Non-IID], [Tanpa SMOTE], [1], [0,5],
    [Non-IID], [SMOTE], [0,1], [0],
    table.cell(rowspan: 4)[ULB],
    [IID], [Tanpa SMOTE], [0,1], [2,5],
    [IID], [SMOTE], [0,01], [2,5],
    [Non-IID], [Tanpa SMOTE], [0,1], [2,5],
    [Non-IID], [SMOTE], [0,001], [0,1],
    table.cell(rowspan: 3)[BAF],
    [IID], [Tanpa SMOTE], [0,0001], [0,1],
    [Non-IID], [Tanpa SMOTE], [0,0001], [0],
    [Non-IID], [SMOTE], [0,0001], [0,5],
  ),
  caption: [Nilai $eta_0$ dan $delta$ SVM terpilih per konfigurasi],
) <tab-3-svm-lr>

GBM diimplementasikan menggunakan HistGradientBoostingClassifier. Setiap client melatih model hingga batas `max_iter`. Server kemudian menentukan prefix setiap model client, yaitu $k^*$ pohon pertama dengan AUPRC validasi tertinggi, lalu memilih model client dengan AUPRC validasi tertinggi sebagai model global sesuai @eq-bestmodel. Kedua pemilihan tersebut menggunakan validation set terpusat. Hyperparameter GBM disajikan pada @tab-3-hp-gbm.

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Parameter], [Nilai]),
    [Global rounds (R)], [20],
    [max_iter (n_estimators)], [100],
    [learning_rate], [0,1],
    [max_depth], [6],
    [Seleksi iterasi], [Validation set],
  ),
  caption: [Konfigurasi hyperparameter GBM],
) <tab-3-hp-gbm>

FFD diimplementasikan sebagai jaringan 1D CNN, sedangkan FT-Transformer diimplementasikan sebagai tabular Transformer. Kedua model dilatih secara lokal menggunakan PyTorch, lalu parameternya diagregasi menggunakan accuracy-weighted FedAvg. Bobot setiap client dihitung dari perkalian jumlah sampel training lokal dengan AUPRC lokal, kemudian dinormalisasi terhadap jumlah bobot seluruh client. Apabila SMOTE diterapkan, jumlah sampel yang digunakan adalah jumlah setelah oversampling. Hyperparameter FFD dan FT-Transformer disajikan pada @tab-3-hp-ffd dan @tab-3-hp-ft.

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Parameter], [Nilai]),
    [Global rounds (R)], [20],
    [Local epochs (E)], [5],
    [batch_size], [80],
    [learning rate], [0,01],
  ),
  caption: [Konfigurasi hyperparameter FFD],
) <tab-3-hp-ffd>

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Parameter], [Nilai]),
    [Global rounds (R)], [20],
    [Local epochs (E)], [3],
    [d_model / nhead / num_layers], [64 / 4 / 2],
    [dim_feedforward / dropout], [256 / 0,1],
    [batch_size / learning rate / weight_decay], [64 / 0,001 / 0,0001],
  ),
  caption: [Konfigurasi hyperparameter FT-Transformer],
) <tab-3-hp-ft>

FedXGBllr diimplementasikan dengan mengacu pada baseline hfedxgboost pada repositori Flower. Pada tahap pertama, setiap client melatih sejumlah pohon XGBoost. Ensemble lokal tersebut kemudian dihimpun menjadi ensemble gabungan berukuran $M times K$, dengan $M$ sebagai jumlah pohon per-client dan $K$ sebagai jumlah client. Pada tahap kedua, output ensemble gabungan digunakan oleh jaringan 1D CNN untuk mempelajari bobot kontribusi setiap pohon. Ukuran kernel dan stride CNN ditetapkan sama dengan jumlah pohon per-client sehingga setiap langkah konvolusi mencakup seluruh pohon dari satu client. Parameter CNN dilatih secara lokal dan diagregasi menggunakan FedAvg. Hyperparameter FedXGBllr disajikan pada @tab-3-hp-fedxgbllr.

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Parameter], [Nilai]),
    table.cell(rowspan: 2)[Global rounds (R)], [20 (PaySim)],
    [50 (ULB dan BAF)],
    [Jumlah pohon per-client], [50],
    [XGBoost: max_depth / learning_rate], [6 / 0,1],
    [XGBoost: subsample / alpha / gamma], [0,8 / 5 / 5],
    [XGBoost: base_score], [0,5],
    [1D CNN kernel_size (= stride)], [50],
    [1D CNN learning rate], [0,0005],
    [Iterasi CNN per putaran], [50],
    [Early stopping (patience)], [10 putaran],
  ),
  caption: [Konfigurasi hyperparameter FedXGBllr],
) <tab-3-hp-fedxgbllr>

Batas maksimum putaran setiap model tercantum pada tabel hyperparameter model tersebut. Batas putaran FedXGBllr pada ULB Credit Card dan BAF berbeda dari model lainnya. Pada FedXGBllr, jumlah putaran yang dijalankan dapat lebih kecil daripada batas tersebut apabila kriteria early stopping terpenuhi. Batas 50 putaran digunakan karena pada ULB dan BAF Non-IID dengan SMOTE, AUPRC validasi FedXGBllr baru mencapai nilai tertinggi pada putaran ke-50.

Validation set terpusat digunakan sebagai sumber evaluasi global pada seluruh skema. Pada LR, SVM, FFD, dan FT-Transformer, AUPRC validasi digunakan untuk memantau model global, sedangkan training selalu dijalankan hingga batas putaran. Pada GBM, AUPRC validasi digunakan untuk memilih prefix boosting dan model client terbaik. Pada FedXGBllr, AUPRC validasi digunakan untuk memantau training CNN dan menentukan early stopping. Model yang dievaluasi pada test set adalah model global pada putaran terakhir yang dijalankan.

=== Implementasi Modul Evaluasi dan SHAP

Evaluasi dilakukan terhadap model akhir, yaitu model global pada putaran terakhir yang dijalankan. Model yang sama digunakan untuk evaluasi performa dan analisis SHAP. Seluruh model pada dataset yang sama dievaluasi menggunakan test set dan prosedur perhitungan yang seragam. Metrik performa dihitung sesuai rancangan pada Subbab 3.3.5.

Sebagai analisis pendukung, setiap sampel minoritas pada training set sebelum SMOTE dikelompokkan berdasarkan jumlah sampel minoritas di antara lima tetangga terdekatnya. Sampel dengan empat atau lima tetangga minoritas dikategorikan safe, dua atau tiga borderline, satu rare, dan tanpa tetangga minoritas outlier @napierala2016types. Dengan kata lain, sampel safe berada di tengah kelompok fraud, sedangkan sampel outlier dikelilingi transaksi sah. Tetangga dicari dengan jarak Euclidean pada fitur hasil preprocessing, menggunakan seluruh training set pada ULB dan BAF serta 500.000 baris acak pada PaySim.

Analisis pendukung berikutnya memeriksa tingkat kesulitan setiap kasus fraud menggunakan instance hardness @smith2014instance. Instance hardness adalah peluang suatu sampel salah diklasifikasi. Nilainya dihitung dari rata-rata probabilitas kelas yang benar menurut sekumpulan model, sebagaimana dirumuskan pada @eq-ih:

$ "IH"(x, y) = 1 - 1 / abs(L) sum_(j=1)^(abs(L)) p(y | x, l_j) $ <eq-ih>

dengan $x$ sebagai sampel, $y$ sebagai kelasnya, $L$ sebagai kumpulan model, dan $p(y | x, l_j)$ sebagai probabilitas kelas $y$ yang diberikan model ke-$j$. Nilai 0 berarti seluruh model yakin akan kelas yang benar, sedangkan nilai 1 berarti seluruh model yakin akan kelas yang salah.

Probabilitas tersebut diperoleh dari skor out-of-fold model diagnostik, yaitu LR dan XGBoost yang dilatih dengan 5-fold cross-validation. Model diagnostik bukan bagian dari keenam model penelitian, dan pembagian fold-nya tidak bergantung pada seed eksekusi. Instance hardness dihitung terpisah untuk LR dan XGBoost, yaitu $abs(L) = 1$, agar kesulitan bagi model parametrik dan model berbasis tree dapat dibedakan.

Kategori mudah dan sulit ditentukan dengan membandingkan skor kasus fraud terhadap skor transaksi sah, bukan dengan ambang probabilitas. Kasus fraud dikategorikan sulit apabila skornya berada di bawah sebagian kecil transaksi sah dengan skor tertinggi. Pada PaySim, kategori ini dihitung terpisah untuk LR dan XGBoost. Pada ULB, kasus fraud dikategorikan sulit apabila sulit bagi kedua model. Pada BAF, kasus fraud dikategorikan mudah apabila skor XGBoost masuk 1% skor transaksi sah tertinggi. Untuk membandingkan tingkat kesulitan antar dataset, digunakan persentase kasus fraud yang terdeteksi pada FPR 1%, yaitu kasus fraud dengan skor lebih tinggi daripada 99% transaksi sah. Ukuran ini digunakan karena tidak bergantung pada skala probabilitas model. Sebaran kasus fraud divisualisasikan dengan t-SNE @vandermaaten2008tsne pada seluruh kasus fraud dan 20.000 transaksi sah acak, menggunakan fitur yang telah distandardisasi.

Analisis SHAP diimplementasikan sesuai rancangan pada Subbab 3.3.5 dan dilakukan pada model hasil eksekusi kesepuluh seed, yaitu 66 konfigurasi federated per seed. Background data setiap client terdiri atas 100 sampel dari data training lokal setelah class imbalance handling. Pada KernelSHAP, 100 sampel background tersebut diringkas menjadi 10 sentroid menggunakan k-means. Explanation data diambil sesuai rasio fraud pada test set dengan ketentuan sedikitnya terdapat satu sampel fraud.

KernelSHAP pada FFD, FT-Transformer, dan FedXGBllr dijalankan dengan 500 koalisi, yaitu 500 kombinasi fitur yang dievaluasi untuk mengestimasi nilai SHAP. Pengulangan KernelSHAP dengan dua seed koalisi, perhitungan ukuran kesepakatan antar client, dan pengujian berbasis enumerasi perfect matching dijalankan sesuai rancangan pada Subbab 3.3.5.

= HASIL DAN PEMBAHASAN

Penelitian dilakukan sebanyak 108 sel yang terdiri atas 3 dataset, 6 model, 3 kondisi
partisi, dan 2 kondisi penanganan class imbalance. Dari 108 sel tersebut, 12 di
antaranya tidak dijalankan sehingga menyisakan 96 sel yang dieksekusi. Setiap sel dijalankan dengan sepuluh seed, yaitu 1, 2, 3, 4, 5, 6, 7, 42, 123, dan 2024, sehingga hasil pada bab ini dirangkum dari 960 eksekusi. Sel-sel yang tidak dijalankan adalah sel SMOTE pada dataset BAF kondisi terpusat dan IID karena rasio fraud dataset yang lebih tinggi, yakni 1,1%, daripada syarat SMOTE pada penelitian ini, yakni 1%. Adapun salah satu metrik penilaian yang
digunakan dalam penelitian ini, yaitu AUPRC dapat memiliki makna berbeda antar
dataset karena masing-masing memiliki batas bawah yang berbeda sesuai dengan rasio fraud awal dataset, yakni 0,00129 pada PaySim, 0,00173 pada ULB, dan 0,01103 pada
BAF @saito2015.

Seluruh model pada dataset yang sama menggunakan fitur-fitur yang sama setelah preprocessing, yaitu 13 fitur pada PaySim, 30 fitur pada ULB, dan 55 fitur
pada BAF. @tab-4-fitur-paysim dan @tab-4-fitur-baf menyajikan lima fitur yang paling memengaruhi prediksi keenam model dalam penelitian ini berdasarkan nilai SHAP yang akan dibahas lebih lanjut pada @sec-hasil-rq3. Adapun seluruh fitur ULB, yang sebagian besar merupakan hasil PCA, beserta tipe datanya disajikan pada @tab-4-fitur-ulb.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Fitur], [Tipe data], [Deskripsi]),
    [`errorBalanceOrig`], [Numerik], [Selisih antara perubahan saldo pengirim dan nominal transaksi],
    [`type_PAYMENT`], [Biner], [Penanda jenis transaksi PAYMENT (pembayaran)],
    [`amount`], [Numerik], [Nominal transaksi],
    [`newbalanceOrig`], [Numerik], [Saldo pengirim setelah transaksi],
    [`type_CASH_OUT`], [Biner], [Penanda jenis transaksi CASH_OUT (penarikan tunai)],
  ),
  caption: [Lima fitur terpenting PaySim berdasarkan nilai SHAP],
) <tab-4-fitur-paysim>

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Fitur], [Tipe data]),
    [`Time`], [Numerik],
    [`V1`--`V28` (28 fitur)], [Numerik],
    [`Amount`], [Numerik],
  ),
  caption: [Fitur dan tipe data ULB setelah preprocessing],
) <tab-4-fitur-ulb>

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Fitur], [Tipe data], [Deskripsi]),
    [`prev_address_months_count_missing`], [Biner], [Indikator missing untuk lama tinggal di alamat sebelumnya (bernilai −1 pada data asli)],
    [`phone_home_valid`], [Biner], [Validitas nomor telepon rumah yang diberikan pemohon],
    [`has_other_cards`], [Biner], [Pemohon memiliki kartu lain di bank yang sama],
    [`housing_status_BA`], [Biner], [Status tempat tinggal pemohon kategori BA (kode kategori dianonimkan)],
    [`keep_alive_session`], [Biner], [Pemohon memilih tetap login selama sesi aplikasi],
  ),
  caption: [Lima fitur terpenting BAF berdasarkan nilai SHAP],
) <tab-4-fitur-baf>

== Perbandingan Performa Model Federated Learning

// Subbab 4.1 dan 4.2: sepuluh seed dengan SVM v2. Sumber angka: v2/results/svm/pages/v2/results/seeds/_bundle/
// (metrics_long.csv, partitions.csv, client_weights.csv) dan v2/results/svm/pages/v2/results/ranking/block_scores.csv,
// serta analysis/10seeds/ (README.md dan cache/). Rata-rata peringkat dan persentase per dataset dihitung hanya dari
// blok federated (keputusan penulis, 15 Des 2026), bukan dari cakupan C_* rank_summary.csv yang menyertakan blok terpusat.

=== Perbandingan Rata-Rata Peringkat AUPRC antar Model

Sebagaimana dijelaskan pada awal bab ini, nilai AUPRC antar dataset tidak dapat langsung dibandingkan karena masing-masing dataset memiliki rasio fraud dan batas bawah AUPRC yang berbeda. Oleh karena itu, @fig-4-auprc-boxplot menyajikan distribusi nilai AUPRC seluruh konfigurasi dan seed pada masing-masing dataset untuk memberikan gambaran yang lebih umum mengenai variasi hasil yang diperoleh.

#figure(
  image("resources/fig-4-auprc-boxplot.png"),
  caption: [Distribusi AUPRC test seluruh konfigurasi dan seed per dataset],
) <fig-4-auprc-boxplot>

// 960 eksekusi: PaySim 0,431–0,999 (minimum SVM Non-IID tanpa SMOTE seed 6); kuartil ULB 0,745–0,817; kuartil BAF 0,136–0,159.

Berdasarkan @fig-4-auprc-boxplot, PaySim menunjukkan rentang hasil yang paling lebar, dengan nilai AUPRC pada beberapa konfigurasi mendekati 1,0, tetapi juga mengalami penurunan hingga sekitar 0,4 pada konfigurasi tertentu. ULB menunjukkan hasil yang relatif lebih konsisten dengan sebagian besar nilai AUPRC berada pada kisaran 0,75–0,82. Sementara itu, BAF memiliki nilai AUPRC yang secara numerik lebih rendah dan terkonsentrasi pada kisaran 0,14–0,16. Perbedaan tersebut tidak secara langsung menunjukkan bahwa suatu dataset lebih mudah atau lebih sulit dibandingkan dataset lainnya hanya berdasarkan nilai AUPRC, tetapi menunjukkan bahwa karakteristik data dan tingkat kesulitan deteksi fraud pada masing-masing dataset menghasilkan pola performa yang berbeda.

Karena perbedaan skala tersebut, perbandingan antar model dilakukan menggunakan rata-rata peringkat dan bukan rata-rata AUPRC mentah. Setiap kombinasi dataset, kondisi partisi, dan konfigurasi SMOTE diperlakukan sebagai satu blok. Pelatihan federated menghasilkan 11 blok, yaitu empat blok pada PaySim, empat blok pada ULB, dan tiga blok pada BAF (tanpa BAF IID dengan SMOTE). Di dalam setiap blok, keenam model diurutkan berdasarkan rata-rata AUPRC sepuluh seed, dengan peringkat 1 sebagai yang terbaik. Peringkat tersebut kemudian dirata-ratakan antar blok @demsar2006statistical.

FT-Transformer memperoleh rata-rata peringkat terbaik pada pelatihan federated, yaitu 2,09 dari 11 blok. Kemudian GBM dan FedXGBllr dengan 2,55 dan 2,64, serta FFD dengan 3,36, sedangkan terakhir LR dan SVM dengan 4,73 dan 5,64. Namun, urutan tersebut berubah apabila blok ditinjau berdasarkan adanya SMOTE atau tidak. Tanpa SMOTE, FFD naik dari posisi keempat ke posisi kedua dengan rata-rata peringkat 2,50, sedangkan GBM turun dari posisi kedua ke posisi keempat dengan 3,50. Dengan SMOTE, GBM dan FedXGBllr menempati posisi pertama dan kedua dengan 1,40 dan 2,20, sedangkan FT-Transformer turun ke posisi ketiga dengan 2,40. Perbedaan ini berkaitan dengan pengaruh SMOTE yang berbeda pada setiap model, yang akan dibahas pada Subbab 4.2. Rata-rata peringkat pada setiap blok disajikan pada @tab-4-mean-rank.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    table.header(
      table.cell(rowspan: 2)[Model],
      table.cell(rowspan: 2)[Seluruh blok (11)],
      table.cell(colspan: 2)[Berdasarkan SMOTE],
      table.cell(colspan: 3)[Berdasarkan dataset],
      [Tanpa SMOTE (6)], [SMOTE (5)], [PaySim (4)], [ULB (4)], [BAF (3)],
    ),
    [LR], [4,73], [4,50], [5,00], [5,00], [4,75], [4,33],
    [SVM], [5,64], [5,67], [5,60], [6,00], [5,25], [5,67],
    [GBM], [2,55], [3,50], [*1,40*], [*1,25*], [3,50], [3,00],
    [FFD], [3,36], [2,50], [4,40], [4,00], [2,75], [3,33],
    [FT-Transformer], [*2,09*], [*1,83*], [2,40], [3,00], [*1,50*], [*1,67*],
    [FedXGBllr], [2,64], [3,00], [2,20], [1,75], [3,25], [3,00],
  ),
  caption: [Rata-rata peringkat AUPRC model federated pada setiap blok],
) <tab-4-mean-rank>

Pada PaySim, urutan model mengikuti kelompok modelnya. Model berbasis tree, yaitu GBM dan FedXGBllr, menempati dua peringkat teratas dengan rata-rata 1,25 dan 1,75. Model deep learning, yaitu FT-Transformer dan FFD, berada di tengah dengan 3,00 dan 4,00, sedangkan model parametrik LR dan SVM berada di bawah dengan 5,00 dan 6,00. Urutan ini hampir tidak berubah antar blok, karena FT-Transformer, FFD, LR, dan SVM menempati peringkat yang sama pada keempat blok PaySim. Meskipun demikian, hasil antar seed lebih beragam pada kondisi Non-IID. AUPRC FFD tanpa SMOTE hanya berkisar 0,750–0,782 pada IID, tetapi 0,647–0,799 pada Non-IID.

Pada ULB, perbedaan rata-rata peringkat antar model lebih kecil. FT-Transformer memperoleh rata-rata 1,50, kemudian FFD dengan 2,75, FedXGBllr dengan 3,25, dan GBM dengan 3,50. Adapun LR dan SVM memperoleh 4,75 dan 5,25. Berbeda dengan PaySim, hasil antar seed pada ULB beragam pada setiap kondisi partisi, baik terpusat, IID, maupun Non-IID. Sebagai contoh, AUPRC LR tanpa SMOTE berkisar 0,678–0,811 pada kondisi terpusat, 0,684–0,814 pada IID, dan 0,681–0,809 pada Non-IID. Karena rentangnya hampir sama pada ketiga kondisi, variasi tersebut bukan berasal dari kondisi partisi.

Pada BAF, FT-Transformer kembali memperoleh rata-rata peringkat terbaik sebesar 1,67. FedXGBllr, GBM, dan FFD berada pada kisaran 3,00–3,33, LR memperoleh 4,33, sedangkan SVM memperoleh 5,67. Hasil antar seed pada BAF juga lebih beragam pada kondisi Non-IID. AUPRC FT-Transformer tanpa SMOTE berkisar 0,160–0,175 pada IID, tetapi 0,132–0,172 pada Non-IID.

Perbedaan variasi tersebut dapat dijelaskan oleh dua penyebab berbeda, yaitu pembagian data tingkat pertama dan tingkat kedua sebagaimana pada Subbab 3.3.1. Mayoritas kondisi IID mewarisi karakteristik kondisi terpusat di mana performa besar dipengaruhi pembagian data tingkat pertama, yaitu pembagian training set, validation set, dan test set. Selanjutnya pada kondisi Non-IID, partisi Dirichlet menambahkan variabel baru, yaitu pembagian data tingkat kedua atau partisi data antar client. Kedua sumber tersebut terlihat pada AUPRC FFD per seed di PaySim dan BAF yang disajikan pada @tab-4-ffd-seed.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto),
    table.header([Dataset], [Seed], [Terpusat], [IID − Terpusat], [Non-IID − Terpusat]),
    table.cell(rowspan: 10)[PaySim],
    [42], [0,745], [+0,005], [−0,098],
    [2], [0,759], [+0,002], [−0,008],
    [3], [0,759], [+0,003], [+0,010],
    [123], [0,765], [+0,006], [+0,022],
    [1], [0,768], [+0,001], [+0,031],
    [4], [0,770], [+0,006], [+0,028],
    [5], [0,771], [+0,003], [+0,009],
    [6], [0,774], [+0,006], [−0,042],
    [7], [0,776], [+0,004], [−0,027],
    [2024], [0,776], [+0,006], [+0,008],
    table.cell(rowspan: 10)[BAF],
    [7], [0,151], [+0,002], [+0,004],
    [3], [0,153], [+0,002], [−0,001],
    [4], [0,155], [+0,001], [+0,002],
    [6], [0,157], [+0,002], [−0,001],
    [5], [0,159], [−0,001], [+0,005],
    [2024], [0,159], [0,000], [0,000],
    [123], [0,159], [0,000], [+0,003],
    [42], [0,159], [0,000], [−0,002],
    [1], [0,159], [+0,001], [+0,003],
    [2], [0,168], [0,000], [−0,020],
  ),
  caption: [AUPRC FFD per seed tanpa SMOTE pada PaySim dan BAF],
) <tab-4-ffd-seed>

Pada kondisi IID, AUPRC FFD hampir sama dengan AUPRC terpusat pada seed yang sama, dengan selisih tidak lebih dari 0,006. Seed 42 yang menghasilkan AUPRC terpusat terendah juga menghasilkan AUPRC IID terendah. Pada kondisi Non-IID, urutan tersebut tidak lagi terjaga. Seed 6 dan 7 yang tinggi pada kondisi terpusat turun 0,042 dan 0,027, sedangkan seed 1 dan 4 justru naik 0,031 dan 0,028. Pola yang sama terlihat pada BAF. Seed 2 menghasilkan AUPRC FFD terpusat tertinggi, yaitu 0,168, dan tidak berubah pada IID, tetapi turun 0,020 pada Non-IID sehingga menjadi AUPRC Non-IID terendah.

Dengan demikian, FT-Transformer merupakan model dengan rata-rata peringkat terbaik pada pelatihan federated, sedangkan GBM dan FedXGBllr menempati posisi berikutnya. Namun, peringkat tersebut bergantung pada dataset dan konfigurasi SMOTE. Selain itu, performa juga dipengaruhi oleh pembagian data tingkat pertama, yakni train-val-test split pada kondisi IID, serta pembagian data tingkat kedua, yakni partisi data client pada kondisi Non-IID.

=== Stabilitas Performa AUPRC antar Model

Rata-rata peringkat dapat menunjukkan performa suatu model namun belum dapat menunjukkan kemampuan model tersebut mempertahankan performanya atau dengan kata lain, dalam kondisi terburuknya, seberapa jauh selisih suatu model dengan model terbaik. Oleh karena itu, stabilitas performa suatu model diukur menggunakan persentase AUPRC-nya terhadap AUPRC model terbaik pada blok yang sama. Dengan ini berarti nilai 100% menunjukkan model terbaik pada blok tersebut.

// Persentase = 1 − regret per blok (block_scores.csv v2, seed_mean).

FedXGBllr merupakan satu-satunya model federated yang tidak pernah berada di bawah 90% dari model terbaik. Pada 11 blok federated, nilai terendahnya sebesar 90,3% pada BAF IID tanpa SMOTE. Sebaliknya, model lain berada di bawah 90% pada dua hingga delapan blok. GBM berada di urutan berikutnya dengan nilai terendah 80,6%, kemudian FT-Transformer dan FFD dengan 77,8% dan 76,2%. Adapun LR dan SVM hanya mencapai 63,8% dan 58,7% pada kondisi terburuknya. Hasil ini menunjukkan bahwa model dengan rata-rata peringkat terbaik (FT-Transformer) tidak selalu sama dengan model yang paling stabil (FedXGBllr). Secara rata-rata, FedXGBllr dan GBM juga memperoleh persentase tertinggi, yaitu 96,6% dan 95,9%, sedangkan FT-Transformer memperoleh 93,9%. Persentase setiap model pada 11 blok federated disajikan pada @fig-4-stabilitas.

#figure(
  image("resources/fig-4-stabilitas.png"),
  caption: [Persentase AUPRC terhadap model terbaik pada setiap blok federated],
) <fig-4-stabilitas>

Pada PaySim, pemisahan antara model berbasis tree, model deep learning, dan model parametrik terlihat paling jelas. GBM dan FedXGBllr tidak pernah berada di bawah 99% dari model terbaik, dengan nilai terendah 99,9% untuk keduanya. FT-Transformer dan FFD turun hingga 77,8% dan 76,2%, keduanya pada PaySim Non-IID tanpa SMOTE. LR dan SVM turun lebih jauh hingga 63,8% dan 58,7%, dan keduanya berada di bawah 90% pada keempat blok PaySim. Pemisahan ini menunjukkan karakteristik dataset PaySim terhadap masing-masing kelompok model yang akan dibahas pada Subbab 4.1.3.

Pada ULB dan BAF, selisih antar model lebih kecil, tetapi polanya berbeda. Pada ULB, seluruh model bertahan di atas 87% dari model terbaik, dan nilai terendah justru dimiliki GBM sebesar 87,2% pada ULB IID tanpa SMOTE. Pada BAF, SVM turun hingga 68,6%, sedangkan model lainnya berada pada kisaran 78,8–90,3%.

Selain itu, SMOTE dapat membuat performa model federated kurang stabil karena pada beberapa sel AUPRC turun drastis setelah SMOTE. Berbeda dengan @fig-4-stabilitas yang menggunakan rata-rata sepuluh seed, @fig-4-smote-stabilitas menunjukkan persentase AUPRC terhadap model terbaik pada setiap seed untuk 10 blok (kecuali BAF IID) yang berpasangan tanpa SMOTE dan dengan SMOTE. Setelah SMOTE diterapkan, persentase terendah FFD dan FT-Transformer turun dari 64,9% dan 48,0% menjadi 28,2% dan 30,0%, keduanya pada BAF Non-IID seed 42. Kelima persentase di bawah 40% seluruhnya merupakan FFD dan FT-Transformer pada BAF Non-IID dengan SMOTE, yaitu pada seed 2, 3, dan 42, dan kedua model tersebut sama-sama menggunakan accuracy-weighted FedAvg. Adapun persentase rendah tanpa SMOTE pada FT-Transformer dan SVM, yaitu 48,0% dan 43,2%, terjadi pada PaySim Non-IID seed 7 dan 6. Dengan kata lain, SMOTE dapat menyebabkan penurunan drastis pada model dan kondisi tertentu, yang akan dibahas lebih lanjut pada Subbab 4.2.

#figure(
  image("resources/fig-4-smote-stabilitas.png"),
  caption: [Persentase AUPRC terhadap model terbaik pada setiap seed tanpa SMOTE dan dengan SMOTE],
) <fig-4-smote-stabilitas>

// Persentase = AUPRC model / AUPRC tertinggi di antara enam model federated pada dataset, partisi, kondisi SMOTE, dan seed yang sama (metrics_long.csv v2); 5 blok berpasangan × 10 seed = 50 titik per model dan kondisi SMOTE.

Maka dari itu, stabilitas performa tidak selalu sama dengan rata-rata peringkat. FedXGBllr dengan tree ensemble aggregation merupakan model paling stabil, di mana pada kondisi terburuknya tidak mengalami penurunan performa drastis seperti model lain. Sementara itu, FT-Transformer dengan performa terbaik secara rata-rata dapat mengalami penurunan drastis pada kondisi tertentu.

=== Karakteristik Model pada Dataset

Perbedaan peringkat dan stabilitas antar dataset berkaitan dengan persebaran kasus fraud di masing-masing dataset. Persebaran tersebut divisualisasikan dengan t-SNE dan pengelompokan kasus fraud mudah dan sulit ditentukan dari nilai instance hardness yang diukur dari skor out-of-fold model diagnostik. @fig-4-ih menunjukkan instance hardness kasus fraud pada ketiga dataset beserta persentase kasus fraud yang terdeteksi pada FPR 1%. Dengan model diagnostik XGBoost, 88,5% kasus fraud PaySim dan 74,4% kasus fraud ULB memiliki instance hardness di bawah 0,1. Sebaliknya, 67,6% kasus fraud BAF memiliki instance hardness di atas 0,9. Persentase kasus fraud yang terdeteksi pada FPR 1% menunjukkan urutan kesulitan yang sama. XGBoost mendeteksi 99,8% kasus fraud PaySim dan 89,6% kasus fraud ULB, tetapi hanya 25,7% kasus fraud BAF. Model diagnostik LR juga mendeteksi kasus fraud BAF paling sedikit, yaitu 22,7%, dibandingkan 81,8% pada PaySim dan 87,2% pada ULB.

#figure(
  image("resources/fig-4-ih.png"),
  caption: [Instance hardness dan deteksi kasus fraud pada FPR 1% per dataset],
) <fig-4-ih>

// Instance hardness = 1 − skor out-of-fold (analysis/10seeds/cache/{paysim,ulb,baf}_oof_{lr,xgb}.npy; BAF dari analysis/10seeds/28_baf_oof_multi.py). FPR 1% = skor di atas kuantil 0,99 transaksi sah. Dihitung ulang dan diperiksa oleh analysis/figures/fig_4_ih.py.


Pada PaySim, kasus fraud membentuk beberapa cluster yang terpisah dari transaksi sah, sebagaimana pada @fig-4-paysim-tsne. Dari 8.213 kasus fraud, 3.029 kasus sulit bagi model parametrik, tetapi hanya 185 kasus yang sulit bagi model berbasis tree. Kasus yang sulit bagi model parametrik tidak tersebar acak melainkan masih berada pada cluster kasus yang mudah. Hal ini mengindikasikan bahwa satu cluster fraud sulit dipisahkan oleh model parametrik, tetapi masih dapat dipisahkan oleh model berbasis tree. Pola tersebut konsisten dengan AUPRC GBM dan FedXGBllr yang berada di atas 0,99 pada seluruh eksekusi federated, sedangkan rata-rata AUPRC LR hanya berkisar 0,64–0,68.

#figure(
  image("resources/fig-4-paysim-tsne.png"),
  caption: [Sebaran t-SNE kasus fraud PaySim pada test set beberapa seed],
) <fig-4-paysim-tsne>

Persebaran data tersebut menyebabkan PaySim terbantu oleh SMOTE. Interpolasi antara dua kasus fraud yang bertetangga cenderung menghasilkan sampel sintetis di dalam cluster fraud yang sama. Karena kasus yang sulit bagi model parametrik berada di dalam cluster tersebut, sampel sintetis juga memperbanyak sampel di wilayah yang sulit itu. Pengaruhnya terhadap performa dibahas pada Subbab 4.2.

Pada ULB, kasus fraud terbagi menjadi dua kelompok yang berbeda karakter, sebagaimana terlihat pada @fig-4-ulb-tsne. Sebanyak 420 dari 492 kasus fraud termasuk kasus mudah yang berkumpul pada satu wilayah padat. Adapun 72 kasus sisanya merupakan kasus sulit yang tersebar di antara transaksi sah. Karena test set ULB hanya memuat 74 kasus fraud, jumlah kasus sulit yang masuk test set sangat menentukan AUPRC. Jumlah tersebut berkisar 8–15 kasus antar seed.

#figure(
  image("resources/fig-4-ulb-tsne.png"),
  caption: [Sebaran t-SNE kasus fraud sulit ULB pada test set beberapa seed],
) <fig-4-ulb-tsne>

Perbedaan jumlah kasus sulit tersebut sejalan dengan pengaruh pembagian data tingkat pertama yang dibahas pada Subbab 4.1.1. Test set seed 7 dan 2024 memuat 15 dan 14 kasus sulit, dan pada kedua seed tersebut AUPRC model diagnostik XGBoost hanya 0,806 dan 0,812. Sebaliknya, test set seed 2 dan 3 memuat 8 dan 9 kasus sulit dengan AUPRC model diagnostik 0,898 dan 0,906. Pola yang sama terlihat pada model penelitian, sebagaimana terlihat pada @fig-4-ulb-testdraw. Pada pelatihan terpusat tanpa SMOTE, LR, GBM, FFD, dan XGBoost terpusat memperoleh AUPRC terendah pada seed 7 dan 2024. Adapun SVM memperoleh AUPRC terendah pada seed 2024 dan 123, sedangkan FT-Transformer tidak mengikuti pola ini.

#figure(
  image("resources/fig-4-ulb-testdraw.png"),
  caption: [Hubungan tingkat kesulitan test set dan AUPRC terpusat tanpa SMOTE pada ULB],
) <fig-4-ulb-testdraw>

Berbeda dengan kedua dataset lainnya, BAF yang merupakan dataset tersulit di antara dataset lainnya tidak memiliki cluster fraud yang terpisah dari transaksi sah. Pada @fig-4-baf-tsne, kasus fraud BAF tersebar dan selalu bercampur dengan transaksi sah. Kasus fraud yang mudah hanya berkumpul pada sebagian cluster. Oleh karena itu, test set antar seed hanya berbeda pada jumlah kasus mudah yang dimuatnya, yaitu 402 kasus pada seed 7 hingga 436 kasus pada seed 2 dari 1.654–1.655 kasus fraud pada setiap test set. Perbedaan kecil tersebut sejalan dengan AUPRC model diagnostik yang hanya berkisar 0,162–0,171.

#figure(
  image("resources/fig-4-baf-tsne.png"),
  caption: [Sebaran t-SNE kasus fraud mudah dan sulit BAF pada test set seed 2, 3, dan 7],
) <fig-4-baf-tsne>

Kesulitan BAF juga terlihat dari tipologi sampel minoritas menurut #cite(<napierala2016types>, form: "prose"). Hanya 0,3% kasus fraud BAF tergolong safe, yaitu memiliki empat atau lima tetangga fraud di antara lima tetangga terdekatnya. Sebaliknya, 93,1% tergolong rare atau outlier, dan 73,8% kasus fraud BAF bahkan tidak memiliki satu pun tetangga fraud. Sebagai pembanding, proporsi safe mencapai 71,5% pada ULB dan 57,6% pada PaySim, sebagaimana disajikan pada @fig-typology dan @tab-typology. Dengan demikian, kasus fraud BAF tidak membentuk pola lokal yang padat meskipun jumlahnya paling banyak di antara ketiga dataset @weiss2004rarity.

#figure(
  image("resources/fig-4-2-minority-typology.png"),
  caption: [Distribusi tipe sampel minoritas (k = 5 tetangga terdekat) per dataset],
) <fig-typology>

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    table.header([Dataset], [dim], [safe], [borderline], [rare],
      [outlier], [rare+outlier]),
    [ULB], [30], [71,5%], [9,9%], [2,3%], [16,3%], [*18,6%*],
    [BAF], [55], [0,3%], [6,6%], [19,3%], [73,8%], [*93,1%*],
    [PaySim], [13], [57,6%], [10,7%], [7,8%], [24,0%], [*31,8%*],
  ),
  caption: [Tipologi sampel minoritas],
) <tab-typology>

Berdasarkan sebaran tersebut, ketiga dataset menguji kemampuan model yang berbeda. PaySim menguji kemampuan memisahkan cluster fraud yang tidak dapat dipisahkan secara linear, sehingga model berbasis tree lebih unggul. ULB menguji kemampuan mengenali sedikit kasus fraud yang tersebar, sehingga hasilnya sangat bergantung pada test set. Adapun BAF menguji kemampuan mengurutkan risiko ketika fraud dan transaksi sah bercampur. Pada BAF, AUPRC federated terbaik hanya mencapai 0,167 atau sekitar 15 kali batas bawahnya, yaitu oleh FT-Transformer pada kondisi IID tanpa SMOTE. Sebagai pembanding, AUPRC federated terbaik pada ULB dan PaySim mencapai sekitar 475 dan 773 kali batas bawahnya.

// Rata-rata sepuluh seed per blok (block_scores.csv v2): BAF FT-Transformer IID tanpa SMOTE 0,1670 / 0,01103 ≈ 15;
// ULB FT-Transformer IID SMOTE 0,8213 / 0,00173 ≈ 475; PaySim GBM Non-IID SMOTE 0,9969 / 0,00129 ≈ 773.

Rendahnya AUPRC pada BAF tidak berarti model tidak mampu mendeteksi fraud. Pada FPR 5%, FT-Transformer IID tanpa SMOTE memperoleh Recall\@5%FPR 0,549 pada BAF, dibandingkan 0,907 pada ULB. Selisih tersebut sekitar 1,7 kali, jauh lebih kecil daripada selisih AUPRC kedua dataset yang mencapai sekitar 4,7 kali, yaitu 0,167 dan 0,790. Perbedaan ini terjadi karena batas bawah AUPRC bergantung pada rasio fraud, sedangkan Recall\@5%FPR hanya membandingkan skor kasus fraud dengan skor transaksi sah. Secara keseluruhan, rata-rata Recall\@5%FPR model federated tanpa SMOTE pada BAF berkisar 0,45–0,55.

Hasil tersebut berada pada kisaran yang sama dengan penelitian lain pada BAF. #cite(<dong2026fcorr>, form: "prose") memperoleh AUPRC 0,1607 dengan FT-Transformer terpusat, sedangkan FT-Transformer IID tanpa SMOTE pada penelitian ini memperoleh 0,167. Selain itu, FT-Transformer terpusat pada penelitian ini juga hanya memperoleh AUPRC 0,168. Dengan demikian, rendahnya performa pada BAF lebih disebabkan oleh karakteristik dataset daripada oleh pelatihan federated.

// Rata-rata sepuluh seed (metrics_long.csv v2, test_recall_at_fpr / test_auprc): FT-Transformer IID tanpa SMOTE BAF 0,5487 / 0,1670, ULB 0,9068 / 0,7904 (0,9068/0,5487 ≈ 1,65; 0,7904/0,1670 ≈ 4,73);
// FT-Transformer terpusat BAF AUPRC 0,1680. Rentang federated tanpa SMOTE BAF: SVM IID 0,4465 – FT-Transformer IID 0,5487.
// Dong & Quan (arXiv 2604.26188v1) Tabel 2, baris Test: FT-Transformer AUPRC 0,1607; BAF Base; pembagian data dan jumlah eksekusi tidak dijelaskan (diperiksa 2026-12-16).

== Pengaruh Heterogenitas Distribusi Data dan Penanganan Class Imbalance

=== Pengaruh Heterogenitas Distribusi Data tanpa SMOTE

Pada kondisi IID, performa model federated cenderung mengikuti pembagian data tingkat pertama dan bukan partisi client. Sebagaimana terlihat pada @tab-4-ffd-seed, AUPRC IID mengikuti AUPRC terpusat dari seed yang sama. Pada ULB, AUPRC IID LR dan FFD juga tidak pernah berbeda lebih dari 0,018 dari AUPRC terpusat pada seed yang sama. Secara rata-rata, AUPRC IID LR dan FFD berbeda kurang dari 2% dari AUPRC terpusat pada ketiga dataset, sebagaimana disajikan pada @fig-4-iid-terpusat.

#figure(
  image("resources/fig-4-iid-terpusat.png"),
  caption: [Perubahan rata-rata AUPRC sepuluh seed pada kondisi IID terhadap pelatihan terpusat tanpa SMOTE],
) <fig-4-iid-terpusat>

// (rata-rata IID / rata-rata terpusat − 1), metrics_long.csv v2; FedXGBllr dibandingkan dengan XGBoost terpusat (tanpa tanda pada gambar, instruksi penulis 2026-12-16). Dibuat dan diperiksa oleh analysis/figures/fig_4_partisi_change.py.

Namun, GBM dan FedXGBllr memperbesar dampak train-test split yang sulit pada ULB. Pada seed 7 dan 2024, yaitu dua seed dengan kasus sulit terbanyak, AUPRC IID GBM lebih rendah 0,153 dan 0,147 daripada GBM terpusat. Pada kedua seed yang sama, FedXGBllr lebih rendah 0,153 dan 0,148 daripada XGBoost terpusat. Sebaliknya, pada seed 2 selisih GBM hanya 0,001. Hasil ini dapat dijelaskan oleh cara kedua model memanfaatkan data. LR dan FFD merata-ratakan parameter seluruh client sehingga hasilnya mendekati pelatihan terpusat. Adapun GBM memilih satu model client yang dilatih dari seperlima data, dan FedXGBllr menggabungkan tree ensemble yang masing-masing dilatih dari seperlima data. Mekanisme yang sama juga terlihat pada BAF, di mana AUPRC IID GBM lebih rendah daripada GBM terpusat dan FedXGBllr lebih rendah daripada XGBoost terpusat. Adapun selisih besar pada FT-Transformer PaySim dan SVM BAF disebabkan oleh ketidakstabilan training dan pemilihan model dari epoch atau putaran terakhir, serta pada SVM juga oleh perbedaan prosedur optimasi dengan SVM terpusat.
// FT-Transformer PaySim terpusat: seed 2 dan 123 jatuh pada epoch terakhir (validation 0,854 → 0,549 dan 0,845 → 0,583; test 0,541 dan 0,568); tanpa keduanya IID vs terpusat +1,9% (analysis/10seeds/README.md).
// SVM BAF IID: AUPRC validation tertinggi pada putaran 1 di 10/10 seed, rata-rata 0,125 → 0,115 pada putaran 20 (v2/results/svm B_main, B_grid seed 42); pada putaran terbaik pun masih sekitar 12% di bawah LinearSVC terpusat (REPORT.md: last − best −0,0082).

// Selisih dari metrics_long.csv v2 (ULB, tanpa SMOTE, IID − terpusat). Satu pohon: analysis/10seeds/16_ulb_gbm_iid_clients.py
// (k* = 1 pada 10 dari 10 client terpilih; gate cocok dengan run.log). Penjelasan "seperlima data" masih tafsiran ("dapat dijelaskan oleh");
// untuk FedXGBllr didukung refit 17_ulb_fedxgbllr_trees.py (median: pooled 0,806, jumlah lima ensemble 0,749).

Pada kondisi Non-IID, performa dipengaruhi pembagian data tingkat pertama dan juga tingkat kedua, yakni partisi client. Untuk mengukur partisi, penelitian ini menggunakan fraud weight sebagaimana dirumuskan pada @eq-3-fraud-weight. Fraud weight mengukur seberapa besar pengaruh data fraud dalam proses agregasi model global dan pada partisi IID dengan lima client yang sama besar, nilainya 0,20. Nilai di bawah 0,20 berarti sebagian besar fraud berada pada client kecil sehingga hanya memperoleh bobot kecil dalam agregasi yang berpotensi menyebabkan model global kurang terekspos pada data fraud.

Partisi dengan fraud weight rendah secara konsisten menurunkan performa FFD. Lima seed memiliki fraud weight di bawah 0,10, yaitu seed 42, 6, dan 7 pada PaySim serta seed 2 dan 3 pada BAF. Pada seed 2 BAF, misalnya, 92% fraud training berada pada beberapa client kecil yang bersama-sama hanya memuat 3,1% data. Pada kelima seed tersebut, FFD selalu berada pada tiga peringkat terbawah dari sepuluh seed dan pada PaySim, tiga seed dengan fraud weight terendah bahkan merupakan tiga seed dengan AUPRC Non-IID FFD terendah, sebagaimana disajikan pada @fig-4-fraud-weight.

#figure(
  image("resources/fig-4-fraud-weight.png"),
  caption: [Fraud weight partisi Non-IID dan peringkat AUPRC Non-IID tanpa SMOTE setiap seed],
) <fig-4-fraud-weight>

// Satu titik = satu dataset dan seed; peringkat di antara sepuluh seed dataset yang sama (1 = AUPRC tertinggi). Fraud weight dihitung ulang dari partitions.csv v2.
// Menggantikan Tabel <tab-4-fraud-weight> (2026-12-16, instruksi penulis). Dibuat dan diperiksa oleh analysis/figures/fig_4_fraud_weight.py.

Mekanisme ini paling jelas pada FFD dengan accuracy-weighted FedAvg. Pada PaySim seed 42, satu client yang memuat 49% data tetapi hanya dua kasus fraud memperoleh 74% bobot agregasi FFD. Client tersebut memperoleh AUPRC lokal 0,83 karena AUPRC lokal dihitung pada training set lokalnya sendiri, sehingga dua kasus fraud yang telah dihafal tampak terdeteksi dengan baik. Pada seed ini pula FFD mengalami penurunan AUPRC terbesar dari IID ke Non-IID, yaitu 13,7% (dari 0,750 menjadi 0,647). Namun, hubungan dengan fraud weight tidak berlaku sama pada seluruh model dan dataset. LR dengan FedAvg tidak menunjukkan pola tersebut. Pada PaySim seed 6 dan 7, LR justru memperoleh AUPRC Non-IID yang sangat baik.

// FT-Transformer PaySim seed 7 (0,478) juga dipengaruhi ketidakstabilan putaran terakhir FT-Transformer (analysis/10seeds/README.md);
// penurunan 45,9% tidak dikutip sebagai efek partisi.

GBM, yang memilih model client menggunakan validation set terpusat, tidak menunjukkan pola tersebut. Pada BAF seed 2, AUPRC GBM justru meningkat 2,8% dari IID ke Non-IID. FedXGBllr berada di antara FFD dan GBM. Pada BAF seed 2, AUPRC FedXGBllr turun 13,4% dari IID ke Non-IID, sedangkan pada PaySim perubahannya tidak melebihi 0,3% pada seluruh seed.

Kondisi Non-IID tidak selalu menurunkan performa dibandingkan kondisi IID, sebagaimana terlihat pada @fig-4-iid-noniid. Pada ULB, rata-rata AUPRC sepuluh seed GBM meningkat 10,4% dari IID ke Non-IID, dan AUPRC GBM maupun FFD tidak pernah lebih rendah pada Non-IID di seluruh seed. Pada BAF, rata-rata AUPRC GBM dan SVM juga meningkat sebesar 14,3% dan 10,5%. Kenaikan GBM pada BAF terjadi karena pada kondisi Non-IID terdapat client yang memegang sebagian besar fraud dan model client tersebut yang terpilih. Sebaliknya, FT-Transformer pada PaySim turun 10,2% pada Non-IID.

#figure(
  image("resources/fig-4-iid-noniid.png"),
  caption: [Perubahan rata-rata AUPRC sepuluh seed pada kondisi Non-IID terhadap kondisi IID tanpa SMOTE],
) <fig-4-iid-noniid>

// (rata-rata Non-IID / rata-rata IID − 1), metrics_long.csv v2. Dibuat dan diperiksa oleh analysis/figures/fig_4_partisi_change.py.

Dengan demikian, heterogenitas distribusi data menurunkan performa terutama ketika partisi menyebabkan adanya client kecil yang memegang sebagian besar fraud seluruh data, dan penurunan tersebut paling konsisten pada FFD dengan accuracy-weighted FedAvg. Arah pengaruhnya tetap bergantung pada model, paradigma agregasi, dan dataset.

=== Pengaruh Penanganan Class Imbalance dengan SMOTE

Pada kondisi Non-IID, SMOTE lokal menurunkan performa secara drastis ketika satu client besar hanya memiliki sedikit fraud asli. Ukuran yang digunakan adalah multiplier sintesis, yaitu angka yang menunjukkan berapa kali lipat jumlah sampel fraud sintetis yang dibuat SMOTE dibandingkan jumlah sampel fraud asli di sebuah client. Pada BAF, FFD dan FT-Transformer hanya kehilangan performa besar pada tiga seed, yaitu seed 42, 2, dan 3. Ketiga seed tersebut merupakan satu-satunya seed dengan multiplier sintesis terbesar sekitar 50 kali atau lebih, yaitu 185, 53, dan 50 kali. Pada ketujuh seed lainnya, multiplier terbesar paling tinggi 15 kali, dan perubahan AUPRC FFD akibat SMOTE berkisar −8,2% hingga −2,9%. Pembagian data, fraud, dan bobot FFD setiap client pada lima seed dengan multiplier terbesar, beserta perubahan AUPRC setiap model akibat SMOTE, disajikan pada @fig-4-baf-partisi-smote.

#figure(
  image("resources/fig-4-baf-partisi-smote.png"),
  caption: [Partisi client dan perubahan AUPRC akibat SMOTE pada BAF Non-IID],
) <fig-4-baf-partisi-smote>

// Menggantikan Tabel <tab-4-amp-baf> (2026-12-16, instruksi penulis). Bobot dan AUPRC lokal = putaran terakhir FFD dengan SMOTE (client_weights.csv v2). Seed 3: AUPRC lokal 0,945, dibulatkan ke atas.
// Lima seed lain (5, 2024, 7, 6, 123): multiplier ≤ 5,8; bobot client teratas 0,29–0,67 dengan AUPRC lokal 0,06–0,31.

Penurunan tersebut mengikuti mekanisme yang sama pada ketiga seed. Client dengan multiplier besar membentuk sampel sintetis dari sedikit fraud asli, sehingga hampir seluruh fraud pada client tersebut merupakan hasil SMOTE dari titik yang sama. Model lokal kemudian memperoleh AUPRC lokal 0,95–1,00. Accuracy-weighted FedAvg membaca skor tersebut sebagai tanda client dengan akurasi tinggi sehingga memberikan 84–90% bobot agregasi FFD.

Besar penurunan pada ketiga seed tersebut sejalan dengan paradigma agregasi setiap model. GBM tidak berubah pada seluruh sepuluh seed karena client yang terpilih selalu tidak memperoleh SMOTE. FedXGBllr turun paling besar 19,8% pada seed 2. LR dengan FedAvg turun 30,5% pada seed 42, yang dapat dijelaskan oleh client dengan multiplier 185 kali yang memegang 56% data. Adapun FFD dan FT-Transformer turun hingga 70,9% dan 70,7%.

Multiplier yang besar tidak selalu menghasilkan penurunan pada dataset lain, sebagaimana terlihat pada @fig-4-paysim-partisi-smote dan @fig-4-ulb-partisi-smote. Pada PaySim seed 6 dan 7, multiplier terbesar mencapai 232 dan 2.866 kali, tetapi AUPRC FFD tidak mengalami penurunan berarti. Pada seed 7, client dengan 9 fraud asli dan 25.790 sampel sintetis memegang 58% data dan memperoleh 53% bobot FFD, sehingga bobotnya hampir sama dengan proporsi datanya. Pada seed tersebut, SMOTE hanya kehilangan manfaatnya.

#figure(
  image("resources/fig-4-paysim-partisi-smote.png"),
  caption: [Partisi client dan perubahan AUPRC akibat SMOTE pada PaySim Non-IID],
) <fig-4-paysim-partisi-smote>

Pada ULB, FFD seed 2 justru menghasilkan AUPRC tertinggi kedua dengan SMOTE, yaitu 0,864, meskipun multiplier terbesarnya mencapai 78 kali. Client dengan 10 fraud asli dan 775 sampel sintetis memegang 39% data, tetapi hanya memperoleh 38% bobot FFD dengan AUPRC lokal 0,79. Perbedaan ULB dengan BAF dapat dijelaskan oleh AUPRC lokal client lain. Pada ULB, client dengan bobot FFD terbesar memperoleh AUPRC lokal 0,79–0,97 pada seluruh seed sehingga tidak ada client yang tampak jauh lebih baik daripada client lainnya. Bobot accuracy-weighted FedAvg dengan demikian tetap mendekati proporsi data setiap client. Sebaliknya, pada tujuh seed BAF tanpa penurunan besar, AUPRC lokal client dengan bobot terbesar hanya 0,06–0,36 sehingga client dengan AUPRC lokal mendekati 1,00 dapat mengambil hampir seluruh bobot.

#figure(
  image("resources/fig-4-ulb-partisi-smote.png"),
  caption: [Partisi client dan perubahan AUPRC akibat SMOTE pada ULB Non-IID],
) <fig-4-ulb-partisi-smote>

// Tafsiran ini mengikuti rumus bobot n_k × AUPRC_k yang dinormalisasi; konsisten dengan data, belum diuji intervensi.
// Catatan: pada ULB seed 2, LR (FedAvg) turun 14,3% (0,789 → 0,676) setelah SMOTE, sedangkan FFD tidak. Belum ada penjelasan; jangan ditulis sebagai temuan.

Pada kondisi IID, SMOTE tidak menghasilkan client yang kekurangan fraud karena setiap client menerima proporsi fraud yang hampir sama. Multiplier sintesis pada IID hanya berkisar 3,4–7,3 kali pada PaySim dan ULB, sedangkan BAF IID tidak menerima SMOTE. Oleh karena itu, pengaruh SMOTE pada kondisi IID lebih ditentukan oleh karakteristik dataset, sebagaimana dibahas pada Subbab 4.2.3.

Maka dari itu, dampak SMOTE pada kondisi Non-IID dipengaruhi oleh interaksi tiga faktor. Pertama, client besar hanya memiliki sedikit fraud asli. Kedua, SMOTE menghasilkan multiplier sintesis yang besar pada client tersebut. Ketiga, paradigma agregasi memberi bobot berdasarkan skor lokal client. Penurunan drastis terjadi pada tiga dari sepuluh seed BAF, yaitu ketika ketiga faktor tersebut terpenuhi bersamaan.

=== Karakteristik Model terhadap SMOTE

Pengaruh SMOTE pada setiap dataset diringkas pada @tab-4-smote-uji. Setiap sel merupakan satu model federated pada satu kondisi partisi, yaitu IID atau Non-IID. Pada pelatihan federated, manfaat SMOTE berbeda menurut dataset. PaySim memperoleh manfaat terbesar, ULB memperoleh manfaat yang lebih kecil, sedangkan BAF cenderung dirugikan. Perubahan rata-rata AUPRC sepuluh seed akibat SMOTE setiap model disajikan pada @fig-4-smote-mean.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto),
    table.header([Dataset], [Membantu], [Merugikan], [Tidak signifikan], [Jumlah sel]),
    [PaySim], [10], [0], [2 (GBM dan FedXGBllr Non-IID)], [12],
    [ULB], [5 (GBM ×2, FedXGBllr ×2, FT-Transformer IID)], [0], [7 (seluruh sel LR, SVM, dan FFD, FT-Transformer Non-IID)], [12],
    [BAF], [0], [2 (FFD, FedXGBllr)], [4 (LR, SVM, GBM, FT-Transformer)], [6],
  ),
  caption: [Pengaruh SMOTE pada model federated per dataset],
) <tab-4-smote-uji>

// Sumber dan pemeriksaan: analysis/smote_wilcoxon.py (metrics_long.csv v2; Wilcoxon dua arah, tanpa koreksi perbandingan ganda —
// dengan n = 10, p terkecil 0,002 dan koreksi Holm atas 30 sel menghapus seluruh sel). Hanya federated (instruksi penulis 2026-12-16); dengan terpusat: PaySim 14/1/3, ULB 7/0/11.
// Kriteria (dihapus dari teks oleh penulis 2026-12-16): membantu/merugikan = Wilcoxon signed-rank dua arah p < 0,05 atas sepuluh pasang seed; selain itu tidak signifikan. BAF hanya enam sel (BAF IID tanpa SMOTE).

#figure(
  image("resources/fig-4-smote-mean.png"),
  caption: [Perubahan rata-rata AUPRC sepuluh seed akibat SMOTE pada pelatihan federated],
) <fig-4-smote-mean>

// Menggantikan Tabel <tab-4-smote-dataset> (2026-12-16, instruksi penulis); dibuat dan diperiksa oleh analysis/figures/fig_4_smote_mean.py. Rata-rata, bukan median, sejak 2026-12-16 (instruksi penulis), seperti <fig-4-iid-noniid>. Median yang dikutip sebelumnya: PaySim IID FFD 10,1%, LR 5,6%; ULB IID LR +0,1%, SVM −1,6%, GBM 14,6%; BAF Non-IID FFD −6,3%, FT-Transformer −2,3%, FedXGBllr −3,2%, LR −0,6%, SVM +0,8%.
// GBM BAF Non-IID: AUPRC identik pada kesepuluh seed (0 naik, 0 turun). GBM dan FedXGBllr PaySim berada pada AUPRC ≈ 0,996.

Perbedaan tersebut berkaitan dengan lokasi sampel sintetis di antara transaksi sah. Lokasi tersebut diukur dari proporsi transaksi sah di antara lima tetangga terdekat setiap sampel sintetis pada seed 42. Pada SMOTE terpusat, proporsinya sebesar 22% pada PaySim dan 17% pada ULB sehingga sampel sintetis kedua dataset berada di dalam cluster fraud. Pada client BAF Non-IID seed 42 yang menerima 3.892 sampel sintetis dari 21 fraud asli, proporsinya mencapai 79%. Lokasi tersebut divisualisasikan pada @fig-4-smote-tsne.

#figure(
  image("resources/fig-4-smote-tsne.png"),
  caption: [Lokasi sampel sintetis SMOTE terhadap fraud asli dan transaksi sah pada training set seed 42],
) <fig-4-smote-tsne>

// Proporsi tetangga sah untuk fraud asli: PaySim 26%, ULB 25%, BAF 93% (analysis/10seeds/cache/smote_knn.csv). Dihitung pada ruang fitur penuh, bukan pada t-SNE.

PaySim memperoleh manfaat terbesar, yang dapat dijelaskan oleh sampel sintetisnya yang mengisi cluster fraud yang sudah padat. Selain itu, sebagian kasus yang sulit bagi model parametrik berada di dalam cluster yang sama sehingga juga memperoleh sampel sintetis. Hal ini konsisten dengan peningkatan terbesar pada model yang belum mampu memisahkan cluster tersebut, misalnya FFD dengan rata-rata 9,9% dan LR dengan 5,7% pada IID. Sebaliknya, GBM dan FedXGBllr yang telah mencapai AUPRC sekitar 0,996 hampir tidak berubah.

ULB tetap memperoleh manfaat, tetapi lebih kecil daripada PaySim. Sampel sintetis ULB juga berada di dalam cluster fraud, dengan proporsi transaksi sah 17%. Namun, 72 kasus sulit ULB tersebar di antara transaksi sah sehingga sulit diraih oleh SMOTE. Akibatnya, SMOTE memperkuat wilayah yang sudah dapat dideteksi, tetapi hampir tidak membantu kasus sulit yang menentukan perbedaan AUPRC antar seed. Peningkatan terbesar justru terjadi pada GBM dengan rata-rata 16,0% pada IID.

// Dihapus penulis 2026-12-19: GBM tanpa SMOTE satu pohon, probabilitas jenuh 1,0; pemeriksaan l2_regularization 1,0 median 0,800 vs SMOTE 0,809.
// Pemeriksaan ulang: analysis/10seeds/16_ulb_gbm_iid_clients.py (cache/ulb_gbm_iid_clients.csv; median 62 baris test berprobabilitas 1,0 per client terpilih).
// "Sulit diraih oleh SMOTE" adalah tafsiran dari tipologi dan t-SNE; belum diukur langsung.
// Dihapus penulis 2026-12-16: rata-rata perubahan ULB IID −0,5% (LR) dan −0,6% (SVM); proporsi sah 22% (sintetis) vs 26% (fraud asli) PaySim; BAF SMOTE dipaksakan 5×/fraud 68%.

Pada BAF, SMOTE tidak memiliki cluster fraud untuk diisi. Karena 93,1% kasus fraud BAF tergolong rare atau outlier, SMOTE antara dua kasus fraud hampir selalu melewati wilayah transaksi sah. Akibatnya, sampel sintetis tersebar di antara transaksi sah dan tidak memberikan informasi tambahan untuk deteksi. Pada client dengan sangat sedikit fraud asli, sampel sintetis bahkan membentuk segmen garis yang menghubungkan titik yang sama, sebagaimana terlihat pada @fig-4-smote-tsne. Hal ini sejalan dengan rata-rata perubahan yang negatif pada FFD, FT-Transformer, FedXGBllr, LR, dan SVM di BAF Non-IID.

Dengan demikian, manfaat SMOTE pada Federated Learning lebih dahulu bergantung pada struktur kelas dataset, baru kemudian pada paradigma agregasi. SMOTE membantu ketika fraud membentuk cluster yang dapat diisi, seperti pada PaySim, dan kurang membantu ketika kasus sulitnya tersebar, seperti pada ULB. Ketika fraud bercampur dengan transaksi sah, seperti pada BAF, SMOTE cenderung merugikan. Kerugian tersebut diperbesar oleh partisi Non-IID dan paradigma agregasi yang mempercayai skor lokal client.

== Interpretabilitas Model <sec-hasil-rq3>

// §4.3 sepuluh seed: draf penulis 16 Des 2026 (outline v4). SVM = SVM v2 (metode tesis).
// Seluruh angka diperiksa oleh analysis/rq3_ten_seeds.py (tidak menulis apa pun); gambar oleh
// analysis/figures/fig_4_rq3_sepuluh_seed.py. Arah IID vs Non-IID: results/rq3_seed_direction/REPORT.md.
// Satu konfigurasi = satu model federated pada satu dataset, kondisi partisi, dan SMOTE; 66 per seed, 660 seluruhnya.

=== Konsistensi Interpretasi antar Model

Seluruh model menghasilkan interpretasi yang serupa antar client. Pada 66 konfigurasi federated di 10 seed, rata-rata korelasi peringkat berbobot nilai SHAP antar client sebesar 0,954 dengan nilai terendah 0,339. Dengan kata lain, client yang menjelaskan model global yang sama menggunakan background data masing-masing umumnya menyepakati urutan fitur yang penting. Pembobotan pada korelasi ini dilakukan agar perbedaan urutan pada fitur yang hampir tidak berpengaruh tidak banyak mengubah nilainya.

LR menghasilkan interpretasi yang paling seragam antar client. Rata-rata korelasi peringkat berbobotnya sebesar 0,980 dengan nilai terendah 0,896. Kemudian FFD, SVM, FT-Transformer, dan FedXGBllr memperoleh rata-rata 0,962, 0,955, 0,951, dan 0,947, sedangkan terakhir GBM dengan 0,928. Nilai terendah kelima model tersebut jauh lebih kecil daripada nilai terendah LR, yaitu antara 0,780 pada FFD dan 0,339 pada GBM. Rata-rata dan nilai terendah setiap model disajikan pada @tab-4-rq3-model, sedangkan sebaran seluruh konfigurasi disajikan pada @fig-4-rq3-model.

// Dengan SVM v2 dan rata-rata 10 seed, SVM berada di urutan ketiga (nilai terendah 0,715, BAF) dan GBM terakhir.
// Berdasarkan median, urutannya LR 0,989, SVM 0,979, GBM 0,973, FFD 0,971, FedXGBllr 0,964, FT-Transformer 0,961.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto),
    table.header([Model], [Korelasi berbobot rata-rata], [Korelasi berbobot terendah], [Indeks Kuncheva rata-rata]),
    [LR], [0,980], [0,896], [0,923],
    [SVM], [0,955], [0,715], [0,885],
    [GBM], [0,928], [0,339], [0,852],
    [FFD], [0,962], [0,780], [0,899],
    [FT-Transformer], [0,951], [0,695], [0,830],
    [FedXGBllr], [0,947], [0,628], [0,836],
  ),
  caption: [Kesamaan interpretasi antar client per model],
) <tab-4-rq3-model>

#figure(
  image("resources/fig-4-rq3-model.png"),
  caption: [Korelasi peringkat berbobot antar client per model],
) <fig-4-rq3-model>

Rata-rata GBM yang terendah terutama berasal dari ULB tanpa SMOTE. Pada konfigurasi tersebut, rata-rata korelasi GBM hanya 0,755 pada kondisi IID dan 0,863 pada kondisi Non-IID. Dengan SMOTE, rata-ratanya meningkat menjadi 0,962 dan 0,965. Hal ini sejalan dengan peningkatan AUPRC GBM akibat SMOTE pada Subbab 4.2.3.

// Tanpa 20 konfigurasi ULB tanpa SMOTE, rata-rata GBM sekitar 0,955. Pada konfigurasi tersebut nilai SHAP sama dengan nol pada
// rata-rata 64% (IID) dan 24% (Non-IID) fitur setiap client; dengan SMOTE 0% (dihapus dari teks oleh penulis 2026-12-16).
// Subbab 4.2.3: rata-rata perubahan AUPRC GBM ULB akibat SMOTE 16,0% (IID) dan 6,7% (Non-IID), @fig-4-smote-mean.

Pada PaySim, ULB, dan BAF, rata-rata korelasi peringkat berbobot sebesar 0,951, 0,961, dan 0,949. Kesamaan paling rendah terdapat pada BAF, terutama pada model SVM dan FT-Transformer dengan rata-rata 0,891 dan 0,909. Pada BAF, pengaruh model tersebar pada banyak fitur. Lima fitur terpenting hanya mencakup rata-rata 36,7% dari total nilai SHAP absolut, dibandingkan 56,6% pada ULB dan 83,6% pada PaySim.

// Pangsa lima fitur = jumlah lima rata-rata |SHAP| terbesar dibagi
// jumlah seluruhnya (kolom mean importance_per_client_seed.csv), rata-rata per konfigurasi. Di dalam BAF (180 konfigurasi), Spearman
// pangsa tersebut terhadap korelasi berbobot 0,47 dan terhadap Kuncheva 0,41. Lintas dataset hubungan ini tidak berlaku (PaySim paling
// terpusat tetapi kesamaannya tidak tertinggi). FFD di BAF paling tersebar (31,1%) namun kesamaannya 0,955; SVM 33,4%, FT 33,7%.

Kemudian indeks Kuncheva yang mengukur kesamaan lima fitur terpenting menunjukkan hasil yang serupa. Rata-rata indeks Kuncheva seluruh konfigurasi sebesar 0,871, lebih rendah daripada rata-rata korelasi peringkat berbobot. Urutan model berdasarkan indeks Kuncheva umumnya sama dengan urutan berdasarkan korelasi peringkat berbobot. LR memperoleh rata-rata tertinggi, yaitu 0,923. Kemudian FFD dan SVM dengan 0,899 dan 0,885, serta GBM dengan 0,852, sedangkan terakhir FedXGBllr dan FT-Transformer dengan 0,836 dan 0,830. Berbeda dengan korelasi peringkat berbobot, GBM tidak berada pada urutan terakhir. Perbedaan antar dataset juga lebih jelas pada indeks Kuncheva. BAF memperoleh rata-rata 0,826, dibandingkan 0,870 pada PaySim dan 0,905 pada ULB. Nilai terendah terdapat pada FT-Transformer di BAF dengan rata-rata 0,700.

Pada FFD, FT-Transformer, dan FedXGBllr yang menggunakan KernelSHAP, perbedaan antar client juga diperiksa terhadap noise floor sebagaimana dirancang pada Subbab 3.3.5. Rata-rata korelasi Spearman dua pengulangan pada client yang sama sebesar 0,997 pada FFD dan FT-Transformer, lebih tinggi daripada kesepakatan antar client sebesar 0,979 dan 0,961. Sebaliknya, noise floor FedXGBllr hanya 0,928, lebih rendah daripada kesepakatan antar client sebesar 0,941. Dengan uji perfect matching dan koreksi Benjamini–Hochberg, client berbeda secara signifikan pada 281 dari 330 konfigurasi, dan 33 dari 49 konfigurasi yang tidak signifikan berasal dari FedXGBllr. Dengan demikian, perbedaan antar client pada FFD dan FT-Transformer melampaui variasi estimator, sedangkan pada FedXGBllr sebagian perbedaan tersebut belum dapat dibedakan dari variasi KernelSHAP.

// Paragraf noise floor. Spearman = kolom floor_mean / between_mean shap_summary_v2.csv
// (110 konfigurasi per model, sepuluh seed); verdict clients_differ / noise_limited setelah BH. Dicek analysis/rq3_ten_seeds.py.

// Indeks Kuncheva = rata-rata 10 pasangan client (dan dua seed SHAP), evaluation/shap_stability.py kuncheva_index.
// Spearman Kuncheva vs korelasi berbobot atas 660 konfigurasi: 0,61. Dihapus penulis 2026-12-16: lima fitur sama pada seluruh client
// hanya 233 dari 660 konfigurasi; satu fitur berbeda menurunkan indeks menjadi 0,675/0,760/0,780 (PaySim/ULB/BAF).

// Dihapus penulis 2026-12-16: paragraf KernelSHAP (pengulangan dalam client 0,993 vs antar client 0,954; perbedaan terdeteksi
// pada 281 dari 330 konfigurasi KernelSHAP, 33 dari 49 sisanya FedXGBllr).

=== Pengaruh Heterogenitas Distribusi Data dan SMOTE terhadap Interpretasi

Kondisi Non-IID tidak selalu menurunkan kesamaan interpretasi antar client. Perbandingan dilakukan pada 30 pasangan konfigurasi IID dan Non-IID dengan model, dataset, dan konfigurasi SMOTE yang sama, menggunakan rata-rata sepuluh seed. Kesamaan pada kondisi Non-IID lebih rendah pada 20 dari 30 pasangan, tetapi rata-rata kesamaan kedua kondisi hampir sama, yaitu 0,955 pada IID dan 0,956 pada Non-IID. Perubahan kesamaan setiap model disajikan pada @fig-4-rq3-noniid untuk kondisi tanpa SMOTE dan @fig-4-rq3-noniid-smote untuk kondisi dengan SMOTE.

#figure(
  image("resources/fig-4-rq3-noniid.png"),
  caption: [Perubahan rata-rata korelasi peringkat berbobot sepuluh seed pada kondisi Non-IID terhadap kondisi IID tanpa SMOTE],
) <fig-4-rq3-noniid>

#figure(
  image("resources/fig-4-rq3-noniid-smote.png"),
  caption: [Perubahan rata-rata korelasi peringkat berbobot sepuluh seed pada kondisi Non-IID terhadap kondisi IID dengan SMOTE],
) <fig-4-rq3-noniid-smote>

// Seluruh angka §4.3.2 dihitung dari rata-rata sepuluh seed per pasangan (analysis/rq3_ten_seeds.py, SVM v2).
// Persen pada gambar = 100 × (rata-rata Non-IID / rata-rata IID − 1). BAB 3 menyebut uji Wilcoxon signed-rank satu arah untuk IID vs
// Non-IID; atas 30 pasangan rata-rata sepuluh seed nilai p = 0,070 (tidak signifikan). Kalimat uji ini dihapus penulis (2026-12-16).
// Versi lama per seed: seed 42 turun pada 23 dari 30 pasangan; rata-rata kesamaan Non-IID lebih rendah hanya pada seed 4 dan 42.

Sebagian besar perubahan tersebut kecil. Sebanyak 27 dari 30 pasangan berubah kurang dari 5%. Tiga perubahan yang lebih besar seluruhnya berupa peningkatan kesamaan pada kondisi Non-IID tanpa SMOTE, yaitu GBM pada ULB dan PaySim sebesar 14,4% dan 10,3% serta SVM pada BAF sebesar 9,9%. Peningkatan besar tersebut disebabkan oleh rendahnya kesamaan pada kondisi IID. Pada kondisi IID, GBM hanya memperoleh 0,755 pada ULB dan 0,853 pada PaySim, sedangkan SVM memperoleh 0,837 pada BAF, jauh di bawah rata-rata seluruh pasangan sebesar 0,955. Adapun penurunan terbesar terjadi pada FedXGBllr dan SVM di PaySim tanpa SMOTE, yaitu 4,8% dan 4,4%, keduanya masih di bawah 5%.

Perbedaan antar client yang menyebabkan penurunan kesamaan interpretasi lebih banyak ditentukan oleh sampel yang kebetulan terambil sebagai background dan oleh model global yang dijelaskan, bukan oleh kondisi Non-IID, kecuali pada kasus di mana terdapat client yang proporsi fraudnya besar sehingga background-nya didominasi fraud.

Client seperti ini jarang terbentuk, yaitu hanya 17 dari 150 client Non-IID pada sepuluh seed yang memiliki proporsi fraud di atas 5%. Sebagai contoh, satu client PaySim menerima 3.340 transaksi dengan 62,5% di antaranya fraud, dan satu client ULB hanya menerima 9 transaksi dengan 7 di antaranya fraud. Background kedua client tersebut sebagian besar berisi fraud. Partisi yang memuat kedua client tersebut menghasilkan penurunan kesamaan terbesar pada datasetnya, yaitu rata-rata 0,071 dan 0,076. Namun, pola ini tidak terlihat pada BAF. Client BAF dengan proporsi fraud hingga 97,0% tidak menurunkan kesamaan.

// Client PaySim = seed 42, client ULB = seed 4 (partitions.csv); penurunan = rata-rata IID − Non-IID atas 12 pasangan dataset
// tersebut pada seed itu (results/rq3_seed_direction/deltas.csv), terbesar pada datasetnya. Tanpa dataset tersebut, rata-rata
// kesamaan Non-IID seed 42 dan seed 4 tidak lebih rendah daripada IID (−0,002 dan −0,001). BAF: client 97,0% (seed 4) dan 80,5%
// (seed 2), penurunan −0,006 dan −0,020 (Non-IID lebih tinggi). Background = min(100, n) baris acak dari data training lokal.

Pengaruh ini berbeda dengan pengaruh Non-IID terhadap performa deteksi. Pada Subbab 4.2, kondisi Non-IID memengaruhi performa melalui bobot agregasi, yaitu ketika client yang memiliki fraud memperoleh bobot kecil atau ketika client dengan fraud sintetis memperoleh bobot besar. Kedua mekanisme tersebut bergantung pada sampel fraud. Adapun interpretasi setiap client dihitung terhadap background yang hampir seluruhnya berisi transaksi sah sehingga perbedaan jumlah fraud antar client tidak banyak tercermin pada urutan fitur, kecuali pada client ekstrem tersebut.

SMOTE juga tidak mengubah kesamaan interpretasi secara seragam. Secara rata-rata, kesamaan dengan SMOTE hanya 1,0% lebih tinggi daripada tanpa SMOTE, yaitu 0,959 dibandingkan 0,950, dan kesamaan meningkat pada 15 dari 30 pasangan konfigurasi. Perubahan rata-rata kesamaan akibat SMOTE setiap model disajikan pada @fig-4-rq3-smote.

#figure(
  image("resources/fig-4-rq3-smote.png"),
  caption: [Perubahan rata-rata korelasi peringkat berbobot sepuluh seed akibat SMOTE],
) <fig-4-rq3-smote>

// Paragraf SMOTE mengikuti @fig-4-rq3-smote (desain @fig-4-smote-mean).
// Pasangan SMOTE = konfigurasi yang sama (dataset, model, kondisi partisi) tanpa SMOTE dan dengan SMOTE, rata-rata sepuluh seed: 30
// pasangan (BAF hanya Non-IID). Persen = 100 × (rata-rata dengan SMOTE / rata-rata tanpa SMOTE − 1). Uji Wilcoxon untuk SMOTE tidak
// dijelaskan di BAB 3 sehingga tidak dilaporkan (dua arah: p = 0,84).

Sebanyak 25 dari 30 pasangan berubah kurang dari 5%. Peningkatan besar hanya terjadi pada GBM, yaitu 27,5% pada ULB IID, 13,9% pada PaySim IID, dan 11,8% pada ULB Non-IID. Ketiganya merupakan konfigurasi dengan kesamaan terendah tanpa SMOTE, yaitu 0,755, 0,853, dan 0,863, dan dengan SMOTE kesamaannya naik menjadi di atas 0,96. Penurunan terbesar terjadi pada FT-Transformer di BAF Non-IID sebesar 7,8% dan FedXGBllr di PaySim IID sebesar 5,8%. FT-Transformer juga turun pada kedua konfigurasi ULB, yaitu 3,5% pada IID dan 3,9% pada Non-IID. Pada BAF, selain FT-Transformer, hanya FFD yang turun lebih dari 1%, yaitu 2,4%.

Dengan demikian, kesamaan interpretasi antar client tidak berubah secara konsisten akibat kondisi Non-IID maupun SMOTE. Perubahan yang besar hanya muncul pada model atau partisi tertentu, yaitu GBM tanpa SMOTE dan client dengan proporsi fraud yang jauh di atas prevalensi.

=== Hubungan Konsistensi Interpretasi dan Performa Deteksi

Model dengan interpretasi paling seragam justru memiliki performa deteksi yang rendah. LR menghasilkan kesamaan antar client tertinggi, tetapi berada pada posisi 5 dengan rata-rata peringkat AUPRC 4,73 (@tab-4-mean-rank). SVM, yang berada pada posisi terakhir dengan 5,64, juga memperoleh kesamaan 0,955, lebih tinggi daripada FT-Transformer, FedXGBllr, dan GBM. Sebaliknya, FT-Transformer berada pada posisi 1 dengan rata-rata peringkat 2,09, tetapi kesamaan antar client-nya 0,951, lebih rendah daripada kedua model linear. Hubungan kesamaan interpretasi dan rata-rata peringkat setiap model disajikan pada @fig-4-rq3-rank.

// Berdasarkan rata-rata, SVM berada di urutan ketiga; berdasarkan median, LR dan SVM dua tertinggi.

#figure(
  image("resources/fig-4-rq3-rank.png"),
  caption: [Kesamaan interpretasi dan rata-rata peringkat AUPRC per model],
) <fig-4-rq3-rank>

Hasil ini menunjukkan bahwa konsistensi interpretasi dan performa deteksi merupakan dua karakteristik yang berbeda. Model linear hanya dapat menangkap hubungan yang sederhana sehingga lebih mudah menghasilkan urutan fitur yang sama pada setiap client. Namun, kesederhanaan yang sama juga membatasi kemampuannya mengenali fraud, terutama pada PaySim yang memisahkan model linear dari model lainnya pada Subbab 4.1.2.

Perbedaan kedua karakteristik tersebut juga terlihat di dalam satu model. Pada PaySim tanpa SMOTE seed 42, FedXGBllr mempertahankan AUPRC sekitar 0,996 pada kondisi IID maupun Non-IID. Namun, korelasi peringkat berbobot antar client-nya menurun dari 0,948 menjadi 0,880. Dengan demikian, kemampuan model mempertahankan performa deteksi tidak menjamin bahwa client akan menyepakati fitur yang dianggap penting.

// AUPRC seed 42: 0,9959 (IID) dan 0,9953 (Non-IID). Kalimat "8 dari 10 seed; rata-rata 0,962 dan 0,916; AUPRC selalu di atas 0,99" dihapus penulis (2026-12-16).

Kesamaan yang lebih tinggi juga belum tentu berarti penjelasan yang lebih baik atau dengan kata lain belum tentu kesamaan fitur yang dipilih berguna untuk mendeteksi fraud. Pada LR di BAF kondisi Non-IID seed 42, indeks Kuncheva meningkat dari 0,868 menjadi 1,000 setelah SMOTE, sedangkan AUPRC menurun dari 0,139 menjadi 0,097. Pada saat yang sama, fitur terpenting pada sebagian besar client berubah dari `prev_address_months_count_missing` menjadi kategori `housing_status`. Artinya, SMOTE membuat client lebih sepakat, tetapi kesepakatan tersebut terbentuk pada fitur yang berbeda dan pada model yang mendeteksi fraud lebih buruk. Pola ini hanya terjadi pada seed 42, yaitu seed dengan multiplier sintesis terbesar pada BAF (@fig-4-baf-partisi-smote). Pada sembilan seed lainnya, fitur terpenting tetap `prev_address_months_count_missing` dan AUPRC berubah kurang dari 0,01.

// Seed 42 dengan SMOTE: fitur terpenting `housing_status_BB` pada tiga client, `housing_status_BA` pada satu client, dan tetap
// `prev_address_months_count_missing` pada satu client.

// Paragraf dan tabel fitur BAF sebelumnya (<tab-4-rq3-baf-feature>) disimpan di docs/bab4_alternatives.md.
// Pola fraud dihitung dari data/paysim/paysim.csv (seluruh 6.362.620 transaksi, 8.213 fraud). Lima fitur terpenting
// per konfigurasi: fitur diurutkan menurut rata-rata importance antar client; 120 = 10 seed × 6 model × IID/Non-IID tanpa SMOTE.
// `type_CASH_OUT` masuk pada 53 konfigurasi (tidak disebut). Fitur terpenting per model: urutan yang sama,
// peringkat 1, pada 20 konfigurasi setiap model. Seluruhnya dicek oleh
// analysis/rq3_ten_seeds.py.

PaySim memiliki nama fitur yang dapat dibaca dan pola fraud yang jelas sehingga isi penjelasan model dapat diperiksa langsung. Pada PaySim, fraud hanya terjadi pada transaksi TRANSFER dan CASH_OUT. Selain itu, 97,8% fraud memindahkan seluruh saldo pengirim sehingga `errorBalanceOrig` bernilai nol pada 99,5% fraud, sedangkan pada transaksi sah hanya 19,3%. Pada 120 konfigurasi tanpa SMOTE dari sepuluh seed, `errorBalanceOrig` selalu masuk lima fitur terpenting dan `newbalanceOrig` masuk pada 94 konfigurasi, sedangkan `amount`, `type_CASH_IN`, dan `type_PAYMENT` masuk pada 73, 62, dan 60 konfigurasi. Kelima fitur tersebut sesuai dengan pola fraud PaySim. Tiga fitur pertama menangkap nominal transaksi yang menghabiskan saldo pengirim, sedangkan dua fitur terakhir menandai jenis transaksi yang tidak pernah berisi fraud.

Fitur terpenting setiap model disajikan pada @tab-4-rq3-paysim-feature. LR, SVM, dan FedXGBllr menempatkan `errorBalanceOrig` sebagai fitur terpenting pada seluruh 20 konfigurasi, sedangkan FT-Transformer menempatkan `type_PAYMENT` pada 18 dari 20 konfigurasi. Artinya, model yang berbeda dapat bersandar pada fitur terpenting yang berbeda, meskipun client pada setiap model menyepakati fitur tersebut. Kedua fitur tersebut sama-sama sesuai dengan pola fraud PaySim. Dengan demikian, pada PaySim kesepakatan antar client terbentuk pada fitur yang memang membedakan fraud, berbeda dengan contoh LR pada BAF ketika kesepakatan meningkat bersamaan dengan turunnya AUPRC.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Model], [Fitur terpenting], [Jumlah konfigurasi (dari 20)]),
    [LR], [`errorBalanceOrig`], [20],
    [SVM], [`errorBalanceOrig`], [20],
    [GBM], [`errorBalanceOrig`], [15],
    [FFD], [`errorBalanceOrig`], [12],
    [FT-Transformer], [`type_PAYMENT`], [18],
    [FedXGBllr], [`errorBalanceOrig`], [20],
  ),
  caption: [Fitur terpenting PaySim per model pada konfigurasi IID dan Non-IID tanpa SMOTE],
) <tab-4-rq3-paysim-feature>

Secara keseluruhan, client yang menjelaskan model global yang sama umumnya menyepakati fitur yang penting, dan kesepakatan tersebut tidak berubah secara konsisten akibat kondisi Non-IID. Namun, kesepakatan antar client tidak dapat dibaca sebagai ukuran kualitas model maupun kualitas penjelasan. Model yang paling konsisten, yaitu LR, termasuk model dengan performa deteksi terendah, dan kesepakatan yang lebih tinggi dapat terbentuk pada fitur yang berbeda. Maka dari itu, interpretasi perlu dibaca bersamaan dengan isi penjelasan dan performa model yang dijelaskan.

// Catatan untuk penulis (dari draf):
// - Tabel 4.18–4.24 TA 2.0 (seed 42) diganti oleh @tab-4-rq3-model dan @tab-4-rq3-paysim-feature. Tabel lama per pasangan IID/Non-IID tidak dipakai lagi.
// - Kesimpulan 3 dan Abstrak sudah diperbarui ke hasil sepuluh seed (2026-12-16). Draf ISeCure (di luar buku) memuat klaim seed 42
//   (22 dari 30 pasangan, p = 0,0017); belum diperiksa.
// - Kalimat terakhir §4.3.3 TA 2.0 ("belum mengukur kestabilan interpretasi lintas pengulangan pelatihan") tidak berlaku lagi.

= KESIMPULAN DAN SARAN

// BAB 5: setiap angka dikutip dari BAB 4 (sepuluh seed, SVM v2). Versi sebelumnya (seed 42) tersimpan di git (commit 988b925).

== Kesimpulan

Berdasarkan hasil pengujian dan analisis yang telah dilakukan, diperoleh kesimpulan sebagai berikut:

+ Tidak terdapat satu model Federated Learning terbaik pada seluruh dataset dan kondisi pengujian, dan model dengan performa rata-rata terbaik tidak sama dengan model yang paling stabil. FT-Transformer memperoleh rata-rata peringkat AUPRC terbaik pada 11 blok federated, yaitu 2,09, kemudian GBM dan FedXGBllr dengan 2,55 dan 2,64, sedangkan terakhir LR dan SVM dengan 4,73 dan 5,64. Namun, FedXGBllr merupakan satu-satunya model yang tidak pernah berada di bawah 90% dari model terbaik, sedangkan FT-Transformer turun hingga 77,8% pada PaySim Non-IID tanpa SMOTE. Urutan model juga bergantung pada sebaran kasus fraud setiap dataset. Pada PaySim, GBM dan FedXGBllr selalu memperoleh AUPRC di atas 0,99 karena mampu memisahkan cluster fraud yang tidak dapat dipisahkan secara linear, sedangkan pada BAF AUPRC terbaik hanya 0,167 karena kasus fraud bercampur dengan transaksi sah. Dengan demikian, pemilihan model perlu mempertimbangkan karakteristik dataset serta kebutuhan antara performa rata-rata dan stabilitas pada kondisi terburuk.
+ Heterogenitas distribusi data dan SMOTE tidak selalu menurunkan maupun meningkatkan performa, melainkan bergantung pada partisi client, struktur kelas dataset, dan paradigma agregasi. Kondisi Non-IID paling konsisten menurunkan performa FFD dengan accuracy-weighted FedAvg ketika sebagian besar fraud berada pada client kecil, misalnya pada PaySim seed 42 dengan penurunan AUPRC 13,7%, dari 0,750 menjadi 0,647. Sebaliknya, rata-rata AUPRC GBM pada ULB justru meningkat 10,4% pada kondisi Non-IID. SMOTE membantu ketika fraud membentuk cluster yang dapat diisi, seperti pada PaySim dengan peningkatan rata-rata AUPRC FFD sebesar 9,9% pada kondisi IID. Pada BAF, 93,1% kasus fraud tergolong rare atau outlier sehingga SMOTE cenderung merugikan. Kerugian terbesar terjadi pada BAF Non-IID ketika client besar dengan sedikit fraud asli memperoleh multiplier sintesis 50 kali atau lebih dan accuracy-weighted FedAvg memberikan 84–90% bobot agregasi FFD kepada client tersebut, sehingga AUPRC FFD dan FT-Transformer turun hingga 70,9% dan 70,7%. Dengan demikian, penerapan SMOTE pada Federated Learning perlu mempertimbangkan struktur kelas minoritas, jumlah fraud asli pada setiap client, serta paradigma agregasi.
+ Client yang berbeda umumnya menyepakati fitur yang penting, dan kesepakatan tersebut tidak berubah secara konsisten akibat kondisi Non-IID maupun SMOTE. Pada 66 konfigurasi federated di sepuluh seed, rata-rata korelasi peringkat berbobot nilai SHAP antar client sebesar 0,954. LR merupakan model yang paling seragam dengan 0,980, sedangkan GBM paling rendah dengan 0,928. Kesamaan pada kondisi Non-IID dan IID memiliki rata-rata yang hampir sama, yaitu 0,956 dan 0,955, dan 27 dari 30 pasangannya berubah kurang dari 5%. Penurunan yang lebih besar hanya muncul pada partisi yang memuat client dengan background yang didominasi fraud. Selain itu, kesamaan interpretasi tidak sejalan dengan performa deteksi. LR menghasilkan kesamaan tertinggi, tetapi berada pada posisi kelima dengan rata-rata peringkat AUPRC 4,73, sedangkan FT-Transformer dengan peringkat terbaik memperoleh kesamaan 0,951. Dengan demikian, kesamaan interpretasi antar client tidak dapat dibaca sebagai ukuran kualitas model maupun kualitas penjelasan, sehingga perlu dibaca bersamaan dengan isi penjelasan dan performa model yang dijelaskan.

== Saran

Berdasarkan hasil penelitian dan keterbatasan yang telah diuraikan, terdapat beberapa saran untuk pengembangan penelitian selanjutnya sebagai berikut.

+ Pengujian perlu diperluas pada beberapa nilai konsentrasi Dirichlet dan jumlah client. Penelitian ini hanya menggunakan $alpha$ = 0,5 dan lima client, sedangkan Subbab 4.2.1 menunjukkan bahwa penurunan performa pada kondisi Non-IID terutama ditentukan oleh partisi tertentu, yaitu ketika sebagian besar fraud berada pada client kecil. Fraud weight dapat digunakan untuk memeriksa apakah pola tersebut tetap berlaku pada tingkat heterogenitas yang berbeda.

+ Pengaruh paradigma agregasi perlu diuji secara terpisah dari arsitektur model melalui studi ablasi pada model yang sama. Pada accuracy-weighted FedAvg, AUPRC lokal dihitung pada training set lokal sehingga client dengan sedikit fraud asli atau dengan fraud sintetis dapat memperoleh skor mendekati 1,00 dan mengambil sebagian besar bobot agregasi, sebagaimana dibahas pada Subbab 4.2.1 dan 4.2.2. Penelitian selanjutnya dapat membandingkan pembobotan berdasarkan ukuran data, pembobotan berdasarkan skor pada data lokal yang tidak digunakan untuk training, serta pembatasan bobot maksimum setiap client.

+ Penanganan class imbalance sebaiknya mempertimbangkan jumlah fraud asli dan struktur lingkungan lokalnya sebelum melakukan oversampling. Pada BAF, sampel sintetis tersebar di antara transaksi sah, dan kerugian terbesar terjadi pada client dengan multiplier sintesis 50 kali atau lebih. Aturan kelayakan SMOTE, seperti batas multiplier sintesis pada setiap client, perlu diuji secara empiris. Penelitian lanjutan juga dapat membandingkan SMOTE dengan random undersampling @batista2004balancing, cost-sensitive learning @weiss2007costsensitive, serta SMOTE-NC @chawla2002smote pada data bertipe campuran, tanpa mengasumsikan bahwa salah satu metode selalu lebih baik.

+ Evaluasi explainability perlu memisahkan pengaruh model dari pengaruh background. Pada penelitian ini, background setiap client hampir seluruhnya berisi transaksi sah sehingga perbedaan jumlah fraud antar client tidak banyak tercermin pada urutan fitur, sebagaimana dibahas pada Subbab 4.3.2. Perbandingan dapat dilakukan dengan mempertahankan model ketika background diubah, serta mempertahankan background ketika model dibandingkan. Analisis khusus pada sampel fraud juga diperlukan agar ringkasan feature importance tidak terutama merepresentasikan transaksi sah. Selain itu, kesesuaian isi penjelasan dengan pola fraud yang diketahui, seperti pada PaySim, dapat diukur secara sistematis karena kesepakatan antar client belum menunjukkan kualitas penjelasan.

+ Pengembangan menuju lingkungan lintas institusi perlu menguji preprocessing dan evaluasi yang tidak bergantung pada pengumpulan data terpusat sebagaimana penyederhanaan simulasi penelitian ini. Pengukuran biaya komunikasi, waktu training, serta risiko kebocoran informasi dari model yang dipertukarkan juga diperlukan. Mekanisme privasi tambahan dapat dievaluasi bersama dampaknya terhadap performa dan explainability sebelum hasil penelitian digunakan sebagai dasar penerapan operasional.

//=============================================================================
// REFERENSI SINTAKS (contoh dikomentari — jangan dihapus, bukan bagian isi)
// Satu contoh tiap konstruksi template: figure, table, equation, citation.
// Desain gambar dan tabel seluruhnya diatur oleh template.typ: jangan menambah
// ukuran teks, align, inset, lebar, atau pembungkus block di sini.
//=============================================================================

// --- Contoh GAMBAR (figure image) ---
// #figure(
//   image("resources/fig-2-1-fl-architecture.png"),
//   caption: [Keterangan gambar di sini.],
// ) <contoh-gambar>
// Referensi silang: @contoh-gambar  -> otomatis "Gambar 2.1"

// --- Contoh TABEL (figure kind: table; caption otomatis di ATAS) ---
// #figure(
//   kind: table,
//   table(
//     columns: (auto, auto),
//     table.header([Kolom A], [Kolom B]),
//     [baris 1], [nilai 1],
//     [baris 2], [nilai 2],
//   ),
//   caption: [Keterangan tabel di sini.],
// ) <contoh-tabel>
// Referensi silang: @contoh-tabel  -> otomatis "Tabel 2.1"

// --- Contoh PERSAMAAN (bernomor otomatis per-bab) ---
// $ y = m x + c $ <contoh-persamaan>
// Referensi silang: @contoh-persamaan  -> otomatis "(2.1)"

// --- Contoh SITASI ---
// Parentetis:  @mcmahan2023fedavg          -> "(McMahan dkk., 2023)"
// Naratif:     #cite(<ma2023fedxgbllr>, form: "prose")  -> "Ma dkk. (2023)"
