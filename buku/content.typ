//=============================================================================
// ISI TUGAS AKHIR — Amadeo Yesa (5025231160)
// Ported faithfully from "Proposal TA v2.1".
// BAB 1–3 terisi dari proposal; BAB 4–5 masih stub.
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

=== Rangkuman Penelitian Terdahulu

Berdasarkan kajian di atas, penelitian ini menganalisis penerapan FL untuk
deteksi financial fraud dengan class imbalance ekstrem dan distribusi Non-IID,
integrasi model berbasis tree, khususnya FedXGBllr yang bersifat gradient-less,
dan stabilitas interpretasi SHAP antar paradigma agregasi FL. @tab-2-1
merangkum hasil penelitian terdahulu yang dikaji beserta identifikasi celah
riset yang menjadi dasar penelitian ini.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    table.header(
      [No], [Peneliti (Tahun)], [Judul / Topik], [Metode],
      [Hasil Utama], [Gap terhadap Penelitian Ini],
    ),
    [1], [#cite(<sharma2022>, form: "prose")],
    [Credit Card Fraud Detection Using Deep Learning Based on Auto-Encoder],
    [Auto-Encoder + DNN, paradigma terpusat],
    [Auto-encoder berhasil mempelajari representasi laten transaksi normal sehingga anomali terdeteksi via reconstruction error],
    [Paradigma terpusat sehingga tidak menjawab privasi data; model bersifat black-box tanpa analisis explainability],

    [2], [#cite(<baghdadi2024>, form: "prose")],
    [Ensemble Learning Approach Using Energy-based RBM and xLSTM],
    [Ensemble RBM + xLSTM, paradigma terpusat],
    [Kombinasi pembelajaran representasi berbasis energi dengan arsitektur sekuensial menangkap pola temporal kompleks],
    [Tidak mempertimbangkan skenario federated; tidak mengintegrasikan dimensi explainability],

    [3], [#cite(<suvarna2020>, form: "prose")],
    [Credit Card Fraud Detection Using Federated Learning Techniques],
    [FL dengan model konvensional + FedAvg],
    [Mendemonstrasikan kelayakan FL untuk deteksi fraud dengan performa sebanding pelatihan terpusat],
    [Belum mempertimbangkan distribusi Non-IID dan class imbalance ekstrem; belum mengeksplorasi model berbasis tree; tidak ada analisis XAI],

    [4], [#cite(<venkatakrishna2024>, form: "prose")],
    [Deep Learning-based Credit Card Fraud Detection in Federated Learning],
    [Deep learning + FedAvg],
    [Mengintegrasikan deep learning ke dalam FL untuk meningkatkan akurasi deteksi],
    [Mewarisi keterbatasan interpretabilitas deep learning; belum membandingkan dengan model berbasis tree; tidak menguji robustness terhadap Non-IID],

    [5], [#cite(<tang2024>, form: "prose")],
    [Credit Card Fraud Detection Based on Federated Graph Learning],
    [Federated GNN dengan agregasi berbasis gradient],
    [Pendekatan berbasis graf efektif menangkap pola fraud relasional],
    [Kompleksitas komputasi tinggi; tetap berbasis agregasi gradient; belum mengeksplorasi model berbasis tree; tanpa analisis stabilitas XAI antar client],

    [6], [#cite(<aljunaid2025>, form: "prose")],
    [Secure and Transparent Banking: Explainable AI-Driven FL for Financial Fraud Detection],
    [LR, SVM, GBM dengan best-model selection; integrasi SHAP],
    [GBM mencapai performa terbaik di antara model konvensional; SHAP berhasil memberikan transparansi keputusan],
    [Belum membandingkan dengan FL berbasis tree modern (FedXGBllr); analisis SHAP bersifat agregat tanpa kajian stabilitas antar client di bawah Non-IID],

    [7], [#cite(<ma2023fedxgbllr>, form: "prose")],
    [Gradient-less Federated Gradient Boosting Trees with Learnable Learning Rates (FedXGBllr)],
    [Tree ensemble aggregation + learnable learning rates via 1D CNN, gradient-less],
    [Performa setara state-of-the-art dengan komunikasi 25–700× lebih efisien; menghilangkan kebutuhan berbagi gradient],
    [Evaluasi pada dataset publik umum (HIGGS, SUSY, a9a); belum diuji pada konteks financial fraud dengan class imbalance ekstrem dan Non-IID Dirichlet; tidak ada analisis explainability],

    [8], [#cite(<doshivelez2017>, form: "prose")],
    [Towards a Rigorous Science of Interpretable Machine Learning],
    [Kerangka konseptual evaluasi interpretabilitas],
    [Mengusulkan taksonomi evaluasi interpretabilitas (application-grounded, human-grounded, functionally-grounded)],
    [Kerangka konseptual murni; menjadi fondasi untuk penelitian ini namun tidak memberikan implementasi konkret pada FL],

    [9], [#cite(<bussmann2021>, form: "prose")],
    [Explainable Machine Learning in Credit Risk Management],
    [XGBoost terpusat + SHAP pada manajemen risiko kredit],
    [SHAP konsisten dan dapat diaudit untuk model berbasis tree pada domain finansial],
    [Paradigma terpusat; tidak mengkaji bagaimana skema federated memengaruhi stabilitas SHAP],
  ),
  caption: [Rangkuman Hasil Penelitian Terdahulu],
) <tab-2-1>

== Dasar Teori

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

Perbandingan stabilitas antara IID dan Non-IID dilakukan secara berpasangan
menggunakan uji Wilcoxon signed-rank satu arah. Pasangan dibentuk dari model,
dataset, dan kondisi SMOTE yang sama sehingga arah selisih menunjukkan apakah
stabilitas IID lebih tinggi daripada Non-IID. Uji ini menguji pola selisih
pasangan dengan asumsi yang menyertainya dan hasilnya tidak menggantikan
pengulangan training pada beberapa random seed.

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

Penelitian ini menggunakan pendekatan eksperimental berbasis sistem
(system-oriented experimental research) yang mengintegrasikan seluruh tahapan
deteksi financial fraud ke dalam satu pipeline terpadu, mulai dari akuisisi data
hingga analisis explainability. Pendekatan ini dipilih karena karakteristik
penelitian yang bertujuan membandingkan beberapa konfigurasi sistem Federated
Learning (FL) secara end-to-end. Dengan demikian, kerangka metodologi disusun
mengikuti alur kerja sistem yang reproducible dan dapat dievaluasi secara
objektif pada setiap tahapnya. Adapun pelaksanaan penelitian mengikuti alur yang
disajikan pada @fig-3-1.

#figure(
  image("resources/fig-3-1-alur-penelitian.png"),
  caption: [Alur pelaksanaan penelitian.],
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
    [Label target], [isFraud (biner: 0 = sah, 1 = fraud)],
    [Rasio fraud], [± 0,13% (kelas minoritas ekstrem)],
    [Tipe fitur], [Numerik dan kategorikal],
  ),
  caption: [Karakteristik Dataset PaySim],
) <tab-3-1>

Deskripsi setiap fitur disajikan pada @tab-3-2.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Nama Fitur], [Tipe], [Deskripsi]),
    [step], [Numerik], [Unit waktu transaksi],
    [type], [Kategorikal], [Jenis transaksi: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER],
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
  caption: [Deskripsi Fitur Dataset PaySim],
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
    [Label target], [Class (biner: 0 = sah, 1 = fraud)],
    [Rasio fraud], [± 0,17% (492 transaksi fraud)],
    [Tipe fitur], [Numerik (Time, Amount, dan V1–V28 hasil PCA)],
  ),
  caption: [Karakteristik Dataset ULB Credit Card],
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
    [Label target], [fraud_bool (biner: 0 = sah, 1 = fraud)],
    [Rasio fraud], [± 1,10% (11.029 aplikasi fraud)],
    [Tipe fitur], [Numerik dan kategorikal, dengan nama fitur yang bermakna semantik],
    [Dimensi input setelah preprocessing], [55 fitur],
  ),
  caption: [Karakteristik Dataset Bank Account Fraud (BAF)],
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
  caption: [Arsitektur Umum Sistem.],
) <fig-3-2>

=== Perancangan Pembagian Data dan Tahap Preprocessing

Pembagian data dan preprocessing dirancang untuk dua tujuan. Pertama, seluruh model pada dataset yang sama harus menerima representasi numerik yang identik. Kedua, hasil pelatihan terpusat dan Federated Learning harus dapat dibandingkan menggunakan data evaluasi yang sama. Untuk itu, pembagian data dilakukan dalam dua tingkat, yaitu pembagian global menjadi training set, validation set, dan test set, kemudian partisi training set ke seluruh client pada skenario federated. Subbab ini membahas tingkat pertama beserta preprocessing, sedangkan partisi client dibahas pada Subbab 3.3.2.

Pada tingkat pertama, setiap dataset dibagi menjadi training set sebesar 70%, validation set sebesar 15%, dan test set sebesar 15%. Pembagian menggunakan stratified sampling, dan proporsi yang sama diterapkan pada ketiga dataset. Stratifikasi diperlukan karena kasus fraud sangat jarang. Dengan stratifikasi, proporsi fraud pada setiap subset tetap mendekati proporsi pada dataset aslinya.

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
  caption: [Skema pembagian data dua tingkat.],
) <fig-3-3>

Validation set dan test set tidak berubah pada ketiga kondisi, yaitu terpusat, IID, dan Non-IID. Dengan demikian, seluruh konfigurasi pada dataset yang sama dievaluasi menggunakan sampel yang sama. Pengaruh skema partisi diamati dengan membandingkan kondisi IID dan Non-IID pada model dan konfigurasi class imbalance handling yang sama. Adapun perbandingan antar model tetap mencakup perbedaan algoritma dan paradigma agregasi yang digunakan.

=== Perancangan Skema Class Imbalance Handling

Class imbalance handling dirancang dalam dua konfigurasi, yaitu tanpa SMOTE sebagai baseline dan dengan SMOTE. Pada skenario federated, SMOTE diterapkan secara lokal pada setiap client setelah partisi dan sebelum training. Dengan cara ini, pembentukan sampel sintetis tidak memerlukan penggabungan data mentah antar client. Pada baseline terpusat, aturan yang sama diterapkan pada training set terpusat. Validation set dan test set tidak menerima sampel sintetis agar distribusi kelas pada data evaluasi tetap asli.

Parameter SMOTE pada @tab-3-smote berlaku sama untuk ketiga dataset. Namun, parameter yang sama tidak menghasilkan jumlah maupun proporsi sampel sintetis yang sama karena distribusi kelas awal berbeda antar dataset dan antar client.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Parameter], [Nilai], [Keterangan]),
    [`sampling_strategy`], [0,01], [Target rasio jumlah sampel minoritas terhadap mayoritas sebesar 1:100 dan bukan penyeimbangan penuh menjadi 1:1. Target ini dipilih untuk membatasi jumlah sampel sintetis yang ditambahkan terutama pada dataset dengan ketimpangan kelas yang ekstrem],
    [`k_neighbors`], [5], [Jumlah tetangga minoritas terdekat yang digunakan untuk membentuk sampel sintetis melalui interpolasi],
    [`random_state`], [42 + indeks client], [Diturunkan dari seed global 42 dan dibedakan antar client agar pembentukan sampel sintetis dapat direproduksi sekaligus tidak identik pada setiap client],
    [`enabled`], [`True` / `False`], [Saklar utama yang membentuk dua konfigurasi pembanding, yaitu dengan SMOTE dan tanpa SMOTE],
  ),
  caption: [Konfigurasi Parameter SMOTE],
) <tab-3-smote>

Sebelum oversampling, jumlah sampel minoritas dan rasio kelas pada data training diperiksa terlebih dahulu. SMOTE dilewati pada dua kondisi. Pertama, jumlah sampel minoritas kurang dari enam, karena dengan `k_neighbors` sebesar 5 setiap sampel minoritas memerlukan lima tetangga minoritas selain dirinya sendiri. Kedua, rasio minoritas terhadap mayoritas telah mencapai atau melampaui 0,01. Batas minimum enam sampel tersebut merupakan syarat agar algoritma dapat dijalankan, bukan jaminan bahwa sampel yang tersedia cukup untuk merepresentasikan karakteristik kelas minoritas.

Pada skenario Non-IID, pemeriksaan tersebut dilakukan secara terpisah untuk setiap client. Akibatnya, satu konfigurasi dengan SMOTE dapat mencakup client yang menerima sampel sintetis dan client yang datanya tidak berubah. Pengaruh SMOTE dievaluasi dengan membandingkan konfigurasi dengan dan tanpa SMOTE pada dataset, model, dan skema partisi yang sama. Pembagian data, parameter model, dan prosedur evaluasi pada setiap pasangan konfigurasi juga dipertahankan sama. Dengan demikian, perbedaan hasil dapat dikaitkan dengan penerapan SMOTE, dengan tetap memperhatikan status penerapannya pada setiap client.

=== Perancangan Pelatihan Model dan Skema Agregasi

Pelatihan federated dirancang untuk membandingkan enam model, yaitu Logistic Regression (LR), Support Vector Machine (SVM), Gradient Boosting Machine (GBM), FFD, FT-Transformer, dan FedXGBllr. Setiap model menggunakan paradigma agregasi yang disesuaikan dengan bentuk parameter dan arsitekturnya. Empat paradigma yang digunakan adalah FedAvg, best-model selection, accuracy-weighted FedAvg, serta tree ensemble aggregation dengan learnable learning rates melalui jaringan 1D CNN.

Pada LR dan SVM linear, setiap client melatih model menggunakan data lokal, lalu mengirimkan koefisien dan bias ke server. Server menggabungkan parameter tersebut menggunakan FedAvg, yaitu rata-rata berbobot berdasarkan jumlah sampel training setiap client. Parameter hasil agregasi kemudian digunakan untuk melanjutkan pelatihan lokal pada putaran berikutnya. LR menggunakan solver lbfgs yang optimasi lokalnya dibatasi oleh jumlah iterasi solver, bukan oleh local epochs seperti pada jaringan saraf. Meskipun prosedur optimasinya berbeda, kedua model tetap menghasilkan parameter linear yang dapat dirata-ratakan.

Training lokal SVM menggunakan SGD dengan tiga pengaturan. Pertama, urutan sampel training diacak ulang pada setiap putaran menggunakan seed yang diturunkan dari random seed, nomor putaran, dan nomor client. Pengacakan ini dilakukan agar training lokal tidak mengulang urutan pembaruan yang sama pada setiap putaran. Kedua, client mengirimkan bobot hasil averaged SGD, yaitu rata-rata bobot selama training lokal pada putaran tersebut. Ketiga, learning rate bernilai konstan selama satu putaran dan menurun antar putaran sesuai @eq-svm-lr, sejalan dengan syarat convergence FedAvg pada data Non-IID @li2020fedavgconv.

$ eta_r = eta_0 / (1 + delta r) $ <eq-svm-lr>

dengan $eta_r$ sebagai learning rate pada putaran ke-$r$ ($r = 1, 2, dots, R$), $eta_0$ sebagai learning rate dasar, dan $delta$ sebagai laju penurunan learning rate. Nilai $delta = 0$ menghasilkan learning rate yang sama pada seluruh putaran.

Nilai $eta_0$ dan $delta$ dipilih secara terpisah untuk setiap konfigurasi dataset, skema partisi, dan SMOTE. Pemilihan didasarkan pada AUPRC validasi model global pada putaran terakhir karena model yang dievaluasi pada test set juga merupakan model putaran terakhir. Test set tidak digunakan dalam pemilihan tersebut.

Pada GBM, setiap client melatih ensemble pohon secara lokal. Server kemudian mengevaluasi seluruh model client menggunakan validation set terpusat dan memilih model dengan AUPRC tertinggi sebagai model global. Dengan demikian, agregasi GBM tidak merata-ratakan parameter maupun menggabungkan pohon dari seluruh client.

Pada FFD dan FT-Transformer, setiap client melatih jaringan selama $E$ local epochs, lalu mengirimkan parameternya ke server. Agregasi menggunakan accuracy-weighted FedAvg, yaitu varian FedAvg dengan bobot client yang mempertimbangkan jumlah sampel lokal dan AUPRC lokal client tersebut. AUPRC lokal dihitung pada data training lokal client sebelum SMOTE diterapkan.

Training FedXGBllr dilakukan dalam dua tahap. Pada putaran ke-0, setiap client membentuk ensemble pohon XGBoost lokal, lalu server menggabungkan seluruh ensemble tersebut menjadi satu ensemble gabungan. Pada putaran 1 hingga $R$, output ensemble gabungan menjadi input bagi jaringan 1D CNN yang mempelajari bobot kontribusi setiap pohon. Parameter jaringan tersebut dilatih secara lokal dan diagregasi menggunakan FedAvg.

Sebagai pembanding, pelatihan terpusat dilakukan menggunakan LR, SVM linear, GBM, FFD, FT-Transformer, dan XGBoost pada training set yang tidak dipartisi ke client. XGBoost terpusat menjadi pembanding berbasis tree untuk FedXGBllr, tetapi tidak memiliki kepala CNN yang digunakan FedXGBllr. Oleh karena itu, selisih antara XGBoost terpusat dan FedXGBllr mencakup perbedaan arsitektur sekaligus skema training, bukan semata-mata pengaruh federasi. Pemetaan model, skema agregasi, dan pembanding terpusat disajikan pada @tab-3-4.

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
  caption: [Pemetaan Model dengan Skema Agregasi Federated Learning dan Model Pembanding Terpusat],
) <tab-3-4>

Pelatihan federated dijalankan hingga batas maksimum putaran yang ditetapkan untuk setiap model pada @tab-3-hp-umum. Hanya FedXGBllr yang dapat berhenti lebih awal apabila kriteria early stopping terpenuhi. Model yang dievaluasi pada test set adalah model global pada putaran terakhir yang dijalankan.

=== Perancangan Modul Evaluasi

Modul evaluasi dirancang untuk mengukur dua aspek, yaitu performa deteksi dan karakteristik explainability model. Evaluasi performa menggunakan test set terpusat yang sama untuk seluruh konfigurasi pada setiap dataset. AUPRC digunakan sebagai metrik utama, sedangkan Recall\@5%FPR digunakan sebagai metrik pelengkap. AUPRC dihitung sebagai average precision dari skor prediksi model.

Recall\@5%FPR mengukur proporsi kasus fraud yang berhasil dideteksi ketika transaksi sah yang keliru ditandai sebagai fraud dibatasi paling banyak 5%. Nilai ini diperoleh dari kurva ROC pada test set dengan memilih ambang yang menghasilkan Recall tertinggi tanpa melampaui FPR 5%. Karena ambang hanya dapat dipilih dari skor prediksi yang tersedia, FPR yang tercapai dapat sedikit di bawah 5%.

Evaluasi explainability dirancang untuk mengukur kesepakatan antar client mengenai kepentingan fitur, serta perubahan kesepakatan tersebut dari kondisi IID ke Non-IID. Pengukuran dilakukan dengan menjelaskan satu model global akhir yang sama menggunakan dua komponen. Pertama, background data sebagai distribusi referensi. Kedua, explanation data sebagai sampel yang dijelaskan. Model dan explanation data dipertahankan sama sehingga perbandingan antar client diarahkan pada pengaruh perbedaan background lokal. Dengan kata lain, pengukuran ini menjawab pertanyaan apakah setiap client akan menyimpulkan fitur penting yang sama dari model yang sama apabila masing-masing menggunakan datanya sendiri sebagai acuan.

Background data setiap client terdiri atas 100 sampel dari data training lokal, termasuk sampel hasil SMOTE apabila oversampling diterapkan. Ukuran yang seragam ini digunakan untuk menyamakan referensi antar client. Explanation data terdiri atas 500 sampel tetap dari test set terpusat yang identik bagi seluruh client. Sampel diambil sesuai dengan rasio fraud pada test set. Jumlah sampel fraud yang terpilih turut dicatat karena rasio fraud yang rendah dapat menghasilkan sangat sedikit sampel fraud dalam explanation data.

Nilai SHAP menyatakan besar kontribusi setiap fitur terhadap prediksi model pada satu sampel. Nilai ini dihitung menggunakan explainer yang disesuaikan dengan jenis model, sebagaimana diringkas pada @tab-3-explainer.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Model], [Explainer], [Pengaturan utama]),
    [LR], [LinearSHAP], [Interventional dengan background lokal],
    [SVM linear], [LinearSHAP],
    [Interventional; menjelaskan margin fungsi keputusan],
    [GBM dan XGBoost terpusat], [TreeSHAP],
    [Interventional dengan background yang sesuai konfigurasi],
    [FFD dan FT-Transformer], [KernelSHAP],
    [Background lokal yang diringkas dengan k-means],
    [FedXGBllr], [KernelSHAP],
    [Menjelaskan output gabungan ensemble pohon dan CNN],
  ),
  caption: [Pemetaan explainer per model],
) <tab-3-explainer>

LR dan SVM linear menggunakan LinearSHAP yang menghitung nilai SHAP secara eksak untuk model linear. GBM dan XGBoost terpusat menggunakan TreeSHAP dengan mode interventional agar nilai SHAP dihitung berdasarkan background data setiap client. FFD, FT-Transformer, dan FedXGBllr menggunakan KernelSHAP, yaitu explainer yang dapat diterapkan pada model apa pun karena hanya membutuhkan output prediksi. FedXGBllr memerlukan explainer tersebut karena modelnya merupakan gabungan ensemble pohon dan jaringan CNN. Adapun FFD dan FT-Transformer menggunakan KernelSHAP karena explainer berbasis gradient tidak dapat diterapkan secara andal pada FT-Transformer sehingga keduanya dievaluasi dengan explainer yang sama.

Nilai SHAP dihitung terhadap skor model sebelum diubah menjadi probabilitas, yaitu log-odds pada model yang menghasilkan probabilitas dan margin fungsi keputusan pada SVM. Pada FFD, FT-Transformer, dan FedXGBllr, skor tersebut diambil langsung dari output jaringan sebelum fungsi Sigmoid. Karena skala SVM berbeda dari model lainnya, perbandingan lintas model dilakukan pada peringkat fitur, bukan pada besar nilai SHAP.

Nilai SHAP setiap sampel kemudian diringkas menjadi satu vektor feature importance untuk setiap client. Feature importance suatu fitur adalah rata-rata nilai absolut SHAP fitur tersebut pada seluruh explanation data, sebagaimana dinyatakan pada @eq-3-gcj. Nilai absolut digunakan agar yang diukur adalah besar pengaruh fitur tanpa memperhatikan arahnya.

$ g_(c,j) = 1 / N sum_(i=1)^N |phi_(c,j) (x_i)|, $ <eq-3-gcj>

dengan $g_(c,j)$ sebagai feature importance fitur $j$ pada client $c$, $N$ sebagai jumlah sampel pada explanation data, dan $phi_(c,j) (x_i)$ sebagai nilai SHAP fitur $j$ pada sampel $x_i$ yang dihitung menggunakan background data client $c$.

Vektor feature importance setiap client kemudian dibandingkan menggunakan beberapa ukuran yang terbagi dalam tiga kelompok. Pertama, rata-rata feature importance antar client menunjukkan fitur yang secara umum paling berkontribusi terhadap prediksi. Kedua, kesesuaian urutan kepentingan fitur antar client diukur menggunakan korelasi Spearman dan korelasi peringkat berbobot. Pembobotan pada korelasi peringkat berbobot dilakukan agar fitur dengan pengaruh yang kecil tidak berdampak besar pada keseluruhan peringkat. Ketiga, kesamaan himpunan fitur yang dianggap paling penting diukur menggunakan Jaccard similarity pada lima fitur teratas (Jaccard\@5) dan indeks Kuncheva. Indeks Kuncheva mengoreksi kesamaan himpunan fitur terhadap peluang terpilih secara acak. Koreksi ini diperlukan karena ketiga dataset memiliki jumlah fitur yang berbeda sehingga Jaccard\@5 tidak dapat langsung dibandingkan lintas dataset.

Ketidakpastian KernelSHAP diperiksa dengan mengulang perhitungan menggunakan dua seed koalisi pada setiap client, dengan model, background, dan explanation data yang tetap. Rata-rata korelasi Spearman pada lima pasangan dalam client, yaitu pasangan dua pengulangan dari client yang sama, digunakan sebagai acuan reliabilitas estimator atau noise floor. Kesepakatan antar client dihitung dari 20 pasangan, yaitu sepuluh pasangan client pada setiap seed. Kedua ukuran dihitung pada setiap konfigurasi agar variasi estimator diperiksa sesuai kondisi model dan data yang dievaluasi. Secara intuitif, noise floor menunjukkan seberapa mirip dua hasil KernelSHAP pada input yang sama persis. Apabila kesepakatan antar client setara dengan nilai tersebut, perbedaan antar client belum dapat dibedakan dari variasi estimator. Skema pengukuran tersebut disajikan pada @fig-3-4.

#figure(
  image("resources/fig-3-4-skema-dua-seed.png"),
  caption: [Skema pengukuran dua seed.],
) <fig-3-4>

Perbedaan antara kesepakatan dalam client dan antar client diuji menggunakan sepuluh vektor importance yang berasal dari lima client dan dua seed. Seluruh 945 perfect matching dari sepuluh vektor tersebut dienumerasi. Setiap matching membentuk lima pasangan, dan statistik ujinya adalah selisih antara rata-rata korelasi kelima pasangan tersebut dan rata-rata korelasi 40 pasangan lainnya. Statistik ini berbeda dari ringkasan kesepakatan antar client yang menggunakan 20 pasangan dengan seed yang sama. Pada pemasangan asli, setiap pasangan menghubungkan dua pengulangan dari client yang sama. Nilai p dihitung sebagai proporsi matching dengan statistik sekurang-kurangnya sebesar statistik pemasangan asli. Secara intuitif, apabila client tidak berbeda, pasangan dua pengulangan dari client yang sama tidak akan tampak lebih mirip dibandingkan pasangan acak lainnya. Koreksi Benjamini--Hochberg diterapkan pada kelompok pengujian KernelSHAP multi-client dengan batas nilai p terkoreksi sebesar 0,05.

Enumerasi tersebut memberikan distribusi matching yang lengkap, tetapi validitas inferensinya tetap bergantung pada asumsi exchangeability. Noise floor digunakan sebagai acuan reliabilitas estimator, bukan sebagai ambang langsung untuk menentukan ketidakstabilan. Hasil yang tidak signifikan juga tidak membuktikan bahwa interpretasi antar client identik atau stabil.

Hasil dilaporkan untuk setiap kombinasi dataset, model, skema partisi, dan konfigurasi SMOTE. Perubahan kesepakatan dari kondisi IID ke Non-IID diuji menggunakan uji Wilcoxon signed-rank satu arah sebagaimana dijelaskan pada Subbab 2.2.9. Pasangan dibentuk dari model, dataset, dan konfigurasi SMOTE yang sama sehingga uji ini memeriksa apakah kesepakatan pada kondisi IID cenderung lebih tinggi daripada kondisi Non-IID. Perubahan tersebut dianalisis dengan mempertimbangkan perbedaan background lokal dan ketidakpastian estimator agar variasi komputasi tidak langsung dianggap sebagai perbedaan interpretasi antar client.

== Implementasi Perancangan Sistem

Subbab ini menjelaskan implementasi komponen sistem yang telah dirancang pada Subbab 3.3. Urutan pembahasannya sama dengan perancangan, yaitu pembagian data dan preprocessing, partisi client, class imbalance handling, training dan agregasi model, serta evaluasi performa dan explainability. Implementasi menggunakan Python dengan pustaka pendukung untuk simulasi Federated Learning, training model, analisis SHAP, dan pengelolaan eksperimen. Rincian perangkat lunak yang digunakan disajikan pada @tab-3-5.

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
    [Version control], [Git + GitHub],
  ),
  caption: [Spesifikasi Lingkungan Pengembangan],
) <tab-3-5>

=== Implementasi Tahap Preprocessing

Preprocessing diimplementasikan secara terpisah untuk setiap dataset. Setiap implementasi menghasilkan matriks fitur numerik, label target, dan daftar nama fitur hasil transformasi. Data dibagi terlebih dahulu menjadi training set, validation set, dan test set. Parameter transformasi kemudian dihitung hanya dari training set dan digunakan kembali pada validation set dan test set tanpa dihitung ulang.

Pada PaySim, implementasi meliputi penghapusan fitur yang tidak digunakan, pembentukan `errorBalanceOrig` dan `errorBalanceDest`, one-hot encoding pada `type`, serta scaling terhadap seluruh matriks fitur. Pada ULB Credit Card, StandardScaler hanya diterapkan pada `Time` dan `Amount`. Pada BAF, implementasi mencakup penghapusan fitur, penggantian nilai −1 menjadi nilai kosong, pembentukan indikator missing, imputasi median, one-hot encoding, dan scaling.

Hasil transformasi digunakan sebagai input yang sama bagi seluruh model pada dataset yang sama sehingga dimensi dan urutan fitur tetap konsisten. Nama fitur turut disimpan untuk menghubungkan nilai SHAP dengan fitur yang dijelaskan.

=== Implementasi Modul Partisi Client

Modul partisi menerima training set hasil preprocessing dan menghasilkan indeks sampel untuk lima client. Pada skema IID, sampel dibagi dengan jumlah yang relatif merata dan proporsi label yang mendekati distribusi training set. Pada skema Non-IID, pembagian dilakukan secara terpisah untuk setiap kelas menggunakan distribusi Dirichlet dengan parameter konsentrasi $alpha$ yang ditetapkan pada Subbab 3.3.2. Vektor proporsi yang dihasilkan menentukan banyaknya sampel kelas tersebut yang dialokasikan ke setiap client.

Partisi dibentuk menggunakan random seed yang tetap agar pembagian dapat direplikasi. Indeks partisi yang sama digunakan oleh seluruh model pada kombinasi dataset dan skema partisi yang sama. Konfigurasi dengan dan tanpa SMOTE juga menggunakan partisi awal yang sama sehingga perbandingan keduanya tidak dipengaruhi oleh perbedaan alokasi sampel ke client.

Validation set dan test set tidak dipartisi dan tetap berada di server simulasi. Setiap client memperoleh subset training lokal $D_k subset D_"train"$ tanpa pembagian tambahan menjadi local validation set. Pada konfigurasi dengan SMOTE, subset tersebut diteruskan ke modul oversampling lokal sebelum digunakan untuk training. Pada konfigurasi tanpa SMOTE, data lokal digunakan secara langsung.

=== Implementasi Modul SMOTE Lokal

Modul SMOTE lokal diimplementasikan menggunakan pustaka imbalanced-learn. Modul menerima matriks fitur dan label dari partisi setiap client, lalu melakukan oversampling sebelum data digunakan untuk pelatihan lokal. Parameter yang digunakan sesuai dengan @tab-3-smote. Sebelum oversampling, modul menjalankan pemeriksaan kelayakan sebagaimana dirancang pada Subbab 3.3.3. Apabila salah satu kondisi pelewatan terpenuhi, modul mengembalikan data asli tanpa perubahan.

Setiap pemanggilan modul mencatat jumlah sampel fraud dan sampel sah sebelum oversampling, jumlah sampel sintetis yang dihasilkan, serta status penerapan atau alasan SMOTE dilewati. Modul juga mencatat multiplier sintesis, yaitu rasio jumlah sampel sintetis terhadap jumlah sampel fraud asli. Ukuran ini menunjukkan seberapa besar penambahan data sintetis dibandingkan sampel minoritas yang benar-benar tersedia.

Modul dapat dinonaktifkan melalui konfigurasi eksperimen untuk menjalankan kondisi tanpa SMOTE. Dalam kondisi tersebut, partisi lokal diteruskan langsung ke training tanpa penambahan sampel.

=== Implementasi Pelatihan Model dan Skema Agregasi

Pelatihan federated diimplementasikan menggunakan kerangka kerja Flower. Empat skema agregasi pada @tab-3-4 direalisasikan melalui strategi yang disesuaikan dengan karakteristik parameter setiap model. Komponen client menjalankan pelatihan lokal dan mengirimkan hasilnya ke server, sedangkan komponen server mengatur agregasi, evaluasi model global, dan penghentian training. Seluruh proses acak, seperti pembentukan partisi, pengambilan sampel, dan inisialisasi model, menggunakan random seed yang sama sebagaimana tercantum pada @tab-3-hp-umum. Versi pustaka dan konfigurasi eksperimen juga dicatat untuk mendukung reproduksibilitas.

LR diimplementasikan menggunakan LogisticRegression dari scikit-learn dengan solver lbfgs, sedangkan SVM linear menggunakan SGDClassifier dengan loss hinge. Koefisien dan bias setiap client digabungkan menggunakan FedAvg sesuai rancangan pada Subbab 3.3.4.

Pada SVM, setiap client membentuk SGDClassifier baru pada setiap putaran, lalu bobot awalnya diisi dengan parameter model global melalui `warm_start`. Parameter `random_state` diisi dengan seed putaran dan client, `average` bernilai `True`, dan `learning_rate` bernilai `constant` dengan `eta0` sebesar $eta_r$ pada @eq-svm-lr. Nilai $eta_0$ dan $delta$ dipilih melalui grid search. Setiap titik grid dijalankan sebagai satu training federated lengkap, lalu titik dengan AUPRC validasi tertinggi pada putaran terakhir dipilih. Apabila titik terpilih berada di tepi grid, grid diperluas satu langkah ke arah tepi tersebut. Perluasan ini hanya dilakukan sekali sehingga enam dari sebelas pasangan nilai terpilih masih berada di tepi grid yang diperluas. BAF IID dengan SMOTE tidak memerlukan pemilihan tersendiri karena SMOTE dilewati pada seluruh client konfigurasi tersebut. Kandidat nilai disajikan pada @tab-3-6, sedangkan nilai terpilih setiap konfigurasi disajikan pada @tab-3-svm-lr.

GBM diimplementasikan menggunakan HistGradientBoostingClassifier yang mendukung training pada dataset berukuran besar. Server memilih model client dengan AUPRC validasi tertinggi sebagai model global sesuai @eq-bestmodel. Selain memilih model antar client, implementasi GBM juga memilih jumlah iterasi boosting. Setiap model dilatih hingga batas `max_iter`, lalu setiap prefix boosting, yaitu model yang hanya menggunakan $k$ pohon pertama, dievaluasi menggunakan validation set terpusat. Prefix dengan AUPRC tertinggi dipertahankan sebagai model terpilih dengan jumlah iterasi $k^*$ yang tidak melebihi `max_iter`. Seleksi ini dilakukan pada validation set terpusat, bukan melalui early stopping bawaan pustaka yang membentuk holdout tambahan dari data training. Prosedur yang sama diterapkan pada konfigurasi dengan dan tanpa SMOTE sehingga jumlah iterasi terpilih dapat berbeda antar konfigurasi.

FFD diimplementasikan sebagai jaringan 1D CNN, sedangkan FT-Transformer diimplementasikan sebagai tabular Transformer. Kedua model dilatih secara lokal menggunakan PyTorch, lalu parameternya diagregasi menggunakan accuracy-weighted FedAvg. Bobot setiap client dihitung dari perkalian jumlah sampel training lokal dengan AUPRC lokal, kemudian dinormalisasi terhadap jumlah bobot seluruh client. Apabila SMOTE diterapkan, jumlah sampel yang digunakan adalah jumlah setelah oversampling.

FedXGBllr diimplementasikan dengan mengacu pada baseline hfedxgboost pada repositori Flower. Pada tahap pertama, setiap client melatih sejumlah pohon XGBoost. Ensemble lokal tersebut kemudian dihimpun menjadi ensemble gabungan berukuran $M times K$, dengan $M$ sebagai jumlah pohon per-client dan $K$ sebagai jumlah client. Pada tahap kedua, output ensemble gabungan digunakan oleh jaringan 1D CNN untuk mempelajari bobot kontribusi setiap pohon. Ukuran kernel dan stride CNN ditetapkan sama dengan jumlah pohon per-client sehingga setiap langkah konvolusi mencakup seluruh pohon dari satu client. Parameter CNN dilatih secara lokal dan diagregasi menggunakan FedAvg.

Batas maksimum putaran setiap model disajikan pada @tab-3-hp-umum. Batas putaran FedXGBllr pada ULB Credit Card dan BAF berbeda dari model lainnya. Pada FedXGBllr, jumlah putaran yang dijalankan dapat lebih kecil daripada batas tersebut apabila kriteria early stopping terpenuhi. Membatasi FedXGBllr pada 20 putaran mengubah AUPRC validasi paling besar 1,3% dan tidak mengubah 5 dari 11 konfigurasi. Namun, pada ULB dan BAF kondisi Non-IID dengan SMOTE, AUPRC validasi tertinggi baru dicapai pada putaran ke-50 sehingga training kedua konfigurasi tersebut berhenti pada batas putaran.

Validation set terpusat digunakan sebagai sumber evaluasi global pada seluruh skema. Pada LR, SVM, FFD, dan FT-Transformer, AUPRC validasi digunakan untuk memantau model global, sedangkan training selalu dijalankan hingga batas putaran. Pada GBM, AUPRC validasi digunakan untuk memilih prefix boosting dan model client terbaik. Pada FedXGBllr, AUPRC validasi digunakan untuk memantau training CNN dan menentukan early stopping.

Hyperparameter ditetapkan melalui pencarian terbatas serta nilai acuan dari pustaka atau implementasi baseline. Optimasi ekstensif tidak dilakukan agar eksperimen tetap berfokus pada perbandingan konfigurasi training dan agregasi. Konfigurasi umum seluruh model disajikan pada @tab-3-hp-umum, sedangkan konfigurasi khusus setiap model disajikan pada @tab-3-6.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header(table.cell(colspan: 2)[Parameter], [Nilai]),
    table.cell(colspan: 2)[Jumlah client (K)], [5],
    table.cell(rowspan: 3)[Global rounds (R)],
    [LR, SVM, GBM, FFD, dan FT-Transformer], [20],
    [FedXGBllr pada PaySim], [20],
    [FedXGBllr pada ULB dan BAF], [50],
    table.cell(colspan: 2)[Dirichlet $alpha$], [0,5],
    table.cell(colspan: 2)[Random seed], [42],
    table.cell(rowspan: 2)[SMOTE],
    [`k_neighbors`], [5],
    [`sampling_strategy`], [0,01],
  ),
  caption: [Konfigurasi Umum Eksperimen],
) <tab-3-hp-umum>

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Model], [Parameter], [Nilai]),
    table.cell(rowspan: 3)[Logistic Regression (LR)],
    [Local epochs (E)], [1],
    [C], [1,0],
    [max_iter], [1000],

    table.cell(rowspan: 8)[Support Vector Machine (SVM, SGDClassifier)],
    [Local epochs (E)], [1],
    [max_iter (epoch SGD per putaran)], [5],
    [alpha (regularisasi L2)], [0,0001],
    [loss], [hinge (linear SVM)],
    [average], [True (averaged SGD)],
    [learning_rate], [constant dalam satu putaran, $eta_r$ sesuai @eq-svm-lr],
    [Kandidat $eta_0$], [0,0001; 0,001; 0,01; 0,1 (perluasan: 0,00001 atau 1)],
    [Kandidat $delta$], [0; 0,1; 0,5 (perluasan: 2,5)],

    table.cell(rowspan: 4)[Gradient Boosting Machine (GBM, HistGBM)],
    [max_iter (n_estimators)], [100],
    [learning_rate], [0,1],
    [max_depth], [6],
    [Seleksi iterasi], [Validation set (prefix pemaksimum AUPRC, $k^* lt.eq 100$)],

    table.cell(rowspan: 3)[FFD (1D CNN)],
    [Local epochs (E)], [5],
    [batch_size], [80],
    [learning rate], [0,01],

    table.cell(rowspan: 4)[FT-Transformer],
    [Local epochs (E)], [3],
    [d_model / nhead / num_layers], [64 / 4 / 2],
    [dim_feedforward / dropout], [256 / 0,1],
    [batch_size / learning rate / weight_decay], [64 / 0,001 / 0,0001],

    table.cell(rowspan: 8)[FedXGBllr],
    [Jumlah pohon per-client], [50],
    [XGBoost: max_depth / learning_rate], [6 / 0,1],
    [XGBoost: subsample / alpha / gamma], [0,8 / 5 / 5],
    [XGBoost: base_score], [0,5],
    [1D CNN kernel_size (= stride)], [sama dengan jumlah pohon per-client (50)],
    [1D CNN learning rate], [0,0005],
    [Iterasi CNN per putaran], [50],
    [Early stopping (patience)], [10 putaran],
  ),
  caption: [Konfigurasi Hyperparameter Eksperimen per Model],
) <tab-3-6>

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

=== Implementasi Modul Evaluasi dan SHAP

Evaluasi dilakukan terhadap model akhir, yaitu model global pada putaran terakhir yang dijalankan. Model yang sama digunakan untuk evaluasi performa dan analisis SHAP. Seluruh model pada dataset yang sama dievaluasi menggunakan test set dan prosedur perhitungan yang seragam. Metrik performa dihitung sesuai rancangan pada Subbab 3.3.5.

Sebagai analisis pendukung, lingkungan lokal sampel minoritas pada training set diperiksa sebelum SMOTE diterapkan. Setiap sampel minoritas dikelompokkan berdasarkan jumlah sampel minoritas di antara lima tetangga terdekatnya, tanpa menghitung sampel itu sendiri. Sampel dengan empat atau lima tetangga minoritas dikategorikan safe, dua atau tiga borderline, satu rare, dan tanpa tetangga minoritas outlier. Secara intuitif, sampel safe berada di tengah kelompok fraud lain, sedangkan sampel outlier dikelilingi oleh transaksi sah. Jarak dihitung menggunakan jarak Euclidean pada ruang fitur hasil preprocessing. Pada ULB Credit Card dan BAF, tetangga dicari pada seluruh training set, sedangkan pada PaySim digunakan subsampel acak sebanyak 500.000 baris karena ukuran datanya yang besar. Hasil analisis ini digunakan untuk membantu menjelaskan karakteristik data dengan tetap mempertimbangkan pengaruh preprocessing dan cakupan tetangga yang digunakan.

Analisis SHAP diimplementasikan sesuai rancangan pada Subbab 3.3.5. Background data setiap client diambil tanpa pengembalian dari data training lokal setelah class imbalance handling. Pada KernelSHAP, 100 sampel background tersebut diringkas menjadi 10 sentroid menggunakan k-means. Explanation data diambil sesuai rasio fraud pada test set dengan ketentuan sedikitnya terdapat satu sampel fraud.

KernelSHAP pada FFD, FT-Transformer, dan FedXGBllr dijalankan dengan 500 koalisi, yaitu 500 kombinasi fitur yang dievaluasi untuk mengestimasi nilai SHAP, tanpa seleksi fitur otomatis. Pada FedXGBllr, ensemble pohon dan jaringan CNN dijelaskan sebagai satu fungsi. Hal ini dilakukan karena CNN pada FedXGBllr mengandung fungsi aktivasi ReLU yang bersifat non-linear. Akibatnya, nilai SHAP model gabungan tidak dapat diperoleh hanya dengan menjumlahkan nilai SHAP setiap pohon secara berbobot.

Pengulangan KernelSHAP dengan dua seed koalisi, perhitungan ukuran kesepakatan antar client, pengujian berbasis enumerasi perfect matching, dan uji Wilcoxon dijalankan sesuai rancangan pada Subbab 3.3.5.

= HASIL DAN PEMBAHASAN

Penelitian dilakukan sebanyak 108 sel yang terdiri atas 3 dataset, 6 model, 3 kondisi
partisi, dan 2 kondisi penanganan class imbalance. Dari 108 sel tersebut, 12 di
antaranya tidak dijalankan sehingga menyisakan 96 sel yang dieksekusi. Sel-sel yang
tidak dijalankan merupakan sel dengan penanganan class imbalance pada dataset BAF
dalam kondisi terpusat dan partisi IID. Hal ini disebabkan oleh rasio fraud dataset yang lebih tinggi (1,1%) daripada syarat yang ditetapkan penelitian ini untuk
dilakukan penanganan class imbalance (1%). Adapun salah satu metrik penilaian yang
digunakan dalam penelitian ini, yaitu AUPRC dapat memiliki makna berbeda antar
dataset karena masing-masing memiliki batas bawah yang berbeda sesuai dengan rasio fraud awal dataset, yakni 0,00129 pada PaySim, 0,00173 pada ULB, dan 0,01103 pada
BAF @saito2015.

Seluruh model pada dataset yang sama menggunakan representasi fitur yang sama
setelah preprocessing, yaitu 13 fitur pada PaySim, 30 fitur pada ULB, dan 55 fitur
pada BAF. @tab-4-fitur-paysim dan @tab-4-fitur-baf menyajikan lima fitur yang paling sering termasuk lima fitur dengan rata-rata nilai SHAP terbesar pada keenam model dalam kondisi IID dan Non-IID tanpa SMOTE, sedangkan daftar fitur lengkap disajikan pada lampiran. Adapun seluruh fitur ULB beserta tipe datanya disajikan pada @tab-4-fitur-ulb.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto),
    table.header([Fitur], [Tipe data], [Deskripsi]),
    [`errorBalanceOrig`], [Numerik], [Selisih antara perubahan saldo pengirim dan nominal transaksi; bernilai nol pada transaksi yang tercatat wajar],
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

== Perbandingan Performa Antar Paradigma Agregasi

=== Performa AUPRC dan Recall\@5%FPR Antar Dataset dan Kondisi

Perbandingan performa antar paradigma agregasi dinilai menggunakan dua metrik
penilaian yaitu AUPRC yang menilai performa model secara keseluruhan serta
Recall\@5%FPR yang mengukur proporsi kasus fraud yang berhasil dideteksi ketika
tingkat false positive rate dibatasi maksimal 5% atau dengan kata lain yang menilai
kemampuan model mendeteksi fraud pada satu kondisi operasional tertentu.

Sebagaimana dijelaskan pada awal bab ini, nilai AUPRC antar dataset tidak dapat langsung dibandingkan karena masing-masing dataset memiliki rasio fraud dan batas bawah AUPRC yang berbeda. Oleh karena itu, @fig-4-auprc-boxplot menyajikan distribusi nilai AUPRC seluruh konfigurasi pada masing-masing dataset untuk memberikan gambaran yang lebih umum mengenai variasi hasil yang diperoleh.

#figure(
  image("resources/fig-4-auprc-boxplot.png"),
  caption: [Distribusi AUPRC test seluruh konfigurasi per dataset],
) <fig-4-auprc-boxplot>

Berdasarkan @fig-4-auprc-boxplot, PaySim menunjukkan rentang hasil yang paling
lebar, dengan nilai AUPRC pada beberapa konfigurasi mendekati 1,0, tetapi juga
mengalami penurunan hingga sekitar 0,3 pada konfigurasi tertentu. ULB menunjukkan
hasil yang relatif lebih konsisten dengan sebagian besar nilai AUPRC berada pada
kisaran 0,7–0,8. Sementara itu, BAF memiliki nilai AUPRC yang secara numerik
lebih rendah dan terkonsentrasi pada kisaran 0,1–0,17. Perbedaan tersebut tidak
secara langsung menunjukkan bahwa suatu dataset lebih mudah atau lebih sulit
dibandingkan dataset lainnya hanya berdasarkan nilai AUPRC, tetapi menunjukkan
bahwa karakteristik data dan tingkat kesulitan deteksi fraud pada masing-masing
dataset menghasilkan pola performa yang berbeda.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto),
    table.header([Model], [Terpusat], [Non-IID], [IID]),
    [LR], [0,750], [0,757], [0,757],
    [SVM], [0,784], [0,743], [0,741],
    [GBM], [0,761], [0,726], [0,698],
    [FFD], [0,788], [0,816], [0,795],
    [FT-Transformer], [0,774], [0,820], [0,809],
    [FedXGBllr], [—], [0,783], [0,788],
    [XGBoost], [0,838], [—], [—],
  ),
  caption: [AUPRC test pada ULB tanpa SMOTE],
) <tab-4-auprc-ulb>

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto),
    table.header([Model], [Terpusat], [Non-IID], [IID]),
    [LR], [0,144], [0,139], [0,144],
    [SVM], [0,144], [0,119], [0,085],
    [GBM], [0,161], [0,162], [0,137],
    [FFD], [0,159], [0,157], [0,159],
    [FT-Transformer], [0,169], [0,166], [0,166],
    [FedXGBllr], [—], [0,152], [0,148],
    [XGBoost], [0,157], [—], [—],
  ),
  caption: [AUPRC test pada BAF tanpa SMOTE],
) <tab-4-auprc-baf>

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto),
    table.header([Model], [Terpusat], [Non-IID], [IID]),
    [LR], [0,603], [0,601], [0,612],
    [SVM], [0,605], [0,577], [0,311],
    [GBM], [0,996], [0,996], [0,995],
    [FFD], [0,745], [0,647], [0,750],
    [FT-Transformer], [0,830], [0,752], [0,884],
    [FedXGBllr], [—], [0,995], [0,996],
    [XGBoost], [0,985], [—], [—],
  ),
  caption: [AUPRC test pada PaySim tanpa SMOTE],
) <tab-4-auprc-paysim>

Arah perubahan performa dari kondisi terpusat ke kondisi federated berbeda antar model dan dataset. @tab-4-auprc-ulb, @tab-4-auprc-baf, dan @tab-4-auprc-paysim menyajikan hasil AUPRC pada dataset ULB, BAF, dan PaySim secara berurutan. Penurunan yang konsisten pada model deep learning hanya terjadi pada PaySim kondisi Non-IID, yaitu FFD dari 0,745 menjadi 0,647 dan FT-Transformer dari 0,830 menjadi 0,752, sedangkan pada kondisi IID keduanya justru meningkat. Sebaliknya, pada ULB, FFD dan FT-Transformer meningkat pada kedua kondisi federated, yaitu FFD dari 0,788 menjadi 0,795–0,816 dan FT-Transformer dari 0,774 menjadi 0,809–0,820. Pada dataset yang sama, model berbasis tree justru menurun. GBM turun dari 0,761 menjadi 0,698–0,726, sedangkan FedXGBllr mencapai 0,783–0,788 dibandingkan XGBoost terpusat sebesar 0,838. Adapun pada PaySim, kedua model berbasis tree bertahan pada 0,995–0,996. Pada BAF, perubahan FFD, FT-Transformer, dan kedua model berbasis tree tidak melebihi 0,01, kecuali GBM pada kondisi IID yang turun dari 0,161 menjadi 0,137. Selisih terbesar antara AUPRC model federated terbaik dan model terpusat terbaik terjadi pada ULB, yaitu 2,2% (0,820 dibandingkan 0,838). Maka dari itu, efek federated terhadap performa dapat dipahami bergantung pada interaksi beberapa variabel sekaligus, yakni model dan dataset yang digunakan serta kondisi partisinya.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto),
    table.header([Model], [Terpusat], [Non-IID], [IID]),
    [LR], [0,878], [0,878], [0,878],
    [SVM], [0,878], [0,892], [0,892],
    [GBM], [0,851], [0,824], [0,770],
    [FFD], [0,865], [0,865], [0,865],
    [FT-Transformer], [0,878], [0,878], [0,878],
    [FedXGBllr], [—], [0,851], [0,878],
    [XGBoost], [0,892], [—], [—],
  ),
  caption: [Recall\@5%FPR test pada ULB tanpa SMOTE],
) <tab-4-rfpr-ulb>

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto),
    table.header([Model], [Terpusat], [Non-IID], [IID]),
    [LR], [0,528], [0,521], [0,527],
    [SVM], [0,524], [0,477], [0,404],
    [GBM], [0,563], [0,560], [0,519],
    [FFD], [0,544], [0,548], [0,551],
    [FT-Transformer], [0,564], [0,569], [0,565],
    [FedXGBllr], [—], [0,533], [0,538],
    [XGBoost], [0,545], [—], [—],
  ),
  caption: [Recall\@5%FPR test pada BAF tanpa SMOTE],
) <tab-4-rfpr-baf>

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto),
    table.header([Model], [Terpusat], [Non-IID], [IID]),
    [LR], [0,919], [0,933], [0,922],
    [SVM], [0,932], [0,907], [0,571],
    [GBM], [0,999], [0,999], [0,996],
    [FFD], [0,945], [0,877], [0,957],
    [FT-Transformer], [0,997], [0,994], [0,996],
    [FedXGBllr], [—], [0,996], [0,996],
    [XGBoost], [0,996], [—], [—],
  ),
  caption: [Recall\@5%FPR test pada PaySim tanpa SMOTE],
) <tab-4-rfpr-paysim>

Adapun @tab-4-rfpr-ulb, @tab-4-rfpr-baf, dan @tab-4-rfpr-paysim menyajikan hasil
Recall\@5%FPR pada dataset ULB, BAF, dan PaySim secara berurutan. Apabila dilihat
antar dataset, kesenjangan performa antara dataset BAF dengan dataset ULB dan
PaySim yang sangat besar pada metrik AUPRC menjadi berkurang pada metrik
Recall\@5%FPR di mana pada dataset BAF nilai yang diperoleh secara rata-rata masih
sekitar 0,5 pada metrik Recall\@5%FPR menunjukkan kelayakan yang masih memadai
dalam hal fraud detection.

Kedua metrik baik AUPRC dan Recall\@5%FPR secara umum menunjukkan karakteristik
yang sama dalam menilai performa masing-masing sel. Perbedaan antar kedua metrik
ini terjadi ketika nilai AUPRC buruk tetapi kemampuan deteksi masih memadai, yang ditandai oleh nilai Recall\@5%FPR yang cukup baik. Hal ini dapat terjadi
karena kombinasi antara model dan dataset dapat menghasilkan nilai keseluruhan yang
baik namun buruk pada wilayah presisi tinggi atau sebaliknya. Oleh karena perbedaan ini, kedua metrik digunakan secara berdampingan.

=== Performa Antar Paradigma Agregasi

Paradigma tree ensemble aggregation pada model FedXGBllr menunjukkan performa yang lebih baik daripada performa paradigma agregasi FedAvg pada model parametrik LR dan SVM. @tab-4-best-fl merangkum AUPRC federated terbaik setiap model beserta kondisi yang menghasilkannya. Performa terbaik AUPRC LR dan SVM pada PaySim diraih pada nilai 0,656 dan 0,632 dalam kondisi IID dengan SMOTE sedangkan FedXGBllr pada PaySim mencapai 0,996 pada kondisi IID dan 0,995 pada kondisi Non-IID. Adapun pada ULB, performa terbaik LR dan SVM diraih pada nilai 0,772 dengan SMOTE dan 0,743 tanpa SMOTE, sedangkan performa terbaik FedXGBllr diraih pada nilai 0,816 dengan SMOTE. FedXGBllr secara keseluruhan memiliki performa AUPRC lebih baik daripada performa paradigma agregasi FedAvg.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto),
    table.header([Paradigma agregasi], [Model], [ULB], [BAF], [PaySim]),
    table.cell(rowspan: 2)[FedAvg], [LR], [0,772 (Non-IID, SMOTE)], [0,144 (IID)], [0,656 (IID, SMOTE)],
    [SVM], [0,743 (Non-IID)], [0,119 (Non-IID)], [0,632 (IID, SMOTE)],
    [Best-model selection], [GBM], [0,827 (Non-IID, SMOTE)], [0,162 (Non-IID)], [0,996 (Non-IID)],
    table.cell(rowspan: 2)[Accuracy-weighted FedAvg], [FFD], [0,819 (Non-IID, SMOTE)], [0,159 (IID)], [0,833 (IID, SMOTE)],
    [FT-Transformer], [0,836 (IID, SMOTE)], [0,166 (IID)], [0,925 (IID, SMOTE)],
    [Tree ensemble aggregation], [FedXGBllr], [0,816 (IID, SMOTE)], [0,152 (Non-IID)], [0,996 (IID, SMOTE)],
  ),
  caption: [AUPRC test federated terbaik setiap model beserta kondisinya],
) <tab-4-best-fl>

Paradigma agregasi accuracy-weighted FedAvg pada model deep learning, yaitu FFD dan
FT-Transformer apabila dibandingkan dengan model FedXGBllr memiliki karakteristik yang
berbeda. Model deep learning seperti FFD dan FT-Transformer menunjukkan performa AUPRC yang lebih baik
daripada model FedXGBllr pada kondisi partisi data IID tanpa SMOTE di BAF dan ULB. Hal ini ditunjukkan oleh
perolehan nilai 0,159 dan 0,166 oleh model FFD dan FT-Transformer dibandingkan nilai 0,148
oleh model FedXGBllr pada dataset BAF kondisi partisi IID. Berbeda halnya pada
kondisi partisi data Non-IID, penurunan performa yang cukup besar dialami oleh
model deep learning dengan nilai 0,046 dan 0,049 pada model FFD dan FT-Transformer
dibandingkan nilai 0,140 pada model FedXGBllr pada dataset BAF dengan kondisi
partisi Non-IID dengan SMOTE. Hal yang serupa terjadi pada dataset PaySim dengan
kondisi partisi Non-IID tanpa SMOTE di mana model deep learning memperoleh nilai 0,647 dan
0,752 pada model FFD dan FT-Transformer dibandingkan nilai 0,995 pada model FedXGBllr. @tab-4-dl-fx merangkum AUPRC ketiga model pada seluruh kondisi federated beserta penurunan terbesar AUPRC dari kondisi IID ke Non-IID. Hasil
ini menunjukkan model deep learning yang pada kondisi tertentu dapat menghasilkan performa
lebih baik daripada model FedXGBllr namun juga memiliki ketahanan yang buruk di
kondisi lain terutama pada partisi Non-IID di mana FedXGBllr masih dapat
mempertahankan performanya.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    table.header([Dataset], [Model], [IID tanpa SMOTE], [IID SMOTE],
      [Non-IID tanpa SMOTE], [Non-IID SMOTE], [$Delta$ penurunan terbesar]),
    table.cell(rowspan: 3)[ULB], [FFD], [0,795], [0,804], [0,816], [0,819], [—],
    [FT-Transformer], [0,809], [*0,836*], [0,820], [*0,815*], [−2,5%],
    [FedXGBllr], [0,788], [*0,816*], [0,783], [*0,806*], [−1,3%],
    table.cell(rowspan: 3)[BAF], [FFD], [*0,159*], [—], [0,157], [*0,046*], [−71,3%],
    [FT-Transformer], [*0,166*], [—], [0,166], [*0,049*], [−70,8%],
    [FedXGBllr], [*0,148*], [—], [0,152], [*0,140*], [−5,1%],
    table.cell(rowspan: 3)[PaySim], [FFD], [0,750], [*0,833*], [0,647], [*0,663*], [−20,4%],
    [FT-Transformer], [0,884], [*0,925*], [0,752], [*0,714*], [−22,8%],
    [FedXGBllr], [0,996], [*0,996*], [0,995], [*0,995*], [−0,1%],
  ),
  caption: [AUPRC test FFD, FT-Transformer, dan FedXGBllr pada setiap kondisi federated],
) <tab-4-dl-fx>

Secara keseluruhan, performa antar paradigma agregasi bergantung pada karakteristik dataset, distribusi data, dan metrik penilaian yang digunakan. FedXGBllr dengan tree ensemble aggregation mengungguli LR dan SVM dengan FedAvg pada ketiga dataset. Pada BAF, FedXGBllr masih berada di bawah capaian terbaik GBM, FFD, dan FT-Transformer. Pada ULB, FedXGBllr berada di bawah GBM dan FT-Transformer, sedangkan dengan FFD hampir setara, yaitu 0,816 dan 0,819. Di sisi lain, FFD dan FT-Transformer dengan accuracy-weighted FedAvg memiliki ketahanan yang buruk terhadap partisi data Non-IID pada PaySim dan pada BAF dengan SMOTE, sedangkan FedXGBllr masih dapat mempertahankan performanya pada kondisi tersebut.

=== Analisis Performa pada Dataset BAF

Berdasarkan hasil penelitian, performa AUPRC pada dataset BAF berada di bawah
performa AUPRC pada kedua dataset lainnya, yaitu PaySim dan ULB di mana nilai
terbaik AUPRC pada dataset BAF adalah 0,169 dibandingkan dengan nilai terbaik AUPRC
PaySim dan ULB, yaitu 0,997 dengan SMOTE dan 0,838. Apabila mempertimbangkan batas bawah
tiap-tiap dataset, maka diperoleh BAF dengan nilai terbaik 15 kali batas bawah
dibandingkan dengan PaySim dengan nilai terbaik 773 kali batas bawah dengan SMOTE dan ULB dengan
nilai terbaik 484 kali batas bawah. #cite(<dong2026fcorr>, form: "prose") memperoleh
hasil AUPRC pada dataset BAF yang sama sebagaimana disajikan pada @tab-4-baf-auprc-bench.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto),
    table.header([Studi], [Model], [AUPRC], [Keterangan]),
    table.cell(rowspan: 6)[#cite(<dong2026fcorr>, form: "prose")],
    [TabTransformer], [0,1080], [terpusat],
    [FFN], [0,1234], [terpusat],
    [LightGBM], [0,1442], [terpusat],
    [FCorrTransformer], [0,1458], [terpusat],
    [FT-Transformer + CAR], [0,1602], [terpusat],
    [FT-Transformer], [0,1607], [terpusat],
    table.cell(rowspan: 7)[Penelitian ini],
    [FT-Transformer], [*0,1663*], [federated, IID],
    [GBM], [0,1620], [federated, Non-IID ($alpha$ = 0,5)],
    [FFD], [0,1592], [federated, IID],
    [FedXGBllr], [0,1515], [federated, Non-IID ($alpha$ = 0,5)],
    [LR], [0,1440], [federated, IID],
    [SVM], [0,1194], [federated, Non-IID ($alpha$ = 0,5)],
    [XGBoost], [0,1569], [n/a (terpusat)],
  ),
  caption: [Perbandingan AUPRC test pada BAF Base],
) <tab-4-baf-auprc-bench>

Nilai AUPRC pada dataset BAF terbaik penelitian ini dihasilkan oleh model FT-Transformer
yaitu 0,169 pada kondisi terpusat dan 0,166 pada kondisi federated IID
maupun Non-IID. Adapun pada dataset yang sama, #cite(<dong2026fcorr>, form: "prose")
memperoleh nilai AUPRC 0,1607 dengan model FT-Transformer pada kondisi
terpusat. Hal ini
menunjukkan bahwa performa pada kondisi federated belum tentu lebih buruk daripada
performa pada kondisi terpusat dan juga performa federated tidak hanya
bergantung pada kondisi partisi. Selain itu, perbandingan ini menunjukkan bahwa
performa pada dataset BAF yang lebih buruk daripada dataset lainnya memang
merupakan tantangan dari dataset BAF itu sendiri.

Hasil ini sekilas tampak bertolak belakang dengan fakta bahwa dataset BAF memiliki rasio fraud yang paling tinggi di antara dataset lainnya dalam penelitian ini. Nilai rasio fraud dataset BAF adalah 1,1% dibandingkan nilai rasio fraud dataset ULB
sebesar 0,173% yang berarti nilai rasio fraud BAF adalah 6,4 kali lebih besar
daripada ULB. Namun, hasil performa AUPRC yang diperoleh menunjukkan dataset BAF
mencapai 15 kali batas bawah dibandingkan ULB yang mencapai 484 kali batas bawah.
Perbedaan ini dapat dijelaskan oleh separabilitas kelas. Meskipun kelas minoritas
BAF banyak, sebagian besar sampelnya merupakan outlier sehingga tidak membentuk
pola yang bermakna. Analisis ini didukung oleh bukti berupa
tipologi sampel minoritas sebagaimana pada @fig-typology dan @tab-typology @napierala2016types.

#figure(
  image("resources/fig-4-2-minority-typology.png"),
  caption: [Distribusi tipe sampel minoritas (k = 5 tetangga terdekat) per dataset.],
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

== Pengaruh Heterogenitas Distribusi Data dan Penanganan Class Imbalance

=== Pengaruh Heterogenitas Distribusi Data tanpa SMOTE

Analisis pengaruh heterogenitas distribusi data dilakukan pada penelitian tanpa
SMOTE terlebih dahulu agar dampak heterogenitas dapat ditangkap secara
terisolasi. Dalam hal ini, perbandingan dilakukan pada @tab-4-auprc-ulb, @tab-4-auprc-baf,
dan @tab-4-auprc-paysim kolom IID dan Non-IID.
Perbandingan ini menunjukkan bahwa heterogenitas distribusi data tidak secara
langsung menurunkan performa bahkan dalam beberapa kondisi justru sebaliknya.
Ringkasan kedua kolom tersebut disajikan pada @tab-4-iid-noniid.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto),
    table.header([Dataset], [Model], [IID], [Non-IID],
      [$Delta$ Non-IID]),
    table.cell(rowspan: 6)[ULB],
    [LR], [0,757], [0,757], [+0,1%],
    [SVM], [0,741], [0,743], [+0,2%],
    [GBM], [0,698], [0,726], [+4,0%],
    [FFD], [0,795], [0,816], [+2,5%],
    [FT-Transformer], [0,809], [0,820], [+1,3%],
    [FedXGBllr], [0,788], [0,783], [−0,6%],
    table.cell(rowspan: 6)[BAF],
    [LR], [0,144], [0,139], [−3,1%],
    [SVM], [0,085], [0,119], [+40,8%],
    [GBM], [0,137], [0,162], [+18,1%],
    [FFD], [0,159], [0,157], [−1,4%],
    [FT-Transformer], [0,166], [0,166], [−0,4%],
    [FedXGBllr], [0,148], [0,152], [+2,4%],
    table.cell(rowspan: 6)[PaySim],
    [LR], [0,612], [0,601], [−1,9%],
    [SVM], [0,311], [0,577], [+85,4%],
    [GBM], [0,995], [0,996], [+0,1%],
    [FFD], [0,750], [0,647], [−13,7%],
    [FT-Transformer], [0,884], [0,752], [−14,9%],
    [FedXGBllr], [0,996], [0,995], [−0,1%],
  ),
  caption: [Perbandingan AUPRC test kondisi IID dan Non-IID tanpa SMOTE],
) <tab-4-iid-noniid>

Arah pengaruh heterogenitas distribusi data berbeda antar model dan dataset. SVM meningkat tajam pada kondisi Non-IID di BAF dan PaySim, yaitu sebesar 40,8% dan 85,4%, sedangkan GBM meningkat sebesar 4,0% pada ULB dan 18,1% pada BAF. Sebaliknya, LR menurun pada BAF dan PaySim sebesar 3,1% dan 1,9%. Pada ULB, perubahan LR, SVM, dan FedXGBllr tidak melebihi 0,6% sehingga tidak menunjukkan arah yang jelas. FedXGBllr relatif stabil pada ketiga dataset dengan perubahan terbesar berupa peningkatan 2,4% pada BAF. Adapun model deep learning menunjukkan arah yang mengikuti dataset. FFD dan FT-Transformer meningkat pada ULB sebesar 2,5% dan 1,3%, tetapi menurun pada BAF dan PaySim.

Pengaruh paling besar terhadap performa AUPRC ditunjukkan pada dataset PaySim, yaitu peningkatan performa model SVM dari 0,311 dalam kondisi IID menjadi 0,577 dalam kondisi Non-IID. Sebaliknya, penurunan terbesar dialami FT-Transformer pada PaySim, yaitu dari 0,884 dalam kondisi IID menjadi 0,752 dalam kondisi Non-IID atau turun 14,9%, diikuti FFD pada dataset yang sama yang turun 13,7%. Maka dari itu, pengaruh heterogenitas distribusi data bergantung pada variabel lain dan tidak hanya dirinya sendiri. Arah dari pengaruh heterogenitas distribusi data dipengaruhi oleh model dan agregasi yang digunakan serta pola distribusi data tiap client.

=== Pengaruh Penanganan Class Imbalance dengan SMOTE

Pengaruh SMOTE pada kondisi partisi data IID secara keseluruhan memberikan efek
positif terhadap performa AUPRC pada kedua dataset ULB dan PaySim dengan seluruh
model kecuali model SVM pada dataset ULB yang mengalami penurunan
performa sekitar 1,0% dan FedXGBllr pada dataset PaySim yang tidak berubah setelah SMOTE. Peningkatan performa AUPRC paling besar
sebesar 103,2% setelah SMOTE dialami pada dataset PaySim dengan model SVM. Tidak
ada model atau agregasi tertentu yang memperoleh peningkatan yang lebih besar.
Besar pengaruh SMOTE dalam kondisi IID cenderung bergantung pada performa awal sebelum SMOTE
dan bukan bergantung pada model atau agregasi. Hasil ini menunjukkan bahwa dalam
kondisi IID di mana distribusi data tiap client homogen, penanganan class imbalance
dengan SMOTE umumnya memberikan pengaruh positif. @tab-4-iid-smote menunjukkan efek
SMOTE pada kondisi IID untuk dataset ULB dan PaySim.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto),
    table.header([Dataset], [Model], [IID tanpa SMOTE], [IID SMOTE],
      [$Delta$ SMOTE (IID)]),
    table.cell(rowspan: 6)[ULB],
    [LR], [0,757], [0,767], [+1,3%],
    [SVM], [0,741], [0,734], [−1,0%],
    [GBM], [0,698], [0,811], [+16,3%],
    [FFD], [0,795], [0,804], [+1,1%],
    [FT-Transformer], [0,809], [0,836], [+3,3%],
    [FedXGBllr], [0,788], [0,816], [+3,6%],
    table.cell(rowspan: 6)[PaySim],
    [LR], [0,612], [0,656], [+7,1%],
    [SVM], [0,311], [0,632], [+103,2%],
    [GBM], [0,995], [0,996], [+0,1%],
    [FFD], [0,750], [0,833], [+11,1%],
    [FT-Transformer], [0,884], [0,925], [+4,6%],
    [FedXGBllr], [0,996], [0,996], [0,0%],
  ),
  caption: [Efek SMOTE terhadap AUPRC pada kondisi IID untuk dataset ULB dan PaySim],
) <tab-4-iid-smote>

Pada kondisi data Non-IID, pengaruh SMOTE beragam untuk dataset PaySim dan ULB
di mana SMOTE cenderung memberikan efek positif untuk dataset ULB dan sebaliknya
cenderung memberikan efek negatif untuk dataset PaySim. Adapun SMOTE secara
menyeluruh memberikan efek negatif untuk dataset BAF. Kecuali untuk model GBM
yang tidak terpengaruh oleh efek SMOTE karena client yang terpilih sebagai model
global tidak menerima sampel sintetis, model lainnya mengalami penurunan performa
akibat SMOTE. Efek negatif SMOTE pada dataset BAF pun beragam namun efeknya dapat
dikelompokkan per paradigma agregasi. @tab-4-baf-smote menyajikan efek SMOTE pada
kondisi Non-IID untuk dataset BAF dikelompokkan menurut paradigma agregasi.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto),
    table.header([Paradigma agregasi], [Model], [Tanpa SMOTE],
      [SMOTE], [$Delta$]),
    [Best-model selection], [GBM], [0,162], [0,162], [0,0%],
    [Tree ensemble aggregation], [FedXGBllr], [0,152], [0,140], [−7,3%],
    table.cell(rowspan: 2)[FedAvg],
    [LR], [0,139], [0,097], [−30,5%],
    [SVM], [0,119], [0,081], [−31,9%],
    table.cell(rowspan: 2)[Accuracy-weighted FedAvg],
    [FFD], [0,157], [0,046], [−70,9%],
    [FT-Transformer], [0,166], [0,049], [−70,7%],
  ),
  caption: [Efek SMOTE terhadap AUPRC pada kondisi Non-IID untuk dataset BAF],
) <tab-4-baf-smote>

Model GBM dengan agregasi best-model selection tidak mengalami penurunan performa
setelah SMOTE. Tree ensemble aggregation mengalami penurunan 7,3% yang
merupakan penurunan terkecil di antara agregasi lainnya. Model-model parametrik LR
dan SVM dengan agregasi FedAvg masing-masing mengalami penurunan 30,5% dan 31,9%.
Adapun model deep learning FFD dan FT-Transformer dengan agregasi accuracy-weighted FedAvg
mengalami penurunan paling besar yaitu 70,9% dan 70,7%. Urutan efek negatif
SMOTE terhadap kelompok agregasi ini sama apabila diukur dengan metrik
Recall\@5%FPR sebagaimana pada @tab-4-baf-smote-rfpr. Hal ini menunjukkan bahwa
efek SMOTE juga bergantung pada agregasi model Federated Learning.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto),
    table.header([Paradigma agregasi], [Model], [Tanpa SMOTE],
      [SMOTE], [$Delta$]),
    [Best-model selection], [GBM], [0,560], [0,560], [0,0%],
    [Tree ensemble aggregation], [FedXGBllr], [0,533], [0,515], [−3,3%],
    table.cell(rowspan: 2)[FedAvg],
    [LR], [0,521], [0,430], [−17,3%],
    [SVM], [0,477], [0,389], [−18,5%],
    table.cell(rowspan: 2)[Accuracy-weighted FedAvg],
    [FFD], [0,548], [0,256], [−53,2%],
    [FT-Transformer], [0,569], [0,302], [−47,0%],
  ),
  caption: [Efek SMOTE terhadap Recall\@5%FPR pada kondisi Non-IID untuk dataset BAF],
) <tab-4-baf-smote-rfpr>

=== Analisis Pengaruh Kumulatif Heterogenitas Distribusi Data dan Penanganan Class Imbalance

Pengaruh heterogenitas distribusi data dan penanganan class imbalance tidaklah
berdiri sendiri melainkan pengaruh keduanya bergantung pada interaksi yang terjadi.
Pengaruh heterogenitas distribusi data sendiri tidak selalu menurunkan performa
justru dalam beberapa kondisi sebaliknya. Adapun pengaruh penanganan class
imbalance dengan SMOTE bergantung pada kondisi oversampling yang terjadi. Maka dari
itu, efek yang terjadi pada performa bergantung pada interaksi kedua variabel dan
bukan hanya salah satu saja.

Interaksi antara kedua variabel ini dimulai ketika heterogenitas data terjadi dalam
kondisi Non-IID sehingga suatu client menerima sedikit kelas minoritas atau
imbalance yang ekstrem. Kemudian proses penanganan class imbalance dengan SMOTE
menghasilkan data sintetis dari sedikit data minoritas tersebut. Hal ini kemudian
menghasilkan performa metrik lokal yang sangat baik dan proses agregasi
menggabungkannya dengan model global yang pada akhirnya dampaknya terlihat pada
performa metrik global.

Besarnya dampak tersebut juga kemudian bergantung pada variabel lain, terutama paradigma agregasi model. Hal ini yang menyebabkan perbedaan penurunan performa AUPRC
pada kondisi Non-IID untuk dataset BAF per paradigma agregasi. Penurunan terburuk
sekitar 70% terjadi pada model dengan paradigma agregasi accuracy-weighted FedAvg
karena client lokal dengan imbalance ekstrem yang telah mengalami oversampling oleh
SMOTE menghasilkan performa lokal yang sangat baik sehingga bobotnya menjadi besar
dalam agregasi ini. Hal ini pada akhirnya bersifat menyesatkan dan menghasilkan
performa global yang buruk. Maka dari itu, dalam Federated Learning, penanganan
class imbalance tidak terlepas dari distribusi data dan juga paradigma agregasi yang digunakan.

== Interpretabilitas Model <sec-hasil-rq3>

=== Perbandingan Konsistensi Interpretasi Antar Model

Hasil penelitian menunjukkan bahwa model parametrik LR dan SVM cenderung
menghasilkan interpretasi yang lebih konsisten antar client dibandingkan model
lainnya pada kumpulan konfigurasi yang dievaluasi. Namun, konsistensi tersebut
tidak membentuk urutan yang selalu sama pada seluruh dataset. Model berbasis tree
maupun deep learning juga dapat menghasilkan kesamaan interpretasi yang tinggi
tetapi memiliki variasi yang lebih besar pada kondisi tertentu.
@fig-4-rq3-spearman dan @fig-4-rq3-weighted menyajikan sebaran korelasi
peringkat tanpa bobot dan berbobot antar client untuk setiap model.

#figure(
  image("resources/fig-4-rq3-spearman-boxplot.png"),
  caption: [Korelasi peringkat tanpa bobot antar client],
) <fig-4-rq3-spearman>

#figure(
  image("resources/fig-4-rq3-weighted-boxplot.png"),
  caption: [Korelasi peringkat berbobot antar client],
) <fig-4-rq3-weighted>

Model LR dan SVM memperoleh median korelasi peringkat berbobot sebesar 0,9845 dan 0,9895, diikuti GBM sebesar 0,9774. Adapun FFD, FT-Transformer, dan FedXGBllr memperoleh median sebesar 0,9665, 0,9588, dan 0,9704. Nilai tersebut menunjukkan bahwa secara umum urutan kepentingan fitur masih memiliki kesamaan yang tinggi antar client. Namun, median yang tinggi belum menggambarkan seluruh kondisi sebagaimana terlihat pada FT-Transformer yang memiliki rentang dari 0,7357 hingga 0,9950. Maka dari itu, karakteristik interpretabilitas perlu dilihat bersama dengan variasinya antar dataset dan kondisi partisi.

Kesamaan lima fitur terpenting menunjukkan pola yang searah pada kelompok LR,
SVM, dan GBM. Rata-rata indeks Kuncheva mencapai 0,943 pada SVM, 0,911 pada LR,
dan 0,822 pada GBM. Meskipun model parametrik memiliki nilai lebih tinggi secara
keseluruhan, perbandingan per dataset menunjukkan bahwa keunggulan tersebut tidak
berlaku pada seluruh kondisi.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    table.header(
      table.cell(rowspan: 2)[Dataset],
      table.cell(colspan: 2)[LR],
      table.cell(colspan: 2)[SVM],
      table.cell(colspan: 2)[GBM],
      [Kuncheva], [Jaccard\@5], [Kuncheva], [Jaccard\@5],
      [Kuncheva], [Jaccard\@5],
    ),
    [BAF], [0,956], [0,933], [0,927], [0,889], [0,853], [0,778],
    [ULB], [1,000], [1,000], [0,964], [0,950], [0,742], [0,677],
    [PaySim], [0,789], [0,783], [0,935], [0,933], [0,878], [0,875],
  ),
  caption: [Rata-rata indeks Kuncheva dan Jaccard\@5 lima fitur terpenting per
    dataset],
) <tab-4-rq3-kuncheva>

Pada ULB, LR menghasilkan indeks Kuncheva sebesar 1,000 dibandingkan GBM sebesar
0,742. Sebaliknya, pada PaySim, GBM memperoleh nilai 0,878 yang lebih tinggi
daripada LR sebesar 0,789. Hasil ini menunjukkan bahwa model parametrik tidak selalu
menghasilkan kesamaan fitur terpenting yang lebih tinggi daripada model berbasis tree.
Nilai 1,000 pada LR di ULB menunjukkan bahwa himpunan lima fitur terpenting sama
antar client tetapi tidak berarti urutan maupun besaran nilai SHAP seluruh fiturnya
identik.

Secara keseluruhan, model parametrik cenderung memiliki konsistensi feature
importance yang tinggi sedangkan GBM, model deep learning, dan FedXGBllr
menunjukkan variasi yang lebih bergantung pada dataset dan kondisi partisi.
Kondisi Non-IID cenderung menurunkan konsistensi tersebut tetapi besarnya
pengaruh berbeda antar model. Perbedaan ini tidak dapat dikaitkan hanya dengan
paradigma agregasi karena arsitektur model dan metode penjelasannya juga berbeda.
Selain itu, konsistensi interpretasi merupakan karakteristik yang berbeda dari
performa deteksi sehingga model dengan AUPRC tinggi belum tentu menghasilkan
penjelasan yang sama pada seluruh client.

=== Pengaruh Heterogenitas Distribusi Data dan SMOTE terhadap Interpretasi

Pengaruh heterogenitas distribusi data menunjukkan penurunan rata-rata korelasi peringkat berbobot sebesar 0,023 dari kondisi IID ke Non-IID. Penurunan terjadi pada 22 dari 30 pasangan, dengan nilai p sebesar 0,0017 berdasarkan uji Wilcoxon signed-rank satu arah. Hasil ini menunjukkan kecenderungan penurunan kesamaan interpretasi meskipun arah perubahan pada setiap konfigurasi tidak selalu sama.

Pengaruh tersebut paling konsisten ditemukan pada PaySim, di mana 11 dari 12 pasangan menunjukkan korelasi yang lebih rendah pada kondisi Non-IID dengan rata-rata penurunan sebesar 0,053. Pada BAF, penurunan terjadi pada lima dari enam pasangan, sedangkan pada ULB hanya pada setengah dari pasangan. Besar perubahan pada setiap model dan kondisi disajikan pada @tab-4-rq3-noniid dan @tab-4-rq3-noniid-smote.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto),
    table.header([Dataset], [Model], [IID], [Non-IID], [$Delta$]),
    table.cell(rowspan: 6)[BAF],
    [LR], [0,989], [0,985], [−0,004],
    [SVM], [0,898], [0,990], [+0,092],
    [GBM], [0,991], [0,977], [−0,014],
    [FFD], [0,968], [0,961], [−0,007],
    [FT-Transformer], [0,940], [0,886], [−0,054],
    [FedXGBllr], [0,977], [0,955], [−0,022],
    table.cell(rowspan: 6)[ULB],
    [LR], [0,997], [0,997], [0,000],
    [SVM], [0,999], [0,993], [−0,006],
    [GBM], [0,801], [0,825], [+0,024],
    [FFD], [0,994], [0,991], [−0,003],
    [FT-Transformer], [0,982], [0,983], [+0,001],
    [FedXGBllr], [0,975], [0,970], [−0,005],
    table.cell(rowspan: 6)[PaySim],
    [LR], [0,970], [0,906], [−0,064],
    [SVM], [0,950], [0,943], [−0,007],
    [GBM], [0,979], [0,898], [−0,081],
    [FFD], [0,967], [0,886], [−0,081],
    [FT-Transformer], [0,995], [0,963], [−0,032],
    [FedXGBllr], [0,948], [0,880], [−0,068],
  ),
  caption: [Korelasi peringkat berbobot antar client pada kondisi IID dan
  Non-IID tanpa SMOTE],
) <tab-4-rq3-noniid>

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto),
    table.header([Dataset], [Model], [IID], [Non-IID], [$Delta$]),
    table.cell(rowspan: 6)[ULB],
    [LR], [0,997], [0,993], [−0,004],
    [SVM], [0,999], [0,999], [0,000],
    [GBM], [0,972], [0,987], [+0,015],
    [FFD], [0,995], [0,989], [−0,006],
    [FT-Transformer], [0,959], [0,880], [−0,079],
    [FedXGBllr], [0,970], [0,976], [+0,006],
    table.cell(rowspan: 6)[PaySim],
    [LR], [0,925], [0,947], [+0,022],
    [SVM], [0,991], [0,901], [−0,090],
    [GBM], [0,996], [0,943], [−0,053],
    [FFD], [0,932], [0,883], [−0,049],
    [FT-Transformer], [0,977], [0,935], [−0,042],
    [FedXGBllr], [0,980], [0,891], [−0,089],
  ),
  caption: [Korelasi peringkat berbobot antar client pada kondisi IID dan
  Non-IID dengan SMOTE],
) <tab-4-rq3-noniid-smote>

Penurunan terbesar berada pada kisaran 0,08–0,09 dan tersebar pada beberapa model. SVM dan FedXGBllr di PaySim dengan SMOTE menurun sebesar 0,090 dan 0,089, sedangkan FFD dan GBM di PaySim tanpa SMOTE masing-masing menurun sebesar 0,081. FT-Transformer menurun pada empat dari lima pasangan, dengan penurunan terbesar sebesar 0,079 di ULB dengan SMOTE. Secara rata-rata, penurunan pada model dengan explainer deterministik lebih kecil. Rata-rata penurunan pada LR, SVM, dan GBM sebesar 0,011 dengan penurunan pada 9 dari 15 pasangan, dibandingkan 0,035 dengan penurunan pada 13 dari 15 pasangan pada FFD, FT-Transformer, dan FedXGBllr. Kenaikan terbesar justru terjadi pada SVM di BAF tanpa SMOTE, yaitu dari 0,898 menjadi 0,990. Hasil ini menunjukkan bahwa sensitivitas interpretasi terhadap heterogenitas data berbeda antar model, termasuk di antara model yang menggunakan metode SHAP yang sama.

Perubahan tersebut tidak selalu searah dengan perubahan performa deteksi. Pada
PaySim tanpa SMOTE, AUPRC FedXGBllr tetap sekitar 0,996 pada kondisi IID maupun
Non-IID sedangkan kesamaan interpretasinya menurun. Dengan demikian, kemampuan
model mempertahankan performa deteksi tidak menjamin bahwa peringkat fitur yang
dianggap penting akan tetap konsisten antar client. Karena model global dan
sampel yang dijelaskan sama bagi seluruh client, penurunan konsistensi ini
menunjukkan bahwa penjelasan terhadap model yang sama menjadi lebih berbeda antar
client ketika background lokal berasal dari partisi Non-IID, meskipun model global
yang dijelaskan juga berbeda antar kedua kondisi.

Pengaruh Non-IID juga terlihat pada kesamaan lima fitur terpenting. Indeks Kuncheva menurun dari kondisi IID ke Non-IID pada 19 dari 30 pasangan, meningkat pada 4 pasangan, dan tidak berubah pada 7 pasangan, dengan rata-rata penurunan sebesar 0,085. Sebagaimana pada korelasi peringkat berbobot, penurunan paling konsisten terjadi pada PaySim, yaitu pada 9 dari 12 pasangan dengan rata-rata penurunan sebesar 0,101. Penurunan terbesar terjadi pada FedXGBllr di BAF tanpa SMOTE, yaitu dari 1,000 menjadi 0,648, diikuti FT-Transformer di ULB dengan SMOTE dari 0,904 menjadi 0,568. Pada GBM di ULB tanpa SMOTE, nilainya juga menurun dari 0,688 menjadi 0,544. Sebaliknya, SVM di ULB tanpa SMOTE meningkat dari 0,856 menjadi 1,000, sedangkan LR di ULB tetap memiliki indeks Kuncheva 1,000 pada kedua kondisi.

Sejalan dengan korelasi peringkat berbobot, rata-rata penurunan indeks Kuncheva pada FFD, FT-Transformer, dan FedXGBllr sebesar 0,123 jauh lebih besar daripada LR, SVM, dan GBM sebesar 0,047. Penurunan terbesar dialami FT-Transformer dengan rata-rata 0,187, diikuti FedXGBllr sebesar 0,103 dan FFD sebesar 0,080. Meskipun demikian, heterogenitas tidak selalu mengubah himpunan lima fitur terpenting karena 7 dari 30 pasangan tidak berubah dan 4 pasangan justru meningkat. Indeks Kuncheva pada setiap model dan kondisi disajikan pada @tab-4-rq3-kuncheva-noniid dan @tab-4-rq3-kuncheva-noniid-smote.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto),
    table.header([Dataset], [Model], [IID], [Non-IID], [$Delta$]),
    table.cell(rowspan: 6)[BAF],
    [LR], [1,000], [0,868], [−0,132],
    [SVM], [0,912], [0,868], [−0,044],
    [GBM], [0,868], [0,824], [−0,044],
    [FFD], [0,824], [0,824], [0,000],
    [FT-Transformer], [0,648], [0,582], [−0,066],
    [FedXGBllr], [1,000], [0,648], [−0,352],
    table.cell(rowspan: 6)[ULB],
    [LR], [1,000], [1,000], [0,000],
    [SVM], [0,856], [1,000], [+0,144],
    [GBM], [0,688], [0,544], [−0,144],
    [FFD], [1,000], [0,856], [−0,144],
    [FT-Transformer], [1,000], [0,808], [−0,192],
    [FedXGBllr], [1,000], [1,000], [0,000],
    table.cell(rowspan: 6)[PaySim],
    [LR], [0,740], [0,773], [+0,033],
    [SVM], [1,000], [0,870], [−0,130],
    [GBM], [1,000], [0,773], [−0,227],
    [FFD], [1,000], [0,773], [−0,227],
    [FT-Transformer], [1,000], [0,789], [−0,211],
    [FedXGBllr], [0,805], [0,675], [−0,130],
  ),
  caption: [Indeks Kuncheva antar client pada kondisi IID dan Non-IID
  tanpa SMOTE],
) <tab-4-rq3-kuncheva-noniid>

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto, auto),
    table.header([Dataset], [Model], [IID], [Non-IID], [$Delta$]),
    table.cell(rowspan: 6)[ULB],
    [LR], [1,000], [1,000], [0,000],
    [SVM], [1,000], [1,000], [0,000],
    [GBM], [0,832], [0,904], [+0,072],
    [FFD], [1,000], [0,904], [−0,096],
    [FT-Transformer], [0,904], [0,568], [−0,336],
    [FedXGBllr], [0,760], [0,760], [0,000],
    table.cell(rowspan: 6)[PaySim],
    [LR], [0,870], [0,773], [−0,097],
    [SVM], [1,000], [0,870], [−0,130],
    [GBM], [0,870], [0,870], [0,000],
    [FFD], [0,805], [0,870], [+0,065],
    [FT-Transformer], [1,000], [0,870], [−0,130],
    [FedXGBllr], [0,805], [0,773], [−0,032],
  ),
  caption: [Indeks Kuncheva antar client pada kondisi IID dan Non-IID
  dengan SMOTE],
) <tab-4-rq3-kuncheva-noniid-smote>

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto),
    table.header([Dataset dan model], [Kuncheva tanpa SMOTE],
      [Kuncheva SMOTE], [Perubahan fitur penting]),
    [ULB -- GBM], [0,544], [0,904],
    [`V7` keluar dari lima fitur terpenting, sedangkan `V3` masuk pada peringkat
    ketiga seluruh client],

    [BAF -- LR], [0,868], [1,000],
    [Fitur dominan berubah dari `prev_address_months_count_missing` menjadi
    `housing_status_BB` pada tiga dari lima client; satu client menempatkan
    `housing_status_BA` pada peringkat pertama dan satu client lainnya tetap
    menempatkan `prev_address_months_count_missing`],

    [BAF -- SVM], [0,868], [1,000],
    [Lima fitur terpenting setelah SMOTE terdiri atas empat indikator
    `housing_status` dan `has_other_cards`],
  ),
  caption: [Perubahan konsistensi dan fitur penting setelah SMOTE pada beberapa
  konfigurasi Non-IID],
) <tab-4-rq3-smote>

Penanganan class imbalance dengan SMOTE dapat meningkatkan kesamaan lima fitur
terpenting sekaligus mengubah fitur yang dianggap penting, sebagaimana disajikan
pada @tab-4-rq3-smote. Pada GBM di ULB, `V7` yang sebelumnya berada pada peringkat kedua seluruh client
tidak lagi termasuk dalam lima fitur terpenting setelah SMOTE. Sebaliknya, `V3`
masuk pada peringkat ketiga seluruh client. Pada LR di BAF, fitur dominan berubah
dari indikator missing riwayat alamat menjadi kategori status tempat
tinggal pada empat dari lima client, sedangkan satu client lainnya tetap
menempatkan indikator missing riwayat alamat pada peringkat pertama.
Hasil ini menunjukkan bahwa SMOTE dapat meningkatkan kesamaan interpretasi dengan
membentuk kesepakatan terhadap kelompok fitur yang berbeda.

Namun, pengaruh positif terhadap konsistensi tidak ditemukan pada seluruh model. Pada PaySim kondisi Non-IID, korelasi LR dan GBM meningkat setelah SMOTE, yaitu dari 0,906 menjadi 0,947 dan dari 0,898 menjadi 0,943. Sebaliknya, korelasi SVM dan FT-Transformer menurun dari 0,943 menjadi 0,901 dan dari 0,963 menjadi 0,935, sedangkan FFD dan FedXGBllr berubah kurang dari 0,02. Dengan demikian, pengaruh SMOTE terhadap interpretasi bergantung pada interaksinya dengan model dan distribusi data sebagaimana pengaruhnya terhadap performa prediksi.

Peningkatan konsistensi juga belum tentu menunjukkan peningkatan kualitas
deteksi. Pada LR di BAF kondisi Non-IID, indeks Kuncheva meningkat dari 0,868
menjadi 1,000 sedangkan AUPRC menurun dari 0,139 menjadi 0,097. Maka dari
itu, kesepakatan antar client mengenai fitur terpenting perlu dibaca bersama
dengan isi penjelasan dan performa model. Perubahan setelah SMOTE mencakup model
yang dilatih serta background yang digunakan sehingga belum dapat dikaitkan hanya
dengan salah satu komponen tersebut.

=== Keterandalan dan Batas Interpretasi Hasil SHAP

Konsistensi interpretasi antar client perlu dibedakan dari konsistensi pengukuran
SHAP itu sendiri. LR, SVM, dan GBM menghasilkan nilai SHAP yang sama ketika
perhitungan diulang dengan input tetap. Adapun FFD, FT-Transformer, dan FedXGBllr
menggunakan KernelSHAP tersampel sehingga perbedaan hasil dapat berasal dari
distribusi data antar client maupun variasi sampling. Pengulangan dua seed pada
client yang sama digunakan untuk mengukur besarnya variasi pengukuran tersebut.

#figure(
  kind: table,
  table(
    columns: (auto, auto, auto, auto),
    table.header([Model], [Median kesepakatan dua seed dalam client (Spearman)],
      [Median kesepakatan antar client (Spearman)],
      [Konfigurasi dengan perbedaan terdeteksi]),
    [FFD], [0,9995], [0,9705], [11 dari 11],
    [FT-Transformer], [0,9992], [0,9581], [11 dari 11],
    [FedXGBllr], [0,9901], [0,9477], [8 dari 11],
  ),
  caption: [Kesepakatan pengulangan dan kesepakatan antar client pada KernelSHAP
  tersampel],
) <tab-4-rq3-seeds>

Kesepakatan dua pengulangan dalam client mendekati 1 pada ketiga model sedangkan
kesepakatan antar client lebih rendah. Hasil ini menunjukkan bahwa pengulangan
pada input yang sama menghasilkan peringkat yang lebih serupa dibandingkan
pengukuran menggunakan background client yang berbeda. Berdasarkan prosedur
pengujian dan koreksi pengujian berganda yang digunakan, 30 dari 33 konfigurasi
menghasilkan indikasi perbedaan antar client.

Kesamaan peringkat yang tinggi dengan demikian masih dapat disertai perbedaan
yang terdeteksi secara statistik. Sebaliknya, tiga konfigurasi yang tidak
menunjukkan perbedaan signifikan belum memberikan bukti yang cukup untuk
membedakan variasi antar client dari variasi estimator. Hasil tersebut tidak
langsung berarti bahwa interpretasinya identik atau stabil.

Kesamaan himpunan fitur, urutan fitur, dan besaran nilai SHAP juga memiliki arti
yang berbeda. Indeks Kuncheva sebesar 1,000 menunjukkan kesamaan himpunan fitur
terpilih tetapi tidak memastikan bahwa urutan maupun kontribusi setiap fitur
sama. Demikian pula, korelasi peringkat yang mendekati 1 menunjukkan urutan yang
hampir seragam tanpa mengharuskan besaran SHAP identik. Oleh karena itu, hasil
konsistensi pada penelitian ini terutama menjawab kesepakatan mengenai fitur
penting dan peringkatnya.

Secara keseluruhan, hasil pengukuran mendukung pembacaan bahwa konsistensi
interpretasi bergantung pada model, dataset, dan kondisi distribusi data. Namun,
tingginya satu nilai kesamaan belum cukup untuk menyatakan kualitas explainability
secara menyeluruh. Penilaian perlu mempertimbangkan fitur yang dianggap penting,
perubahan peringkatnya, serta keterandalan pengukurannya. Temuan ini berlaku pada
model akhir yang dievaluasi dalam penelitian dan belum mengukur kestabilan
interpretasi lintas pengulangan training.

= KESIMPULAN DAN SARAN

== Kesimpulan

Berdasarkan hasil pengujian dan analisis yang telah dilakukan, diperoleh
kesimpulan sebagai berikut:

+ Perbandingan performa menunjukkan bahwa FedXGBllr belum menghasilkan keunggulan yang berlaku pada seluruh dataset dan kondisi pengujian. Pada PaySim, FedXGBllr memperoleh AUPRC sekitar 0,996 yang relatif bertahan pada kondisi IID maupun Non-IID dan sebanding dengan GBM. Apabila dibandingkan berdasarkan capaian AUPRC terbaik setiap model dalam kondisi federated, FedXGBllr melampaui LR dan SVM pada ketiga dataset. Namun, pada BAF, AUPRC terbaik FedXGBllr sebesar 0,152 masih berada di bawah GBM sebesar 0,162, FFD sebesar 0,159, dan FT-Transformer sebesar 0,166. Pada ULB, FedXGBllr berada di bawah GBM dan FT-Transformer, sedangkan dengan FFD hampir setara, yaitu 0,816 dan 0,819. Dengan demikian, FedXGBllr menunjukkan kemampuan deteksi yang kompetitif dan ketahanan pada sejumlah kondisi heterogen, sedangkan model deep learning dapat memberikan performa lebih tinggi pada kondisi tertentu. Pemilihan model perlu mempertimbangkan karakteristik dataset dan kondisi distribusi data karena tidak terdapat satu model yang selalu memberikan performa terbaik.
+ Heterogenitas distribusi data dan penanganan class imbalance dengan SMOTE
  memberikan pengaruh yang bergantung pada interaksi antara model, distribusi
  data setiap client, dan paradigma agregasi. Kondisi Non-IID tidak selalu
  menurunkan performa. Pada PaySim tanpa SMOTE, AUPRC SVM meningkat dari 0,311
  menjadi 0,577, sedangkan FT-Transformer menurun dari 0,884 menjadi 0,752. Penerapan
  SMOTE pada kondisi IID umumnya meningkatkan atau mempertahankan performa pada
  ULB dan PaySim, tetapi manfaat tersebut tidak berlaku pada seluruh kondisi
  Non-IID. Pada BAF kondisi Non-IID, SMOTE menurunkan AUPRC FFD dan FT-Transformer
  masing-masing sebesar 70,9% dan 70,7%, sedangkan FedXGBllr mengalami
  penurunan sebesar 7,3% dan GBM relatif tidak berubah. Hasil tersebut
  menunjukkan bahwa penambahan sampel sintetis belum menjamin peningkatan
  kemampuan deteksi. Ketersediaan sampel minoritas asli, distribusinya pada
  setiap client, serta pembobotan kontribusi client dalam agregasi perlu
  dipertimbangkan bersama dalam penerapan SMOTE pada Federated Learning.
+ Konsistensi feature importance berbasis SHAP bergantung pada model, dataset,
  dan kondisi distribusi data. LR dan SVM cenderung menghasilkan konsistensi
  antar client yang lebih tinggi, dengan median korelasi peringkat berbobot
  masing-masing sebesar 0,9845 dan 0,9895, meskipun keunggulan tersebut tidak
  berlaku pada seluruh dataset maupun ukuran kesamaan fitur. Korelasi
  peringkat berbobot antar client menurun dari IID ke Non-IID pada 22 dari 30
  pasangan yang dibandingkan, dengan rata-rata penurunan sebesar 0,023 dan
  nilai p sebesar 0,0017. Penurunan tersebut terutama terjadi pada PaySim,
  yaitu pada 11 dari 12 pasangan, dan lebih besar pada FFD, FT-Transformer, dan FedXGBllr
  dengan rata-rata 0,035 dibandingkan LR, SVM, dan GBM dengan rata-rata 0,011.
  Pada PaySim tanpa SMOTE, korelasi FedXGBllr menurun dari 0,948 menjadi
  0,880 meskipun AUPRC tetap sekitar 0,996. Selain itu, SMOTE dapat
  meningkatkan kesamaan fitur terpenting tanpa memperbaiki kemampuan deteksi,
  sebagaimana pada LR di BAF kondisi Non-IID yang mengalami peningkatan indeks
  Kuncheva dari 0,868 menjadi 1,000 disertai penurunan AUPRC dari 0,139
  menjadi 0,097. Dengan demikian, ketahanan performa deteksi tidak menjamin
  konsistensi interpretasi antar client, sedangkan kesamaan interpretasi yang
  tinggi belum menunjukkan kualitas deteksi yang lebih baik.

== Saran

Berdasarkan hasil penelitian dan keterbatasan yang telah diuraikan, terdapat
beberapa saran untuk pengembangan penelitian selanjutnya sebagai berikut.

+ Penelitian selanjutnya disarankan mengulang training menggunakan beberapa
  random seed dan melaporkan variasi hasil serta interval kepercayaan. Pengujian
  juga perlu diperluas pada beberapa nilai konsentrasi Dirichlet dan jumlah
  client agar ketahanan performa maupun interpretasi dapat dinilai pada tingkat
  heterogenitas yang berbeda. Pengulangan tersebut diperlukan karena pengulangan
  seed pada SHAP dalam penelitian ini hanya memeriksa variasi estimator dan belum
  mewakili variasi training model.

+ Pengaruh paradigma agregasi perlu diuji secara terpisah dari arsitektur model
  melalui studi ablasi pada model yang sama. Pada FFD dan FT-Transformer, pembobotan
  berdasarkan ukuran data dapat dibandingkan dengan pembobotan yang turut
  menggunakan AUPRC lokal. Ukuran data sebelum dan sesudah SMOTE juga perlu
  dibandingkan sebagai dasar pembobotan. Pengujian ini dapat memperjelas
  kontribusi perubahan bobot client terhadap penurunan performa setelah
  oversampling pada kondisi Non-IID.

+ Penanganan class imbalance sebaiknya mempertimbangkan jumlah sampel minoritas
  asli dan struktur lingkungan lokalnya sebelum melakukan oversampling. Batas
  minimum untuk menjalankan SMOTE belum menunjukkan kecukupan informasi kelas
  minoritas, sehingga aturan kelayakan dan target rasio perlu diuji secara
  empiris. Penelitian lanjutan dapat membandingkan SMOTE dengan random
  undersampling @batista2004balancing, cost-sensitive learning
  @weiss2007costsensitive, serta SMOTE-NC @chawla2002smote pada data bertipe
  campuran. Perbandingan tersebut perlu memeriksa validitas sampel sintetis dan
  perubahan fitur penting, tanpa mengasumsikan bahwa salah satu metode selalu
  lebih baik.

+ Evaluasi explainability perlu diperluas dengan memisahkan pengaruh perubahan
  model dari pengaruh background. Perbandingan dapat dilakukan dengan
  mempertahankan model ketika background diubah, serta mempertahankan background
  ketika model hasil training dibandingkan. Jumlah pengulangan KernelSHAP juga
  dapat ditambah untuk memeriksa variasi estimator dan kesesuaian asumsi
  pengujian. Selain penjelasan yang mengikuti proporsi kelas, analisis khusus
  pada sampel fraud diperlukan agar ringkasan feature importance tidak terutama
  merepresentasikan transaksi sah.

+ Evaluasi performa selanjutnya disarankan menguji ambang klasifikasi yang
  ditetapkan pada validation set. Hal ini diperlukan karena Recall\@5%FPR dalam
  penelitian ini merupakan ringkasan titik operasi pada kurva test set. Pengujian
  dengan pembagian data berdasarkan waktu juga dapat digunakan untuk menilai
  perubahan performa ketika model menghadapi data yang lebih baru dan pola fraud
  yang berubah.

+ Pengembangan menuju lingkungan lintas institusi perlu menguji preprocessing dan
  evaluasi yang tidak bergantung pada pengumpulan data terpusat sebagaimana
  penyederhanaan simulasi penelitian ini. Pengukuran biaya komunikasi, waktu
  training, serta risiko kebocoran informasi dari model yang dipertukarkan juga
  diperlukan. Mekanisme privasi tambahan dapat dievaluasi bersama dampaknya
  terhadap performa dan explainability sebelum hasil penelitian digunakan sebagai
  dasar penerapan operasional.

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
