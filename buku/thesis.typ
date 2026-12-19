//=============================================================================
// ITS Informatics Department Thesis (Typst)
//
// This is your main entry point. Edit the content below and
// customize the configuration variables at the top of this file
// for your thesis metadata.
//
// Department of Informatics
// Faculty of Intelligent Electrical and Informatics Technology
// Institut Teknologi Sepuluh Nopember (ITS)
// Surabaya, Indonesia
//=============================================================================

//=============================================================================
// THESIS CONFIGURATION
// Edit the variables below to customize your thesis metadata.
// All variables are available directly (without prefix) throughout
// this file and are also passed to the template as named arguments.
//=============================================================================

// --- Author Information ---
#let author = "Amadeo Yesa"
#let nrp = "5025231160"
#let sign = "resources/fake-sign.svg"

// --- Supervisor Information ---
#let supervisors = (
  (name: "Moch Nafkhan Alzamzami, S.T., M.T.", nip: "199911222024061001", sign: "resources/fake-sign.svg"),
  (name: "Muhammad Arif Faizin, S.Kom., M.Kom.", nip: "2001202611009", sign: "resources/fake-sign.svg"),
)

// --- Examiner Information ---
// TODO: isi nama & NIP penguji sidang setelah jadwal sidang ditetapkan.
#let examiners = (
  (name: "Dosen Penguji ke-1", nip: "20xxxxxxxx", sign: "resources/fake-sign.svg"),
  (name: "Dosen Penguji ke-2", nip: "20xxxxxxxx", sign: "resources/fake-sign.svg"),
  (name: "Dosen Penguji ke-3", nip: "20xxxxxxxx", sign: "resources/fake-sign.svg"),
)

// --- Head of Department ---
#let chief = (name: "Nama Kepala Departemen Informatika", nip: "20xxxxxxxx", sign: "resources/fake-sign.svg")

// --- Dates ---
#let dates = (
  writing: "19 Desember 2026",
  exam: (day: "TODO", date: "TODO", place: "TODO"),
  writingPeriod: "Desember 2026",
  writingEn: "19 December 2026",
  writingPeriodEn: "December 2026",
)

// --- Academic Program ---
#let program = (
  title: "Sarjana Komputer (S.Kom.)",
  degree: "S-1",
  concentration: "Teknik Informatika",
  department: "Departemen Teknik Informatika",
  faculty: "Fakultas Teknologi Elektro dan Informatika Cerdas",
  university: "Institut Teknologi Sepuluh Nopember",
  city: "Surabaya",
  year: 2026,
)

// --- Academic Program (English) ---
#let program-en = (
  title: "Bachelor of Computer Science (B.Comp.Sc.)",
  degree: "S1",
  concentration: "Informatics",
  department: "Department of Informatics",
  faculty: "Faculty of Intelligent Electrical and Informatics Technology",
  university: "Institut Teknologi Sepuluh Nopember",
  city: "Surabaya",
  year: 2026,
)

// --- Essay Code ---
#let essay = (
  id: "Tugas Akhir - EF234702",
  en: "Final Project - EF234702"
)

// --- Thesis Titles ---
// Judul tugas akhir ditulis singkat, jelas, dan menggambarkan tema pokok
#let title = (
  id: "Evaluasi Performa dan Konsistensi Explainability Model Federated Learning untuk Financial Fraud Detection pada Class Imbalance Ekstrem",
  en: "Evaluation of Performance and Explainability Consistency of Federated Learning Models for Financial Fraud Detection under Extreme Class Imbalance",
)

// --- Resource Paths (relative to src/) ---
#let paths = (
  logo: "resources/its-logo.png",
  coverBackground: "resources/its-thesis-cover-without-logo.svg",
  coverBackgroundSecondary: "resources/its-thesis-cover-without-logo-2.svg",
  bibliography: "bibliography.bib",
)

// HELPER
#let tab-to(target-width, body) = context {
  let current-width = measure(body).width
  if current-width < target-width {
    h(target-width - current-width)
  } else {
    h(0pt)
  }
}

//=============================================================================
// TEMPLATE SETUP
// Each config variable is passed directly as a named argument to the
// template — no `cfg` wrapper needed. Use them directly in your content.
//=============================================================================

#import "template.typ": thesis, lampiran, biografi

#show: thesis.with(
  author: author,
  nrp: nrp,
  sign: sign,
  supervisors: supervisors,
  examiners: examiners,
  chief: chief,
  dates: dates,
  program: program,
  program-en: program-en,
  essay: essay,
  title: title,
  paths: paths,
  proposal: false, // true or false
)

// Indonesian citation formatting replace "et al." with "dkk"
#show "et al.": "dkk"
// Replace " & " with " dan " for Indonesian convention
#show " & ": " dan "

// Halaman Persembahan removed on the author's instruction (2026-12-17).

//=============================================================================
// 2. ABSTRAK
//=============================================================================

#heading("ABSTRAK", numbering: none)

// Typst 0.13+ doesn't support par(indent: ...)
// For abstracts, we can leave paragraphs without indent or use #par.leading

#v(1em)
#align(center, text(size: 12pt, weight: "bold")[
  #upper(title.id)
])

#v(1em)
#par(first-line-indent: 0pt)[
  Nama Mahasiswa / NRP #tab-to(4.4cm, [Nama Mahasiswa / NRP]): #author / #nrp \
  Departemen #tab-to(4.4cm, [Departemen]): #program.department \
  Dosen Pembimbing #tab-to(4.4cm, [Dosen Pembimbing]): #supervisors.at(0).name \
  Dosen Ko-pembimbing #tab-to(4.4cm, [Dosen Ko-pembimbing]): #supervisors.at(1).name
]

#v(2em)
#block(align(left, text(size: 13pt, weight: "bold")[Abstrak]))

#v(1em)
Digitalisasi sektor keuangan tidak hanya meningkatkan risiko financial fraud namun juga kompleksitasnya. Walaupun financial fraud detection telah berkembang dengan menggunakan centralized machine learning, metode ini memiliki keterbatasan privasi yang merupakan aspek penting dalam sektor keuangan. Federated Learning (FL) menyediakan alternatif untuk kolaborasi antar institusi tanpa adanya perpindahan data mentah. Namun, eksplorasi model berbasis tree dalam FL untuk financial fraud detection masih terbatas dan juga penelitian yang membandingkan berbagai model di bawah kondisi Non-IID dan class imbalance ekstrem beserta analisis explainability-nya masih minim. Penelitian ini mengevaluasi performa serta menganalisis explainability dari enam model FL dengan empat paradigma agregasi yang berbeda, yaitu Logistic Regression (LR) dan Support Vector Machine (SVM) dengan FedAvg, Gradient Boosting Machine (GBM) dengan best-model selection, FFD dan FT-Transformer dengan accuracy-weighted FedAvg, serta FedXGBllr dengan tree ensemble aggregation. Penelitian dilakukan menggunakan tiga dataset, yaitu PaySim, ULB Credit Card, dan Bank Account Fraud (BAF) pada simulasi cross-silo FL berbasis kerangka kerja Flower dengan partisi Dirichlet untuk simulasi kondisi Non-IID dan penerapan SMOTE lokal untuk menangani class imbalance. Setiap konfigurasi dijalankan dengan sepuluh random seed. Evaluasi menggunakan AUPRC sebagai metrik utama sementara analisis explainability dilakukan menggunakan nilai SHAP per-client untuk mengukur konsistensi feature importance antar client. Hasil penelitian menunjukkan bahwa tidak terdapat satu model terbaik pada seluruh dataset dan kondisi pengujian. FT-Transformer memperoleh rata-rata peringkat AUPRC terbaik, yaitu 2,09, sedangkan FedXGBllr merupakan model paling stabil karena performanya tidak pernah turun di bawah 90% dari AUPRC model terbaik. Heterogenitas data tidak selalu menurunkan performa. Penurunan paling konsisten terjadi pada FFD dengan accuracy-weighted FedAvg ketika sebagian besar fraud berada pada client kecil. Manfaat SMOTE bergantung pada struktur kelas dataset. SMOTE membantu pada PaySim yang kasus fraud-nya membentuk cluster, tetapi cenderung merugikan pada BAF yang 93,1% kasus fraud-nya tergolong rare atau outlier. Pada BAF Non-IID, AUPRC FFD dan FT-Transformer turun hingga 70,9% dan 70,7% ketika client besar dengan sedikit fraud asli menerima banyak sampel sintetis dan accuracy-weighted FedAvg memberikan sebagian besar bobot agregasi kepada client tersebut. Dari sisi explainability, client yang berbeda umumnya menyepakati fitur yang penting, dengan rata-rata korelasi peringkat berbobot antar client sebesar 0,954, dan kesepakatan tersebut tidak berubah secara konsisten akibat kondisi Non-IID maupun SMOTE. Namun, kesamaan interpretasi tidak sejalan dengan performa deteksi. LR menghasilkan interpretasi yang paling seragam, tetapi termasuk model dengan performa deteksi terendah. Dengan demikian, kesamaan interpretasi antar client perlu dibaca bersamaan dengan isi penjelasan dan performa model yang dijelaskan.

#v(1em)
#par(first-line-indent: 0pt)[
  #text(weight: "bold")[Kata Kunci:] Class Imbalance, Explainable AI, Federated Learning, FedXGBllr, Financial Fraud Detection, Non-IID, SHAP, SMOTE.
]

#pagebreak()

//=============================================================================
// 3. ABSTRACT
//=============================================================================

#heading("ABSTRACT", numbering: none)

#v(1em)
#align(center, text(size: 12pt, weight: "bold")[
  #upper(title.en)
])

#v(1em)
#par(first-line-indent: 0pt)[
  Student Name / NRP #tab-to(4.3cm, [Student Name / NRP]): #author / #nrp \
  Department #tab-to(4.3cm, [Department]): #program-en.department \
  Advisor #tab-to(4.3cm, [Advisor]): #supervisors.at(0).name \
  Co-Advisor #tab-to(4.3cm, [Co-Advisor]): #supervisors.at(1).name
]

#v(2em)
#block(align(left, text(size: 13pt, weight: "bold")[Abstract]))

#v(1em)
The digitalization of the financial sector has increased not only the risk of financial fraud but also its complexity. Although financial fraud detection has advanced through centralized machine learning, this approach is constrained by privacy considerations that are critical in the financial sector. Federated Learning (FL) offers an alternative for cross-institutional collaboration without any movement of raw data. However, the exploration of tree-based models in FL for financial fraud detection remains limited, and studies comparing a range of models under Non-IID conditions and extreme class imbalance, together with their explainability analysis, are still scarce. This study evaluates the performance and analyzes the explainability of six FL models built upon four different aggregation paradigms, namely Logistic Regression (LR) and Support Vector Machine (SVM) with FedAvg, Gradient Boosting Machine (GBM) with best-model selection, FFD and FT-Transformer with accuracy-weighted FedAvg, and FedXGBllr with tree ensemble aggregation. The experiments are conducted on three datasets, namely PaySim, ULB Credit Card, and Bank Account Fraud (BAF), in a cross-silo FL simulation on the Flower framework, with Dirichlet partitioning to simulate Non-IID conditions and local application of SMOTE to address class imbalance. Every configuration is run with ten random seeds. Evaluation uses AUPRC as the primary metric, while the explainability analysis uses per-client SHAP values to measure the consistency of feature importance across clients. The results show that no single model performs best on every dataset and condition. FT-Transformer achieves the best mean AUPRC rank, 2.09, while FedXGBllr is the most stable model, as its performance never falls below 90% of the best model's AUPRC. Data heterogeneity does not always reduce performance. The most consistent decrease occurs for FFD with accuracy-weighted FedAvg when most fraud cases are held by small clients. The benefit of SMOTE depends on the class structure of the dataset. SMOTE helps on PaySim, whose fraud cases form clusters, but tends to hurt on BAF, where 93.1% of fraud cases are rare or outliers. On BAF under Non-IID conditions, the AUPRC of FFD and FT-Transformer drops by up to 70.9% and 70.7% when a large client with few original fraud cases receives many synthetic samples and accuracy-weighted FedAvg assigns most of the aggregation weight to that client. In terms of explainability, different clients generally agree on which features matter, with a mean weighted rank correlation of 0.954 between clients, and this agreement does not change consistently under Non-IID conditions or SMOTE. However, interpretation similarity does not follow detection performance. LR produces the most uniform interpretations but is among the models with the lowest detection performance. Therefore, agreement between clients should be read together with the content of the explanations and the performance of the model being explained.

#v(1em)
#par(first-line-indent: 0pt)[
  #text(weight: "bold")[Keywords:] Class Imbalance, Explainable AI, Federated Learning, FedXGBllr, Financial Fraud Detection, Non-IID, SHAP, SMOTE.
]

#pagebreak()

//=============================================================================
// 4. KATA PENGANTAR
//=============================================================================

#heading("KATA PENGANTAR", numbering: none)

// Judul dan nama pembimbing diambil dari `title` dan `supervisors`.
Puji dan syukur penulis panjatkan ke hadirat Tuhan Yang Maha Esa atas segala rahmat dan penyertaan-Nya, sehingga penulis dapat menyelesaikan Tugas Akhir yang berjudul "#title.id". Tugas Akhir ini disusun untuk memenuhi salah satu syarat memperoleh gelar Sarjana Komputer (S.Kom.) di Departemen Teknik Informatika, Fakultas Teknologi Elektro dan Informatika Cerdas (FT-EIC), Institut Teknologi Sepuluh Nopember (ITS), Surabaya.

Selama proses penelitian dan penulisan, penulis mendapatkan banyak bantuan dan dukungan dari berbagai pihak. Oleh karena itu, penulis ingin menyampaikan terima kasih kepada:

+ Tuhan Yang Maha Esa, atas penyertaan-Nya selama penulis menempuh studi.
+ Kedua orang tua dan keluarga penulis, atas doa dan dukungan yang selalu diberikan.
+ Orang terdekat penulis yang selalu memberikan dukungan dan semangat selama proses pembelajaran penulis.
+ Bapak Moch Nafkhan Alzamzami, S.T., M.T. selaku dosen pembimbing, atas arahan dan masukannya.
+ Bapak Muhammad Arif Faizin, S.Kom., M.Kom. selaku dosen ko-pembimbing, atas bimbingan dan koreksinya.
+ Seluruh dosen dan tenaga kependidikan Departemen Teknik Informatika ITS.
+ Teman-teman penulis, atas bantuan dan semangat selama masa perkuliahan.
+ Penyedia dataset PaySim, ULB Credit Card, dan Bank Account Fraud, serta para pengembang pustaka sumber terbuka yang digunakan dalam penelitian ini.

Penulis menyadari bahwa Tugas Akhir ini masih memiliki kekurangan. Oleh karena itu, penulis terbuka terhadap kritik dan saran yang membangun untuk perbaikan ke depannya. Akhir kata, penulis berharap Tugas Akhir ini dapat bermanfaat bagi pembaca, khususnya bagi peneliti dan praktisi yang tertarik pada penerapan Federated Learning untuk financial fraud detection.

#v(2em)
#align(right)[
  #block[
    #set align(center)
    Surabaya, 19 Desember 2026 \
    #v(3em)
    Penulis
  ]
]

#pagebreak()

//=============================================================================
// 5. DAFTAR ISI
//=============================================================================

#heading("DAFTAR ISI", numbering: none)

#outline(
  title: none,
  indent: auto,
  depth: 3,
)

#pagebreak()

//=============================================================================
// 6. DAFTAR TABEL
//=============================================================================

#heading("DAFTAR TABEL", numbering: none)

#outline(
  title: none,
  target: figure.where(kind: table),
)

#pagebreak()

//=============================================================================
// 7. DAFTAR GAMBAR
//=============================================================================

#heading("DAFTAR GAMBAR", numbering: none)

#outline(
  title: none,
  target: figure.where(kind: image),
)

#pagebreak()

#include "content.typ"

// Ensure back matter uses Arabic page numbering
#set page(numbering: "1")

//=============================================================================
// DAFTAR PUSTAKA
//=============================================================================

#heading("DAFTAR PUSTAKA", numbering: none)

#bibliography(
  "bibliography.bib",
  title: none,
  style: "apa",
  full: false,
)

#pagebreak()

//=============================================================================
// LAMPIRAN
//=============================================================================

// Generated by analysis/lampiran.py from the ten-seed v2 data (author, 2026-12-17).
#include "lampiran.typ"

// Lampiran D: hand-written, not generated.
#lampiran("D", "Atribusi Penggunaan AI Generatif")

Penelitian dan penulisan Tugas Akhir ini menggunakan Claude (Anthropic) melalui Claude Code sebagai alat bantu. Bentuk penggunaannya disajikan pada @tab-d-ai. Seluruh keluaran alat tersebut ditinjau, direvisi, dan disetujui oleh penulis sebelum digunakan.

#figure(
  kind: table,
  table(
    columns: (auto, auto),
    table.header([Bagian], [Bentuk bantuan]),
    [Kode eksperimen dan analisis], [Membantu menulis, memperbaiki, dan meninjau kode pipeline, model, strategi agregasi, serta skrip analisis.],
    [Penulisan buku], [Menyunting tata bahasa dan konsistensi istilah.],
    [Pemeriksaan], [Memeriksa kesesuaian angka pada teks dengan data hasil eksperimen.],
  ),
  caption: [Atribusi penggunaan AI generatif],
) <tab-d-ai>

#pagebreak()

//=============================================================================
// BIOGRAFI PENULIS
//=============================================================================

#biografi("resources/foto-penulis.jpg")[
  Amadeo Yesa, lahir di Surabaya, 25 Juni 2005, merupakan mahasiswa Departemen Teknik Informatika, Fakultas Teknologi Elektro dan Informatika Cerdas, Institut Teknologi Sepuluh Nopember, dengan NRP 5025231160. Penulis memiliki minat pada bidang machine learning, khususnya Federated Learning dan Explainable AI untuk deteksi fraud pada data keuangan, sebagaimana diteliti dalam Tugas Akhir ini.
]
