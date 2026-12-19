<table>
  <tr>
    <td width="240" valign="top">
      <img src="assets/maid femboy.jpeg" alt="Klasifikasi Kematangan Buah Kakao" width="230" />
    </td>
    <td valign="top">
      <h1>Klasifikasi Tingkat Kematangan Buah Kakao (C1–C4)</h1>
      <p>
        Perbandingan dua arsitektur CNN ringan—<strong>MobileNetV4-Small</strong> dan <strong>EfficientNetV2-B0</strong>—untuk mengklasifikasikan empat fase kematangan buah kakao pada resolusi <code>224×224</code>. Fokus pengujian mencakup keseimbangan antara akurasi prediksi, beban operasi aritmetika (GMACs), konsumsi VRAM, latensi inferensi, serta ketahanan model saat menerima foto lapangan dari luar dataset latih.
      </p>
      <p>
        <strong>Temuan inti:</strong> Selisih akurasi kedua model pada test set hanya 0,43% (85,47% vs 85,04%), tetapi MobileNetV4-Small memangkas beban komputasi dan penggunaan memori hingga ~3,5 kali lebih hemat dengan waktu inferensi 5,31 ms per citra.
      </p>
    </td>
  </tr>
</table>

---

## Ringkasan Benchmark

Seluruh pengujian dilakukan pada perangkat yang sama dengan input `224×224` piksel dan bobot terbaik berdasarkan *validation loss* terendah. Data numerik lengkap tersimpan di [`laporan_benchmark_kakao.csv`](laporan_benchmark_kakao.csv).

| Metrik Evaluasi | MobileNetV4-Small | EfficientNetV2-B0 | Selisih / Rasio |
| :--- | :---: | :---: | :--- |
| **Test Accuracy** | 85,04% | **85,47%** | +0,43% pada EfficientNetV2-B0 |
| **Komputasi (GMACs)** | **0,185** | 0,648 | 3,50× lebih ringan pada MobileNetV4 |
| **Peak VRAM** | **574,4 MB** | 2.020,6 MB | 3,52× lebih hemat pada MobileNetV4 |
| **Latensi Inferensi** | **5,31 ms/img** | 10,21 ms/img | 1,92× lebih cepat pada MobileNetV4 |

<p align="center">
  <img src="assets/chart_komputasi_tradeoff.png" alt="Perbandingan Performa vs Efisiensi Komputasi" width="100%" />
</p>

---

## Dataset & Pembagian Data

Eksperimen menggunakan 1.557 citra valid yang dibagi secara *stratified* (70:15:15) agar rasio keempat kelas tetap seragam di setiap subset:

- **C1 (0–2 bulan):** Fase awal / pentil mentah
- **C2 (2–4 bulan):** Fase pertumbuhan
- **C3 (4–6 bulan):** Menjelang matang
- **C4 (>6 bulan):** Siap panen / matang optimal

Total pembagian fisik di penyimpanan terdiri atas **1.089 citra latih**, **234 citra validasi**, dan **234 citra uji**.

<p align="center">
  <img src="assets/chart_distribusi_dataset.png" alt="Distribusi Dataset Stratified Split" width="49%" />
  <img src="assets/chart_sampel_kelas.png" alt="Sampel Citra per Kelas" width="49%" />
</p>

---

## Augmentasi & Strategi Pelatihan

Transformasi diterapkan secara *on-the-fly* hanya pada data latih (1.088 citra per epoch dengan `batch_size=32` dan `drop_last=True`):

1. `RandomResizedCrop(224, scale=(0.82, 1.0), ratio=(0.9, 1.1))` untuk variasi jarak pengambilan gambar tanpa memotong objek utama.
2. `RandomHorizontalFlip(p=0.5)` dan `RandomRotation(20)` untuk variasi orientasi buah di pohon.
3. `ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.0)` — parameter `hue` dikunci pada `0.0` agar pigmen warna kematangan kulit buah tidak berubah menjadi kelas lain.

<p align="center">
  <img src="assets/chart_augmentasi_per_jenis.png" alt="Breakdown Augmentasi per Kelas" width="49%" />
  <img src="assets/chart_augmentasi_anotasi_detail.png" alt="Anotasi Parameter Augmentasi" width="49%" />
</p>

Pelatihan dijalankan dalam dua fase menggunakan optimizer **AdamW** dan `CrossEntropyLoss(label_smoothing=0.05)`:

- **Fase 1 — Feature Extraction (10 epoch):** Backbone dibekukan, hanya kepala klasifikasi yang dilatih dengan `lr=1e-3`.
- **Fase 2 — Fine-Tuning (maksimal 20 epoch):** Seluruh layer dibuka dengan `lr=5e-5`, penjadwal `ReduceLROnPlateau(factor=0.5, patience=2)`, dan *early stopping* (`patience=6`).

---

## Kurva Pelatihan & Evaluasi Test Set

<p align="center">
  <img src="assets/chart_training_curves.png" alt="Kurva Akurasi dan Loss" width="100%" />
</p>

<p align="center">
  <img src="assets/chart_confusion_matrix.png" alt="Confusion Matrix Kedua Model" width="54%" />
  <img src="assets/chart_per_class_f1.png" alt="F1-Score per Kelas" width="44%" />
</p>

---

## Uji Lapangan & Limitasi Model (Out-of-Distribution)

Selain evaluasi pada test set internal, kedua model diuji menggunakan foto eksternal dari luar dataset latih untuk melihat batas kemampuannya:

- **Citra kakao muda eksternal dengan semburat kuning di pangkal:** EfficientNetV2-B0 tetap memprediksi `C2` (69,27%), sedangkan probabilitas MobileNetV4-Small terpecah antara `C4` (38,22%) dan `C3` (33,1%). Kapasitas fitur yang lebih dalam membuat EfficientNetV2-B0 lebih tahan terhadap pergeseran pencahayaan dan klon varietas baru.
- **Citra buah busuk (*Black Pod*):** Karena kedua model dilatih secara *closed-set* pada 4 kelas sehat dengan aktivasi `Softmax`, citra buah rusak tetap dipaksa masuk ke salah satu kelas. MobileNetV4-Small terjebak bias warna gelap-merah dengan memprediksi `C1` (97,03%), sedangkan EfficientNetV2-B0 memprediksi `C4` (71,85%) mengikuti bentuk buah besar dan warna jingga di ujungnya.

Untuk penerapan langsung di kebun, klasifikasi kematangan `C1–C4` perlu didahului model penyaring **Sehat vs Busuk** atau ditambah kelas penyakit secara eksplisit agar buah rusak tidak lolos dengan skor *confidence* tinggi.

---

## Struktur Repository

```text
├── README.md
├── LICENSE
├── kematangan_buah_coklat.ipynb
├── laporan_benchmark_kakao.csv
└── assets/
    ├── maid femboy.jpeg
    ├── chart_distribusi_dataset.png
    ├── chart_sampel_kelas.png
    ├── chart_augmentasi_per_jenis.png
    ├── chart_augmentasi_anotasi_detail.png
    ├── chart_training_curves.png
    ├── chart_confusion_matrix.png
    ├── chart_per_class_f1.png
    └── chart_komputasi_tradeoff.png

```
---

## Dataset & Lisensi

Dataset citra berasal dari **Cocoa Maturity Dataset Filtered** oleh **Farhan Abdullah Yunus** melalui Roboflow Universe dengan lisensi [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

- **Sumber Dataset:** [https://universe.roboflow.com/farhan-abdullah-yunus/cocoa-maturity-dataset-filtered](https://universe.roboflow.com/farhan-abdullah-yunus/cocoa-maturity-dataset-filtered)
- **Modifikasi:** Pembagian *stratified* 70:15:15 dan augmentasi citra *on-the-fly* selama pelatihan.

```bibtex
@misc{ cocoa-maturity-dataset-filtered_dataset,
  title = { Cocoa Maturity Dataset Filtered Dataset },
  type = { Open Source Dataset },
  author = { Farhan Abdullah Yunus },
  howpublished = { \url{ https://universe.roboflow.com/farhan-abdullah-yunus/cocoa-maturity-dataset-filtered } },
  url = { https://universe.roboflow.com/farhan-abdullah-yunus/cocoa-maturity-dataset-filtered },
  journal = { Roboflow Universe },
  publisher = { Roboflow },
  year = { 2024 },
  month = { oct }
}
