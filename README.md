# 👁️ RetinaVision AI

**Sistem Klasifikasi Tingkat Keparahan Diabetic Retinopathy Berdasarkan Citra Fundus Retina Menggunakan Deep Learning (EfficientNet-B0 vs ResNet-18) dan Grad-CAM.**

> **Catatan Akademik:** Proyek ini merupakan prototipe tugas besar / Ujian Akhir Praktikum Pembelajaran Mesin dan **bukan alat diagnosis medis**. Skor probabilitas model bersifat eksperimental dan tidak menggantikan pemeriksaan tenaga kesehatan profesional.

---

## 1. Deskripsi Proyek

**Diabetic Retinopathy (DR)** adalah salah satu komplikasi diabetes pada mata yang dapat menurunkan kualitas penglihatan jika tidak terdeteksi sejak dini. RetinaVision AI dikembangkan sebagai aplikasi web berbasis **Streamlit** untuk membantu mengklasifikasikan citra fundus retina ke dalam 7 tingkat keparahan DR secara otomatis menggunakan pendekatan **Deep Learning (Transfer Learning)**.

**Tujuan pengembangan:**
- Mengimplementasikan dan membandingkan dua arsitektur CNN pretrained (**EfficientNet-B0** dan **ResNet-18**).
- Menampilkan interpretasi visual area fokus model menggunakan **Grad-CAM**.
- Menyediakan antarmuka web interaktif untuk upload gambar retina, pemilihan model, dan evaluasi performa.

---

## 2. Dataset

- **Sumber Dataset:** Dataset Fundus Images – Zenodo
- **Jumlah Total Gambar:** 757 citra fundus retina (7 kelas target)
- **Pembagian Data:** 80% Training / 20% Validation (*stratified split*, `random_state=42`, `validation_size = 152`)

| Kelas | Jumlah Gambar | Data Validasi |
|---|---:|---:|
| 1. No DR signs | 187 | 37 |
| 2. Mild (or early) NPDR | 4 | 1 |
| 3. Moderate NPDR | 80 | 16 |
| 4. Severe NPDR | 176 | 35 |
| 5. Very Severe NPDR | 108 | 22 |
| 6. PDR | 88 | 18 |
| 7. Advanced PDR | 114 | 23 |
| **Total** | **757** | **152** |

*Catatan: Dataset mengalami ketidakseimbangan kelas (class imbalance), terutama kelas `2. Mild (or early) NPDR` yang hanya memiliki 4 gambar. Penanganan awal dilakukan dengan `WeightedRandomSampler` dan augmentasi saat training.*

---

## 3. Langkah Instalasi & Menjalankan Aplikasi

1. **Clone repositori ini:**
   ```bash
   git clone <URL_REPO_GITHUB_KAMU>
   cd RetinaVision-AI