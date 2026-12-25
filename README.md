# 👁️ RetinaVision AI
### Deep Learning-Based Diabetic Retinopathy Severity Classification with Grad-CAM Explainability

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://retinavision-ai-hwvfuxqr95v4hwphzmeiaa.streamlit.app/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ICDR](https://img.shields.io/badge/Standard-5--Class%20ICDR-0A66C2)](https://retinavision-ai-hwvfuxqr95v4hwphzmeiaa.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<div align="center">
  <img src="https://img.shields.io/badge/Best%20Accuracy-70.4%25-brightgreen" alt="Best validation accuracy">
  <img src="https://img.shields.io/badge/Models-2-blue" alt="Two models">
  <img src="https://img.shields.io/badge/Classes-5-purple" alt="5 ICDR classes">
  <img src="https://img.shields.io/badge/Dataset-5%2C500%20Images-8B5CF6" alt="5,500 stratified images">
</div>

<div align="center">
  <h3>Clearer screening support, transparent visual focus.</h3>
  <p>Analyze · Compare · Explain</p>
</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Data Preprocessing](#-data-preprocessing)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Detailed Per-Class Performance](#-detailed-per-class-performance)
- [Error Analysis](#-error-analysis)
- [Comprehensive Model Comparison](#-comprehensive-model-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [Contributors](#-contributors)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)
- [Contact](#-contact)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview

**RetinaVision AI** is a web-based deep learning prototype designed to classify Diabetic Retinopathy (DR) severity from retinal fundus images using the **5-class ICDR** scale. It compares two convolutional architectures—**EfficientNet-B0** and **ResNet-18**—and provides **Grad-CAM** heatmaps to highlight image regions influencing each prediction.

### 🎓 Academic Context

- **Developer:** Rafi Nasywa Pratama (`Anta-Rixa`)
- **Course:** Machine Learning
- **Project Type:** Final Practical Examination (UAP)
- **Theme:** Healthcare / Medical Imaging Support
- **Data Type:** Retinal Fundus Images

### 🌟 Project Highlights

- Two deep learning architectures: **EfficientNet-B0** and **ResNet-18**.
- Stratified dataset split of **5,500 images** (**4,400 train** / **1,100 validation**) across **5 ICDR classes**.
- Best validation accuracy of **70.4%** and QWK of **0.547** (**ResNet-18**).
- Interactive Streamlit interface with image upload, Grad-CAM visualization, model comparison, and ICDR guide.
- Raw dataset excluded from GitHub to keep the repository lightweight and cloud deployment stable.

> RetinaVision AI is an academic prototype for DR severity classification, not a medical diagnosis device. Consult qualified ophthalmologists for clinical decisions.

---

## 📊 Dataset

### Dataset Information

| Attribute | Description |
|---|---|
| Dataset | Stratified Retinal Fundus Dataset (5-class ICDR) |
| Source | Local / Colab training split (raw dataset not committed) |
| Total Stratified Images | 5,500 |
| Training Split (80%) | 4,400 |
| Validation Split (20%) | 1,100 |
| Classes | 5 (0: No DR, 1: Mild NPDR, 2: Moderate NPDR, 3: Severe NPDR, 4: Proliferative DR) |
| Color Format | RGB (3 channels) |
| Dataset Distribution | Stratified across ICDR severity levels |

### Class Distribution

| Class (ICDR) | Training | Validation | Total |
|---|---:|---:|---:|
| `0 - No DR` (Normal) | [TBD] | [TBD] | [TBD] |
| `1 - Mild NPDR` (Mild) | [TBD] | [TBD] | [TBD] |
| `2 - Moderate NPDR` (Moderate) | [TBD] | [TBD] | [TBD] |
| `3 - Severe NPDR` (Severe) | [TBD] | [TBD] | [TBD] |
| `4 - Proliferative DR` (Proliferative) | [TBD] | [TBD] | [TBD] |
| **Total (5 classes)** | **4,400** | **1,100** | **5,500** |

### 📈 Data Distribution Visualization

```text
Training     80%  ████████████████████████████████  4,400
Validation   20%  ████████                          1,100
```

### ⚖️ Dataset Balance

Stratified sampling preserves class proportions between training and validation sets. Evaluation metrics are tracked via `outputs/metrics.json` and `outputs/metrics_resnet18.json`.

---

## ⚙️ Data Preprocessing

Both architectures are evaluated on the same 1,100-image validation split with consistent ICDR label mapping (`0`–`4`).

```text
Retinal Fundus Images (5,500 stratified)
    ↓
Stratified Train/Val Split (80 / 20)
    ↓
RGB Conversion & Resize / Normalization (utils.py)
    ↓
Model Inference (EfficientNet-B0 / ResNet-18)
    ↓
Metrics & Confusion Matrix (outputs/*.json, outputs/*.png)
```

### Preprocessing Configuration

| Model | Checkpoint | Metrics File |
|---|---|---|
| EfficientNet-B0 | `models/best_model.pth` | `outputs/metrics.json` |
| ResNet-18 | `models/best_resnet18.pth` | `outputs/metrics_resnet18.json` |

---

## 🏗️ Models Architecture

### 1️⃣ EfficientNet-B0

Compound-scaled convolutional architecture balancing parameter count and feature representation for 5-class ICDR classification.

- **Checkpoint:** `models/best_model.pth`
- **Training Script:** `train.py`

### 2️⃣ ResNet-18

Residual convolutional network using skip connections to stabilize gradient flow and capture retinal lesion patterns.

- **Checkpoint:** `models/best_resnet18.pth`
- **Training Script:** `train.py`

---

## 📊 Performance Comparison

### 🏆 Overall Model Performance

Evaluated on the validation split (`val_size = 1,100`):

| Model | Accuracy | QWK | Macro-F1 | Val Size |
|---|---:|---:|---:|---:|
| EfficientNet-B0 | 66.5% | 0.536 | 0.451 | 1100 |
| **ResNet-18** | **70.4%** | **0.547** | 0.436 | 1100 |

### 📈 Performance Visualization

```text
ResNet-18        ███████████████████████████████████████   70.4%
EfficientNet-B0  █████████████████████████████████████     66.5%
```

### 💻 Confusion Matrices

- EfficientNet-B0: `outputs/confusion_matrix.png`
- ResNet-18: `outputs/confusion_matrix_resnet18.png`

---

## 🎯 Detailed Per-Class Performance

Refer to `outputs/metrics.json` and `outputs/metrics_resnet18.json` for full per-class statistics and epoch histories.

---

## 🔍 Error Analysis

- Inspect `outputs/confusion_matrix.png` and `outputs/confusion_matrix_resnet18.png` to compare inter-class confusion across adjacent NPDR grades (`1`, `2`, `3`).
- Use **Grad-CAM** in the app to verify whether model attention focuses on retinal structures or border artifacts.

### ⚠️ Evaluation Limitations

- Fundus illumination, camera quality, and uncalibrated probabilities can affect predictions.
- Model outputs do not replace clinical grading by an ophthalmologist.

---

## 📊 Comprehensive Model Comparison

| Model | Strengths | Weaknesses | Suggested Use |
|---|---|---|---|
| **EfficientNet-B0** | Higher Macro-F1 (0.451) in current run | Lower Accuracy (66.5%) and QWK (0.536) | Balanced class-level F1 comparison |
| **ResNet-18** | Higher Accuracy (70.4%) and QWK (0.547) | Slightly lower Macro-F1 (0.436) | Default ordinal/agreement-oriented view |

---

## 🎨 Key Features

### 🔬 Analisis Citra Retina
- Upload JPG/PNG fundus images.
- Switch between `EfficientNet-B0` and `ResNet-18`.
- Display ICDR class prediction, probability score, severity badge, and Grad-CAM overlay.

### 📊 Perbandingan & Evaluasi Model
- Compare Accuracy, QWK, Macro-F1, and validation size.
- View confusion matrices and JSON-backed evaluation metrics.

### 📖 Panduan 5 Kategori DR
- Reference definitions for ICDR stages `0` through `4`.

---

## 🚀 Installation

### Prerequisites

- Python 3.11+
- Git and pip
- Virtual environment (`.venv`)

### Step 1: Clone Repository

```bash
git clone https://github.com/Anta-Rixa/RetinaVision-AI.git
cd RetinaVision-AI
```

### Step 2: Create and Activate Virtual Environment (Windows)

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### Step 3: Install Dependencies

```cmd
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Check Models and Outputs

```text
models/
├── best_model.pth
└── best_resnet18.pth

outputs/
├── metrics.json
├── metrics_resnet18.json
├── confusion_matrix.png
└── confusion_matrix_resnet18.png
```

### Step 5: Run Streamlit Application

```cmd
streamlit run app.py
```

---

## 💻 Usage

1. Open `http://localhost:8501` (or the Streamlit Cloud URL).
2. Choose `EfficientNet-B0` or `ResNet-18` in the sidebar.
3. Upload a fundus image to inspect the ICDR prediction and Grad-CAM heatmap.
4. Switch tabs to inspect **Perbandingan & Evaluasi Model** and **Panduan 5 Kategori DR**.

---

## 🌐 Live Demo

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://retinavision-ai-hwvfuxqr95v4hwphzmeiaa.streamlit.app/)

- **Public Demo:** https://retinavision-ai-hwvfuxqr95v4hwphzmeiaa.streamlit.app/
- **Repository:** https://github.com/Anta-Rixa/RetinaVision-AI

---

## 📁 Project Structure

```text
RetinaVision-AI/
├── models/
│   ├── best_model.pth
│   └── best_resnet18.pth
├── outputs/
│   ├── metrics.json
│   ├── metrics_resnet18.json
│   ├── confusion_matrix.png
│   └── confusion_matrix_resnet18.png
├── app.py
├── gradcam.py
├── train.py
├── utils.py
├── requirements.txt
├── run_app.bat
├── run_train.bat
├── .gitignore
└── README.md
```

---

## 🛠️ Technologies Used

- **Deep Learning:** PyTorch, Torchvision
- **Web App:** Streamlit, Custom CSS
- **Image & Explainability:** Pillow, NumPy, Grad-CAM (`gradcam.py`)
- **Evaluation:** Scikit-learn, Matplotlib

---

## 📈 Future Improvements

- Add external cross-dataset validation and calibration metrics.
- Include per-class precision/recall/F1 tables directly from JSON artifacts.
- Add automated CI checks for checkpoint and metric consistency.

---

## 📚 References

- International Clinical Diabetic Retinopathy (ICDR) Disease Severity Scale.
- He, K., et al. (2016). *Deep Residual Learning for Image Recognition* (ResNet).
- Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*.
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks*.

---

## 👩‍💻 Contributors

- **Rafi Nasywa Pratama** — GitHub: [@Anta-Rixa](https://github.com/Anta-Rixa)

---

## 🙏 Acknowledgments

- Machine Learning UAP coursework and lab resources.
- PyTorch and Streamlit open-source communities.

---

## 📞 Contact

- **Repository:** https://github.com/Anta-Rixa/RetinaVision-AI
- **Live Demo:** https://retinavision-ai-hwvfuxqr95v4hwphzmeiaa.streamlit.app/
- **Developer:** https://github.com/Anta-Rixa

---

<div align="center">
  <h3>⭐ Star this repository if you found it helpful!</h3>
  <p>Made for the Machine Learning Final Project (UAP).</p>
</div>

---

## 📄 License
Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

The underlying retinal fundus dataset remains subject to its original source and licensing terms.

---

## 📊 Quick Stats

<div align="center">

| Metric | Value |
|---|---|
| Best Accuracy | 70.4% (ResNet-18) |
| Best QWK | 0.547 (ResNet-18) |
| Best Macro-F1 | 0.451 (EfficientNet-B0) |
| Models | 2 |
| Classes | 5 (ICDR) |
| Stratified Dataset | 5,500 (4,400 train / 1,100 val) |

</div>

---

**Last Updated:** December 2026