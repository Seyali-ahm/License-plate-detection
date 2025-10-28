# License Plate Recognition System

### Automatic Vehicle Identification using Deep Learning

[![forthebadge made-with-python](http://ForTheBadge.com/images/badges/made-with-python.svg)](https://www.python.org/)

**Author:** Seyyed Ali Ahmadi  
[![GitHub followers](https://img.shields.io/github/followers/Seyali-ahm.svg?style=social&label=Follow&maxAge=2592000)](https://github.com/Seyali-ahm?tab=followers)

---

## 📘 Overview

This project implements a **real-time License Plate Recognition (LPR)** system using **Convolutional Neural Networks (CNNs)**.  
It detects and reads vehicle license plates from camera images with high accuracy and low inference latency.

The goal was to design an efficient deep learning pipeline that small businesses or smart-parking systems can deploy on affordable hardware (e.g., Jetson Nano, Raspberry Pi, or web servers).

---

## 🎯 Motivation

License-plate reading technologies are often restricted to law-enforcement or commercial parking systems because of their cost and complexity.  
This project aims to provide an **open, lightweight, and adaptable** solution that demonstrates how AI-based vehicle identification can be applied to:

- Smart parking and gate automation  
- Fleet and delivery management  
- Drive-through or automated pickup systems  
- Traffic monitoring and analytics  

---

## 🧩 Dataset

The dataset used consists of **synthetic Turkish license plates**, each rendered at a resolution of 1025 × 218 pixels.  
It includes **100,000 images** containing **33 valid characters** (digits 0–9 and letters excluding Q, W, X).

Each plate was preprocessed to grayscale and then passed through a noise-reduction and segmentation pipeline before training.  
Original dataset source: [Tolga Üstünkök – Atılım University](https://www.kaggle.com/tustunkok/synthetic-turkish-license-plates)

---

## ⚙️ Image Preprocessing Pipeline

1. **Grayscale conversion** – reduces channel complexity and improves contrast.  
2. **Adaptive thresholding** – isolates characters by enhancing edge boundaries.  
3. **Morphological erosion** – separates overlapping characters for cleaner segmentation.  
4. **Gaussian blur** – removes residual noise and smooths edges.  
5. **Contour detection** – locates individual character regions for the CNN classifier.  

Each extracted character is resized to **30 × 30 pixels**, producing a training dataset shaped as **(700,000, 30, 30, 1)**.

---

## 🧠 CNN Architecture

A compact CNN was designed for high inference speed while maintaining classification accuracy.

| Layer | Type | Output Shape | Notes |
|:------|:-----|:--------------|:------|
| 1 | Input | (30, 30, 1) | Grayscale image |
| 2 | Conv2D (40, 4×4) | (27, 27, 40) | ReLU activation |
| 3 | MaxPooling2D (2×2) | (13, 13, 40) | Downsampling |
| 4 | MaxPooling2D (2×2) | (6, 6, 40) | Compact feature map |
| 5 | Flatten | (1440) | Flattened features |
| 6 | Dense (20) | — | ReLU activation |
| 7 | Dense (33) | — | Softmax for 33 characters |

**Optimizer:** Adam  
**Loss Function:** Categorical Cross-Entropy  
**Trainable Parameters:** ≈ 30 K  
**Model Size:** < 3 MB — deployable on edge devices or browsers.

---

## 📈 Performance

Training converged rapidly — above 90 % character recognition accuracy within 5 epochs and > 97 % after 10 epochs.  
Batch size = 20.  
Testing demonstrated sub-50 ms inference per frame on a mid-range GPU.

---

## ✅ Key Results

- End-to-end license-plate reading with > 95 % overall accuracy  
- Fully modular pipeline for segmentation + character classification  
- Lightweight model (≈ 3 MB) deployable on edge devices  
- Flake8-compliant, ready for integration into real-world systems

---

## 🧰 Technology Stack

- **Python 3.10+**  
- **OpenCV**, **NumPy**, **Matplotlib**  
- **TensorFlow / Keras**  
- **Scikit-learn**  
- **Flake8** (for code style compliance)

---

## 🚀 Getting Started

```bash
# 1. Clone repository
git clone https://github.com/Seyali-ahm/License-Plate-Recognition.git
cd License-Plate-Recognition

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add new plate images
cp your_images/*.jpg data/raw/

# 4. Run prediction
python src/models/predict_model.py
```

---

## 📂 Project Structure

```
License-Plate-Recognition/
│
├── data/
│   ├── raw/          ← Input images
│   ├── processed/    ← Cleaned & preprocessed data
│   └── interim/      ← Intermediate outputs
│
├── models/           ← Trained weights & predictions
├── src/
│   ├── data/         ← Data loading & transformation
│   ├── models/       ← Training & inference scripts
│   └── visualization/← Plotting & evaluation tools
│
├── requirements.txt
├── setup.py
└── README.md
```

---

## 🔬 Future Improvements

- [x] CNN created and validated  
- [ ] Full PyTest suite for automated testing  
- [ ] Documentation expansion (API & architecture)  
- [ ] Refactor preprocessing for noisy real-world images  
- [ ] Experiment with YOLOv8-based detection for end-to-end recognition  

---

### 🧠 Acknowledgements
- Dataset courtesy of [Tolga Üstünkök, Atılım University, Turkey](https://www.kaggle.com/tustunkok/synthetic-turkish-license-plates)  
- CNN diagram inspiration adapted from open deep-learning visualizations  

---

This project is part of my applied computer-vision research portfolio.  
For more of my work in **AI & LLM systems**, visit [my GitHub profile →](https://github.com/Seyali-ahm).
