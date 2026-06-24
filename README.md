# Shape Classification using Computer Vision & Machine Learning

A comprehensive benchmark comparing classical ML (SVM, Random Forest, Logistic Regression, Decision Tree, XGBoost) and deep learning (CNN) approaches for geometric shape classification, using two datasets of varying complexity.

**Course project — IDC409, IISER Mohali (Group 3)**

---

## 🎯 Problem Statement

Classify geometric shapes from images using computer vision feature extraction and multiple ML/DL models. Two datasets are evaluated:

- **Dataset 1 (5-shapes):** Circle, Hexagon, Pentagon, Square, Triangle — colour images of varying sizes, generated using Python's Turtle library
- **Dataset 2 (4-shapes):** Circle, Star, Triangle, Square — simpler black-and-white images from Kaggle

---

## 🔬 What This Project Covers

### Feature Extraction (Classical ML)
| Method | Description |
|--------|-------------|
| **HOG** | Histogram of Oriented Gradients — captures edge and gradient structure |
| **ORB** | Oriented FAST and Rotated BRIEF — keypoint descriptors, rotation-invariant |
| **Contour features** | Area, perimeter, solidity, aspect ratio, circularity from binary contours |

### Models Evaluated

**Classical ML (sklearn):**
- Support Vector Machine (SVM) with HOG + ORB features
- Random Forest with HOG + ORB features
- Logistic Regression, Decision Tree, SVM, XGBoost (4-shape benchmark)

**Deep Learning:**
- Custom CNN (2 conv blocks + BatchNorm + MaxPool + Dense) — 5-shape dataset
- Custom CNN — 4-shape dataset

### Evaluation
- Accuracy scores (train + test)
- Confusion matrices
- ROC curves with per-class AUC scores
- Cross-model accuracy comparison (bar chart)

---

## 📊 Results Summary

### 5-Shape Dataset (HOG + ORB features)

| Model | Test Accuracy |
|-------|--------------|
| SVM | ~93% |
| Random Forest | ~91% |
| CNN (2 conv blocks) | ~95% |

### 4-Shape Dataset (Contour features)

| Model | Train Accuracy | Test Accuracy |
|-------|---------------|--------------|
| Logistic Regression | ~98% | ~96% |
| Decision Tree | 100% | ~94% |
| Random Forest | 100% | ~97% |
| SVM | ~99% | ~97% |
| XGBoost | ~99% | ~97% |
| CNN | — | ~98% |

> Note: 4-shape dataset is simpler (no colour/size variation) — hence higher accuracies across all models.

**Key insight:** Classical ML with good hand-crafted features (HOG + contour) is competitive with CNNs on simple datasets. CNNs pull ahead on the more complex 5-shape dataset with colour and size variation.

---

## 📁 Repository Structure

```
shape-classification-cv/
│
├── notebooks/
│   └── shape_classification.ipynb   # Full pipeline: both datasets, all models
│
├── src/
│   ├── feature_extraction.py        # HOG, ORB, contour feature extractors
│   └── evaluate.py                  # Confusion matrix and ROC curve utilities
│
├── data/
│   └── README.md                    # Dataset info and download links
│
├── models/
│   └── README.md                    # Saved model info (.joblib / .h5)
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/asrith-varma-astro/shape-classification-cv.git
cd shape-classification-cv
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Get the data
- **4-shape dataset:** Download from [Kaggle](https://www.kaggle.com/) — search "geometric shapes 4 class"
- **5-shape dataset:** Generated with Turtle (see `data/README.md`)

Place datasets in `data/5-shapes/` and `data/4-shapes/` respectively.

### 4. Run the notebook
```bash
jupyter notebook notebooks/shape_classification.ipynb
```

---

## 🛠️ Tech Stack

- **Computer Vision:** OpenCV (cv2), scikit-image (HOG)
- **Classical ML:** scikit-learn (SVM, RF, LR, DT), XGBoost
- **Deep Learning:** TensorFlow / Keras (CNN with Conv2D, BatchNorm, MaxPool)
- **Visualisation:** Matplotlib, Seaborn, Plotly
- **Utilities:** NumPy, Pandas, joblib (model saving/loading)

---

## 🧠 Feature Extraction Details

### HOG (Histogram of Oriented Gradients)
```python
hog(gray_img, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys')
```
Captures local gradient direction distributions — robust to colour and illumination changes.

### ORB (Oriented FAST + Rotated BRIEF)
```python
orb = cv2.ORB_create()
keypoints, descriptors = orb.detectAndCompute(gray_img, None)
```
Detects keypoints and computes binary descriptors — rotation and scale invariant.

### Contour-based features (4-shape dataset)
Extracts: area, perimeter, solidity, aspect ratio, circularity — directly computed from binary contour, lightweight and highly discriminative for simple geometric shapes.

---

## 🏗️ CNN Architecture (5-shape dataset)

```
Input: (64, 64, 1) grayscale
→ Conv2D(16, 3×3, relu) → BatchNorm → MaxPool(2×2)
→ Conv2D(32, 3×3, relu) → BatchNorm → MaxPool(2×2)
→ Flatten → Dense(64, relu) → Dense(5, softmax)
```

---

## 💡 Key Takeaways

1. **HOG outperforms ORB** for shape classification — gradient histograms capture shape structure better than keypoint descriptors for regular geometric forms.
2. **Contour features are surprisingly powerful** — circularity and solidity alone can distinguish circles from polygons with very high accuracy.
3. **Simpler datasets don't need CNNs** — on the 4-shape black-and-white dataset, XGBoost with contour features matches CNN performance at a fraction of the compute.
4. **Colour + size variation (5-shape) is harder** — classical ML accuracy drops vs CNN here, showing where deep learning genuinely adds value.

---

## 📂 Datasets

| Dataset | Classes | Source | Variation |
|---------|---------|--------|-----------|
| 5-shapes | Circle, Hexagon, Pentagon, Square, Triangle | Generated (Turtle) | Color, size |
| 4-shapes | Circle, Star, Triangle, Square | Kaggle | None (B&W, uniform) |

---

## 👤 Authors

**Samanthapudi Asrith Varma** and Group 3  
BS-MS Physics + Data Science Minor, IISER Mohali  
Course: IDC409  
[LinkedIn](https://www.linkedin.com/in/samanthapudi-asrith-varma-577068263) · [GitHub](https://github.com/asrith-varma-astro)
