# Saved Models

Trained models are saved here. They are **not committed** to the repo (too large for GitHub).

## Classical ML Models (joblib)

| File | Model | Dataset | Features |
|------|-------|---------|----------|
| `svm_shape_model.joblib` | SVM | 5-shapes | HOG + ORB |
| `random_forest_shape_model.joblib` | Random Forest | 5-shapes | HOG + ORB |
| `scaler.joblib` | StandardScaler | 5-shapes | — |

## Deep Learning Models (Keras .h5)

| File | Architecture | Dataset |
|------|-------------|---------|
| `cnn_5shapes.h5` | 2 conv blocks + dense | 5-shapes |
| `cnn_4shapes.h5` | 2 conv blocks + dense | 4-shapes |

## How to save models (from notebook)

```python
from joblib import dump
dump(svm_model, 'models/svm_shape_model.joblib')
dump(scaler, 'models/scaler.joblib')

# For Keras
model.save('models/cnn_5shapes.h5')
```

## How to load models

```python
from joblib import load
svm_model = load('models/svm_shape_model.joblib')
scaler = load('models/scaler.joblib')

# For Keras
from tensorflow.keras.models import load_model
model = load_model('models/cnn_5shapes.h5')
```
