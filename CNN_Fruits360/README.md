# CNN Fruit Classification – Fruits-360 Dataset

## Project Overview

This project investigates the application of Convolutional Neural Networks (CNNs) for fruit image classification using the Fruits-360 dataset.

The work was developed as part of a Deep Learning practical assignment and includes:

* Architecture optimization using OVAT (One Variable At A Time)
* Overfitting analysis
* Early Stopping and Dropout regularization
* Feature map visualization
* Data augmentation experiments
* Transfer learning using EfficientNetB0
* Best and worst prediction analysis

---

## Dataset

**Dataset:** Fruits-360

Characteristics:

* RGB fruit images
* White background
* Image size: 100×100 pixels
* Multiple fruit categories

Dataset split:

* Training Set
* Validation Set
* Test Set

---

## Repository Structure

```text
## Repository Structure

```text
CNN_Fruits360/
│
├── notebooks/
│   ├── 01_OVAT_Experiments.ipynb
│   ├── 02_Overfitting_Analysis.ipynb
│   ├── 03_EarlyStopping_Dropout.ipynb
│   ├── 04_Feature_Maps.ipynb
│   ├── 05_Data_Augmentation.ipynb
│   ├── 06_EfficientNetB0.ipynb
│   └── 07_Best_and_Worst_Predictions.ipynb
│
├── scripts/
│   └── Python versions of all notebooks
│
├── experiments/
│   ├── experiment_summary.csv
│   └── experiment_summary.png
│
├── plots/
│   ├── T1_OVAT_experiments/
│   │   ├── Exp1/
│   │   ├── Exp2/
│   │   ├── Exp3/
│   │   ├── Exp4/
│   │   ├── Exp5/
│   │   ├── Exp6/
│   │   ├── Exp7/
│   │   ├── Exp8/
│   │   └── Exp9/
│   │
│   ├── T2_overfitting/
│   ├── T3_regularization/
│   ├── T4_feature_maps/
│   ├── T5_augmentation/
│   ├── T6_efficientnetb0/
│   └── best_worst_predictions/
│
└── results/
    ├── final_cnn_metrics.csv
    └── final_results.png
```

```

---

## Methodology

### 1. OVAT Experiments

The following parameters were evaluated independently:

* Number of filters
* Stride size
* Pooling strategy
* Padding strategy

The best architecture obtained was:

* Same Padding
* MaxPooling2D
* Filters: 32–64
* Stride = 1

---

### 2. Overfitting Analysis

The selected architecture was trained for an extended number of epochs without regularization to investigate overfitting behavior.

---

### 3. Regularization

The following techniques were applied:

* Early Stopping
* Dropout

These techniques improved model generalization and reduced overfitting.

---

### 4. Feature Map Visualization

Intermediate convolutional activations were visualized to better understand the learned features inside the CNN.

---

### 5. Data Augmentation

The following augmentation techniques were evaluated:

* Random Flip
* Random Rotation
* Random Zoom
* Random Contrast
* Gaussian Noise

---

### 6. Transfer Learning

EfficientNetB0 pretrained on ImageNet was used as a transfer learning baseline and compared with the custom CNN architecture.

---

## Final CNN Performance

| Metric             | Value  |
| ------------------ | ------ |
| Test Accuracy      | 96.72% |
| Test Loss          | 1.7816 |
| Macro Precision    | 96.62% |
| Macro Recall       | 96.19% |
| Macro F1-Score     | 96.11% |
| Weighted Precision | 97.07% |
| Weighted Recall    | 96.72% |
| Weighted F1-Score  | 96.60% |

---

## Notes

The trained model file (`fruit_cnn_model.keras`) is not included in this repository.

It can be reproduced by running:

```text
03_EarlyStopping_Dropout.ipynb
```

which automatically saves the trained model.
