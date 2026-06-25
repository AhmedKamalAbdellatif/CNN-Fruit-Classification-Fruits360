# CNN Fruit Classification – Fruits-360 Dataset

## Project Overview

This repository presents a CNN-based fruit image classification project using the Fruits-360 dataset.

The project focuses on developing, evaluating, and improving Convolutional Neural Network (CNN) models for fine-grained fruit classification. The work was developed as part of a Deep Learning practical assignment and emphasizes a systematic experimental workflow rather than only training a single model.

The project includes:

* Data loading and preprocessing
* Custom CNN model development
* Controlled architecture experiments using OVAT (One Variable At A Time)
* Overfitting analysis
* Early Stopping and Dropout regularization
* Feature map visualization
* Data augmentation experiments
* Transfer learning comparison using EfficientNetB0
* Best-case and worst-case prediction analysis

---

## Dataset

**Dataset:** Fruits-360

The Fruits-360 dataset contains standardized fruit images captured against a clean white background.

### Dataset Characteristics

* RGB images
* Image size: 100 × 100 pixels
* Single fruit object per image
* Multiple fruit categories
* Clean and uniform background

### Data Split

The dataset was organized into:

* Training set
* Validation set
* Test set

The dataset itself is not included in this repository due to size considerations. It can be downloaded from Kaggle:

```text
https://www.kaggle.com/datasets/moltean/fruits
```

---

## Preprocessing

The main preprocessing step was pixel-value rescaling:

```text
[0, 255] → [0, 1]
```

This was applied using:

```python
tf.keras.layers.Rescaling(1./255)
```

Rescaling helps stabilize training by keeping input values within a smaller numerical range, which improves gradient behavior during optimization.

No additional resizing was required because the selected Fruits-360 version already contains 100 × 100 images. Grayscale conversion was not applied because color is an important discriminative feature for fruit classification.

---

## Repository Structure

```text
CNN-Fruit-Classification-Fruits360/
│
├── CNN_Fruits360/
│   │
│   ├── notebooks/
│   │   ├── 01_OVAT_Experiments.ipynb
│   │   ├── 02_Overfitting_Analysis.ipynb
│   │   ├── 03_EarlyStopping_Dropout.ipynb
│   │   ├── 04_Feature_Maps.ipynb
│   │   ├── 05_Data_Augmentation.ipynb
│   │   ├── 06_EfficientNetB0.ipynb
│   │   └── 07_Best_and_Worst_Predictions.ipynb
│   │
│   ├── scripts/
│   │   └── Python versions of the notebooks
│   │
│   ├── experiments/
│   │   ├── experiment_summary.csv
│   │   └── experiment_summary.png
│   │
│   ├── plots/
│   │   ├── T1_OVAT_experiments/
│   │   ├── T2_overfitting/
│   │   ├── T3_regularization/
│   │   ├── T4_feature_maps/
│   │   ├── T5_augmentation/
│   │   ├── T6_efficientnetb0/
│   │   └── best_worst_predictions/
│   │
│   └── results/
│       ├── final_cnn_metrics.csv
│       └── final_results.png
│
├── README.md
└── requirements.txt
```

---

## Methodology

### 1. Baseline CNN Development

A custom CNN architecture was developed using TensorFlow/Keras. The baseline model was used as a starting point for controlled architecture experiments.

The CNN architecture was based on:

* Convolutional layers for feature extraction
* MaxPooling layers for spatial downsampling
* Flatten layer
* Dense layers for classification
* Softmax output layer for multi-class prediction

---

### 2. OVAT Architecture Experiments

A controlled One Variable At A Time (OVAT) methodology was used to study how different CNN design choices affect performance.

The following parameters were tested independently:

* Number of filters
* Stride size
* Padding strategy
* Pooling method

The best custom architecture was selected based on experimental performance.

### Selected Architecture

```text
Padding: Same
Filters: 32–64
Stride: 1
Pooling: MaxPooling2D
```

---

### 3. Overfitting Analysis

The selected architecture was trained for an extended number of epochs without regularization to analyze overfitting behavior.

The model achieved very high training and validation accuracy, but the test loss increased significantly, indicating reduced generalization stability.

---

### 4. Regularization

To improve generalization, the following techniques were applied:

* Early Stopping
* Dropout with rate 0.3

These techniques helped control overfitting and improved the final test accuracy of the custom CNN.

---

### 5. Feature Map Visualization

Intermediate feature maps were extracted from convolutional layers to better understand what the CNN learned internally.

The visualization showed that:

* Early convolutional layers detect simple visual patterns such as edges, contours, and silhouettes.
* Deeper convolutional layers produce more selective and abstract activations related to discriminative fruit features.

This step was included to make the model more interpretable instead of only reporting accuracy values.

---

### 6. Data Augmentation

Data augmentation was tested to evaluate model robustness under transformed input images.

The following augmentation techniques were applied:

* Random horizontal flip
* Random rotation
* Random zoom
* Random contrast
* Gaussian noise

Although augmentation reduced raw accuracy on the highly controlled Fruits-360 test set, it reduced test loss and improved robustness by preventing pixel-level memorization.

---

### 7. Transfer Learning with EfficientNetB0

EfficientNetB0 pretrained on ImageNet was used as a transfer learning model and compared with the custom CNN.

Main modifications included:

* Increasing input size from 100 × 100 to 224 × 224
* Using EfficientNetB0 as a frozen feature extractor
* Replacing Flatten with GlobalAveragePooling2D
* Adding a custom classification head
* Using a lower learning rate

---

## Final Results

### Custom CNN Performance

| Metric             |  Value |
| ------------------ | -----: |
| Test Accuracy      | 96.72% |
| Test Loss          | 1.7816 |
| Macro Precision    | 96.62% |
| Macro Recall       | 96.19% |
| Macro F1-Score     | 96.11% |
| Weighted Precision | 97.07% |
| Weighted Recall    | 96.72% |
| Weighted F1-Score  | 96.60% |

---

### Custom CNN vs EfficientNetB0

| Metric           | Custom CNN | EfficientNetB0 |
| ---------------- | ---------: | -------------: |
| Test Accuracy    |     96.72% |         98.02% |
| Test Loss        |     1.7816 |         0.2494 |
| Macro Precision  |     96.62% |         97.78% |
| Macro Recall     |     96.19% |         97.67% |
| Input Resolution |  100 × 100 |      224 × 224 |
| Pre-training     |       None |       ImageNet |

EfficientNetB0 achieved the best overall performance, while the custom CNN provided a simpler and less computationally expensive solution with strong classification accuracy.

---

## Key Learnings

This project helped reinforce several important Deep Learning concepts:

* CNN architecture choices have a strong effect on classification performance.
* Padding, stride, filters, and pooling should be tested systematically.
* High training accuracy alone is not enough; test loss and generalization behavior must also be analyzed.
* Dropout and Early Stopping can improve generalization.
* Feature map visualization helps explain what CNN layers learn internally.
* Transfer learning can significantly improve performance, especially when using pretrained models such as EfficientNetB0.

---

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/AhmedKamalAbdellatif/CNN-Fruit-Classification-Fruits360.git
cd CNN-Fruit-Classification-Fruits360
```

### 2. Install Requirements

```bash
pip install -r requirements.txt
```

### 3. Download the Dataset

Download the Fruits-360 dataset from Kaggle and place it in the expected data directory.

Example structure:

```text
data/
└── fruits360/
    └── fruits-360_100x100/
        └── fruits-360/
            ├── Training/
            └── Test/
```

### 4. Run the Notebooks

Recommended order:

```text
01_OVAT_Experiments.ipynb
02_Overfitting_Analysis.ipynb
03_EarlyStopping_Dropout.ipynb
04_Feature_Maps.ipynb
05_Data_Augmentation.ipynb
06_EfficientNetB0.ipynb
07_Best_and_Worst_Predictions.ipynb
```

---

## Model File

The trained model file is not included in this repository.

It can be reproduced by running:

```text
03_EarlyStopping_Dropout.ipynb
```

This notebook trains the final custom CNN model and saves it as:

```text
fruit_cnn_model.keras
```

---

## Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Pandas
* Matplotlib
* Scikit-learn
* EfficientNetB0
* Google Colab / Local Python Environment

---

## Project Type

This repository focuses on the CNN-based fruit classification part of a broader academic Deep Learning assignment.

The purpose of this repository is to present the CNN workflow, experiments, results, and model analysis in a clear and reproducible way.

---

## Author

**Ahmed Kamal Abdellatif**

Master's Student in Mechatronics
University of Siegen / ISEP Erasmus+ Exchange
Interested in Deep Learning, Computer Vision, Robotics, and Autonomous Systems
