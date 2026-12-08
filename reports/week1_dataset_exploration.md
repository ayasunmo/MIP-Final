# Week 1 — Dataset Exploration

## 1. Dataset Overview

The project uses the PneumoniaMNIST dataset, containing grayscale chest X-ray images for binary classification.

The dataset archive contains three official splits:

- Training set: 3,882 images.
- Validation set: 524 images.
- Test set: 624 images.

Each image has dimensions of 28 × 28 pixels and is stored as an unsigned 8-bit integer (`uint8`).

The labels are:

- `0` — Normal
- `1` — Pneumonia

## 2. Class Distribution

| Split | Total | Normal | Pneumonia |
|---|---:|---:|---:|
| Train | 3,882 | 388 (9.99%) | 3,494 (90.01%) |
| Validation | 524 | 135 (25.76%) | 389 (74.24%) |
| Test | 624 | 234 (37.50%) | 390 (62.50%) |
| **Total** | **5,030** | **757** | **4,273** |

## 3. Initial Observations

The training set has a strong class imbalance: approximately 90% of its images belong to the Pneumonia class.

The class proportions also differ across the official splits. This is important when interpreting model performance and comparing results.

Accuracy alone may not adequately describe classification behavior. Therefore, the project considers additional metrics, including precision, recall, F1-score, macro-F1, specificity and confusion matrices.

## 4. Dataset Integrity Requirements

The official train, validation and test splits are preserved.

During preprocessing and subsequent analysis, the following properties must remain consistent:

- Number of images and corresponding labels.
- Image dimensions: 28 × 28.
- Data type: `uint8`.
- Binary label values: 0 and 1.
- Original split membership.

## 5. Relevance to the Research Question

Dataset exploration establishes the baseline characteristics and evaluation constraints for the project.

Understanding the class distribution and image format is necessary before applying Original, CLAHE and Histogram Equalization preprocessing and comparing HOG + SVM with CNN models.