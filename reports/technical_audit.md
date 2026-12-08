# Technical Audit — MIP Final Project

## 1. Purpose

This document summarizes the technical characteristics, preprocessing implementation, dataset integrity findings and evaluation limitations of the MIP Final project.

It distinguishes between results independently reproduced in the `preprocess` branch and historical team results retained for research context.

## 2. Dataset Profile

The PneumoniaMNIST archive contains 5,030 grayscale images.

| Split | Images | Normal | Pneumonia |
|---|---:|---:|---:|
| Train | 3,882 | 388 | 3,494 |
| Validation | 524 | 135 | 389 |
| Test | 624 | 234 | 390 |

All images have dimensions of 28 × 28 pixels and use the `uint8` data type.

The class distribution is imbalanced, particularly in the training split. Therefore, accuracy should be interpreted alongside precision, recall, F1-score, macro-F1 and specificity.

## 3. Preprocessing Implementation

The reproducible preprocessing implementation is:

`src/preprocessing_reproducibility.py`

It supports three methods:

- Original: returns a copy of the original image.
- CLAHE: uses OpenCV `clipLimit=2.0` and `tileGridSize=(4,4)`.
- Histogram Equalization: applies `cv2.equalizeHist()` independently to each grayscale image.

The implementation processes Train, Validation and Test while preserving labels, split membership, image dimensions and data type.

Three processed NPZ archives were successfully generated in:

`outputs/malika_preprocessing/processed/`

## 4. Preprocessing Quality Audit

The quality audit is implemented in:

`src/preprocessing_quality_audit.py`

It measures mean per-image pixel standard deviation and the percentage of near-extreme pixels (intensity values <=5 or >=250).

| Split | Original contrast | CLAHE contrast | Histogram Equalization contrast |
|---|---:|---:|---:|
| Train | 35.38 | 53.83 | 74.14 |
| Validation | 36.97 | 55.07 | 74.13 |
| Test | 38.13 | 56.40 | 74.04 |

Histogram Equalization also produces approximately 4.7% near-extreme pixels, compared with approximately 0.1–0.3% for Original and CLAHE.

These measurements describe image intensity changes, not classification performance.

The audit successfully generated nine split/method records and a comparison figure.

## 5. Dataset Integrity Audit

The exact duplicate audit is implemented in:

`src/dataset_integrity_audit.py`

It uses SHA-256 hashes of image pixel data to identify exact duplicates.

The reproduced results are:

- 26 exact duplicate groups in total.
- 18 groups within individual splits.
- 8 groups spanning Train and Validation.
- 18 image records in cross-split groups.
- 0 groups with conflicting labels.
- 0 exact duplicate groups connecting Test with another split.

No images were removed or modified.

This audit identifies exact image matches only. It does not establish patient-level overlap or detect near-duplicates.

## 6. Automated Testing

The following tests were executed successfully in the current `preprocess` branch:

| Test file | Result |
|---|---|
| `tests/test_preprocessing.py` | 2 passed |
| `tests/test_dataset_contract.py` | 1 passed |
| **Total** | **3 passed** |

These tests cover the current preprocessing and dataset contract checks.

The complete team test suite has not been independently revalidated in this branch after the addition of these files.

## 7. Historical Team Model Results

The original project documentation contains previously saved CNN and SVM validation results.

These include:

- CNN validation summaries for Original, CLAHE and Histogram Equalization.
- SVM Week 3 baseline validation results.
- SVM Week 4 optimized validation results.
- A Week 5 comparison reconstructed from saved team evidence.

These results are retained as historical team evidence and are not presented as newly generated model experiments in the current `preprocess` branch.

The original CNN checkpoints and personal CNN experiments are separate from the team's CNN architecture and must not be mixed.

## 8. Technical Limitations

1. Exact duplicate detection does not prove patient-level overlap.
2. The dataset does not provide patient identifiers for a patient-level split audit.
3. Increased image contrast does not establish improved classification performance.
4. Different model architectures and training procedures limit causal comparisons between SVM and CNN.
5. Validation and test results must remain separate.
6. Historical team model results require their original artifacts and provenance for independent reproduction.

## 9. Conclusion

The current `preprocess` branch contains a reproducible preprocessing implementation, quantitative image-quality audit, exact duplicate analysis and automated tests.

These components establish a data preparation and evaluation reliability layer for the broader team research project.

The technical findings support transparent interpretation of the team's model experiments without claiming ownership of model development performed by other team members.