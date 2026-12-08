# Individual Contribution — Malika Elmuratova

## Role in the team project

My individual contribution focuses on dataset exploration, reproducible image preprocessing, preprocessing quality assurance, dataset integrity, and evaluation reliability.

My work supports the shared research question:

**How do contrast-enhancement preprocessing methods (Original, CLAHE and Histogram Equalization) affect PneumoniaMNIST classification, and does the effect differ between HOG + SVM and CNN models?**

## Weekly responsibilities and evidence

| Week | Individual responsibility | Evidence / output |
|---|---|---|
| Week 1 | Dataset exploration: official splits, class distribution, image dimensions and intensity characteristics | Dataset exploration report and analysis |
| Week 2 | Reproducible Original, CLAHE and Histogram Equalization preprocessing | `src/preprocessing_reproducibility.py` and processed dataset archives |
| Week 3 | Quantitative preprocessing quality assurance: contrast, near-extreme pixels, image shape, dtype and label preservation | `src/preprocessing_quality_audit.py`, CSV results and comparison figure |
| Week 4 | Dataset integrity and exact duplicate analysis across official splits | `src/dataset_integrity_audit.py`, integrity CSV files and JSON report |
| Week 5 | Team result alignment, source verification and cross-model comparison reliability | Team comparison analysis and supporting documentation |

## Verified technical contribution

The preprocessing implementation supports three conditions:

- Original: preserves the original pixel values.
- CLAHE: uses `clipLimit=2.0` and `tileGridSize=(4,4)`.
- Histogram Equalization: applies OpenCV histogram equalization independently to each grayscale image.

The preprocessing quality audit was executed on all three official dataset splits. It generated nine split/method quality records and a comparison figure.

The dataset integrity audit identified 26 exact duplicate groups, including 8 groups spanning training and validation splits. No conflicting labels were found.

Automated tests for preprocessing and dataset integrity passed in the current `preprocess` branch.

## Attribution and responsibility boundaries

The HOG + SVM optimization pipeline belongs to the teammate responsible for SVM.

The team's CNN architecture and training pipeline belong to the teammate responsible for CNN.

My contribution focuses on the data preparation, quality assurance, integrity checks and evaluation-support layer. Saved personal CNN experiments, where discussed, are supplementary experiments and must not be substituted for the team's CNN results.

## Research limitations

- Increased image contrast does not necessarily mean improved classification performance.
- Exact image duplicates do not establish patient-level overlap.
- Validation and test results must remain separate.
- Comparisons between saved model configurations do not automatically establish a causal preprocessing effect.
- Accuracy should be interpreted together with class-sensitive metrics.