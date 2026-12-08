# Week 2 — Reproducible Image Preprocessing

## 1. Objective

The objective of Week 2 was to implement reproducible preprocessing methods for the PneumoniaMNIST dataset.

Three image conditions were prepared:

1. Original
2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
3. Histogram Equalization

These conditions provide consistent image inputs for the team's HOG + SVM and CNN experiments.

## 2. Preprocessing Methods

### Original

The original image is copied without changing its pixel values.

### CLAHE

CLAHE enhances local image contrast while limiting excessive contrast amplification.

Implementation parameters:

- OpenCV `clipLimit = 2.0`
- `tileGridSize = (4, 4)`

### Histogram Equalization

Global histogram equalization is applied independently to each grayscale image using OpenCV `cv2.equalizeHist()`.

## 3. Implementation

The reproducible implementation is located in:

`src/preprocessing_reproducibility.py`

The script processes all official dataset splits:

- Train
- Validation
- Test

It generates three compressed NPZ archives while preserving the corresponding labels.

## 4. Reproducibility

The source archive is stored in the repository root:

`pneumoniamnist.npz`

Run the following command from the repository root:

```powershell
python -m src.preprocessing_reproducibility --input .\pneumoniamnist.npz --output-dir .\outputs\malika_preprocessing\processed
```

The generated files are:

- `pneumoniamnist_original.npz`
- `pneumoniamnist_clahe.npz`
- `pneumoniamnist_hist_eq.npz`

All files are stored in:

`outputs/malika_preprocessing/processed/`

## 5. Data Preservation

The implementation preserves:

- Official train, validation and test split membership.
- Image dimensions: 28 × 28.
- Data type: `uint8`.
- Original labels and their ordering.
- Number of images in each split.

The original dataset archive is not modified.

## 6. Verification

The preprocessing implementation was executed successfully in the `preprocess` branch.

Three processed archives were generated from the repository's dataset archive.

Automated preprocessing tests also passed.

## 7. Relevance to the Research Question

The three preprocessing conditions establish a common experimental input basis for comparing HOG + SVM and CNN models.

The actual effect of preprocessing on classification performance must be evaluated separately using model results. Changes in image appearance or contrast alone do not establish improved classification performance.