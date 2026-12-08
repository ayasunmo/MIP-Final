# Source Provenance — MIP Final Project

## 1. Purpose

This document identifies the sources of the datasets, implementation files, experimental artifacts and historical results used in the MIP Final project.

It distinguishes original team materials from the individual preprocessing and data-audit contributions documented in the `preprocess` branch.

## 2. Dataset Source

**Dataset:** PneumoniaMNIST

The project uses the supplied `pneumoniamnist.npz` archive.

The archive contains:
- `train_images`
- `train_labels`
- `val_images`
- `val_labels`
- `test_images`
- `test_labels`

The dataset was used for exploration, preprocessing, image-quality analysis and dataset-integrity checks.

No images or labels were intentionally removed or modified during the integrity audit.

## 3. Individual Implementation

The following files represent the individual preprocessing and data-audit contribution in the `preprocess` branch:

| File | Purpose |
|---|---|
| `src/preprocessing_reproducibility.py` | Reproducible Original, CLAHE and Histogram Equalization preprocessing |
| `src/preprocessing_quality_audit.py` | Quantitative preprocessing quality analysis |
| `src/dataset_integrity_audit.py` | Dataset split and exact duplicate analysis |
| `tests/test_preprocessing.py` | Preprocessing tests |
| `tests/test_dataset_contract.py` | Dataset contract tests |

The extended preprocessing implementation is kept in a separate module to avoid overwriting the team's existing `src/preprocessing.py`.

## 4. Generated Individual Artifacts

The individual audit outputs are stored separately from the existing team artifacts.

**Preprocessing outputs:**
- `outputs/malika_preprocessing/processed/`
- `outputs/malika_preprocessing/results/week3/preprocessing_quality.csv`
- `outputs/malika_preprocessing/figures/week3/preprocessing_quality_examples.png`

**Dataset integrity outputs:**
- `outputs/malika_dataset_integrity/split_integrity.csv`
- `outputs/malika_dataset_integrity/exact_duplicate_groups.csv`
- `outputs/malika_dataset_integrity/dataset_integrity_report.json`

The processed NPZ archives are reproducible from the original dataset and preprocessing script.

## 5. Historical Team Sources

Some model-related findings are retained from earlier team work rather than newly generated in the `preprocess` branch.

| Source | Information used |
|---|---|
| Team `svm` branch | Existing SVM implementation and saved Week 3/Week 4 experimental artifacts |
| Team `cnn` branch | Team CNN implementation and previously saved CNN results |
| Team comparison materials | Historical validation comparisons and model-performance summaries |

These materials are used with their original team attribution.

Historical model metrics are not presented as new experiments performed by the individual preprocessing contribution.

## 6. Individual and Team CNN Distinction

The personal CNN experiments and the team's CNN implementation are separate.

The personal implementation and checkpoints are not interchangeable with the team's CNN architecture.

Personal CNN results are therefore not used as a substitute for team CNN results in the shared comparison.

## 7. Research Notes and Learning Diary

The project reports document the individual work completed across the project weeks.

The learning diary and weekly notes provide supporting context for:
- Dataset exploration.
- Preprocessing implementation.
- Preprocessing quality assessment.
- Dataset-integrity investigation.
- Team-result alignment and comparison limitations.

These documents are supporting project records, not independent sources of new model-performance measurements.

## 8. GitHub Collaboration and Branch Scope

The project uses separate Git branches to preserve the contributions of different team members.

The individual preprocessing work is organized on the `preprocess` branch.

Existing `svm` and `cnn` branches contain team members' model-related work and are not intentionally modified by this contribution.

GitHub push access was confirmed by the user before preparing this branch for publication.

## 9. Reproducibility and Attribution

The individual preprocessing and audit scripts are included so that the documented data-level findings can be reproduced.

Historical team model results should be checked against their original scripts, saved artifacts and evaluation splits before being used in a new experiment.

The project does not claim that:
- The individual preprocessing contribution created the team's SVM or CNN models.
- Image contrast improvements automatically improve classification.
- Exact duplicate detection proves patient-level overlap.
- Historical validation metrics represent final test-set performance.

## 10. Conclusion

This project combines the original PneumoniaMNIST dataset, individual preprocessing and audit implementations, and previously produced team model evidence.

The source distinctions and attribution boundaries are maintained to support transparent collaboration, reproducibility and fair reporting of individual contributions.