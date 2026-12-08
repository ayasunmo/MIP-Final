# Week 4 — Dataset Integrity and SVM Validation Audit

## 1. Objective

The objective of Week 4 was to examine dataset integrity and review the reliability of the team's saved SVM validation evidence.

Two areas were considered:

- Exact duplicate analysis across the official dataset splits.
- Review of the team's SVM validation results and threshold experiment.

## 2. Dataset Integrity Audit

An exact pixel-hash audit was performed using SHA-256 hashes calculated from image pixel data.

The audit examined all images across Train, Validation and Test.

### Results

| Measurement | Result |
|---|---:|
| Total exact duplicate groups | 26 |
| Groups within the same split | 18 |
| Groups spanning multiple splits | 8 |
| Image records in cross-split groups | 18 |
| Conflicting-label groups | 0 |
| Cross-split groups involving Test | 0 |

All eight cross-split duplicate groups connected Train and Validation.

No exact duplicate groups connected Test with another split.

No images were removed or modified.

## 3. Interpretation of Duplicate Findings

The presence of identical images in Train and Validation represents a potential data leakage concern.

If the same image is present in both splits, model evaluation may be less independent for those examples.

However, this audit checks exact image equality only. It does not establish patient-level overlap and does not detect near-duplicates.

The official dataset splits were preserved. No changes were made because modifying the benchmark requires agreement and a documented team-level decision.

## 4. SVM Validation Evidence

The original Week 4 team report identifies the selected SVM configuration as experiment 21.

The reported configuration includes:

- Preprocessing: Original.
- Kernel: RBF.
- C: 1.0.
- Class weight: balanced.
- Gamma: scale.
- HOG orientations: 6.
- Cell size: 4.
- Cells per block: (2, 2).
- Block normalization: L2-Hys.
- Feature count: 864.

The historical team validation summary reports:

| Metric | Reported result |
|---|---:|
| True Negatives | 118 |
| False Positives | 17 |
| False Negatives | 9 |
| True Positives | 380 |
| Accuracy | 95.04% |
| Pneumonia Precision | 95.72% |
| Pneumonia Recall | 97.69% |
| Pneumonia F1-score | 96.69% |
| Macro-F1 | 93.38% |
| Specificity | 87.41% |

These figures are retained as previously documented team results. The original prediction CSV and model artifacts were not available in the current preprocessing branch for an independent row-level rerun.

## 5. Threshold Experiment

The original Week 4 diary reports a validation threshold experiment using threshold 0.282.

The reported comparison is:

| Measurement | Original threshold | Threshold 0.282 |
|---|---:|---:|
| False Positives | 17 | 9 |
| False Negatives | 9 | 16 |
| Specificity | 87.41% | 93.33% |
| Pneumonia Recall | 97.69% | 95.89% |

The experiment illustrates a trade-off: reducing false positives increased false negatives.

This threshold was selected using validation evidence. It is not a clinically validated operating point.

The threshold results are documented from the original project diary and have not been independently rerun in the current branch.

## 6. Reproducibility Requirements

The dataset integrity audit is implemented in:

`src/dataset_integrity_audit.py`

Run it from the repository root:

```powershell
python -m src.dataset_integrity_audit --input .\pneumoniamnist.npz --out .\outputs\malika_dataset_integrity
```

Generated files:

- `split_integrity.csv`
- `exact_duplicate_groups.csv`
- `dataset_integrity_report.json`

The SVM prediction and threshold analyses require the corresponding saved SVM model and prediction artifacts from the team's SVM branch.

## 7. Conclusion

The exact duplicate audit identified potential train-validation overlap while confirming that no conflicting labels or exact cross-split duplicates involving Test were found.

The SVM validation review documents the team's previously reported performance and threshold trade-off.

Together, these analyses highlight the importance of dataset integrity, transparent result provenance and careful interpretation of model evaluation.