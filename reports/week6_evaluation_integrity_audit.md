# Week 6 — Evaluation Integrity and Generalization Audit

## 1. Purpose and individual contribution

This work complements the team's existing Week 6 model comparison. It does not retrain SVM or CNN models, replace team checkpoints, or overwrite the existing comparison script. The contribution is an independent evaluation-reliability review of the saved Week 6 evidence.

The audit checks metric arithmetic, split sizes, consistency between per-image predictions and confusion matrices, exact-duplicate sensitivity, checkpoint identity, paired model disagreements, and limits on generalization claims.

## 2. Evidence reviewed

The audit is based on the saved team evidence from the `svm` and `cnn` branches:

- `svm/src/week6_comparison.py`
- `svm/outputs/results/week6/unified_metrics.csv`
- `svm/outputs/results/week6/predictions.csv`
- `svm/outputs/results/week6/audit.json`
- `svm/outputs/results/svm_week4/best_config.json`
- `cnn/cnn_tests.md`
- `cnn/src/train_cnn.py`
- `cnn/src/final_evaluation.py`
- `cnn/outputs/results/final_benchmark.txt`

The evidence is downloaded from a pinned commit of the `svm` branch by `scripts/fetch_week6_reference.py`, so later branch updates do not silently change the input data.

## 3. Structural and arithmetic checks

The published Week 6 table contains 27 rows across nine checkpoint/threshold scenarios. Each scenario has three views:

| Evaluation view | Samples | Interpretation |
|---|---:|---|
| Validation | 524 | Original validation split |
| Validation without exact Train duplicates | 516 | Duplicate-sensitivity view |
| Test | 624 | Retrospective evaluation of saved checkpoints |

The audit independently recomputes accuracy, precision, recall, F1, macro-F1 and specificity from TN, FP, FN and TP. It checks sample totals and compares the confusion matrix reconstructed from each image-level Test prediction set with the corresponding row in `unified_metrics.csv`.

The source Week 6 audit records nine reproduction checks and reports all nine as matching. The new audit also checks that the same 624 true labels and indices are used for every Test scenario.

A successful arithmetic and artifact-consistency check confirms internal consistency of the saved evidence. It does not prove that the model is unbiased or that the split is patient-independent.

## 4. Dataset overlap

The source audit lists eight Validation indices that exactly duplicate images in Train:

`[61, 105, 172, 236, 244, 253, 302, 473]`

The published Week 6 table includes both the original 524-row Validation view and a 516-row view after removing these exact duplicates. The same source audit reports no exact Test overlap with Train or Validation.

This establishes exact pixel-level Train–Validation matches. It does not establish patient-level overlap because patient identifiers are not available in the supplied dataset. The filtered validation view should be presented as a sensitivity analysis, not silently substituted for the original validation split.

## 5. Training-protocol comparability

### 5.1 SVM stages

The three Week 3 SVM preprocessing baselines use a common HOG configuration in the team code: 9 orientations, 4×4 pixels per cell, 2×2 cells per block (1,296 features).

The separately selected Week 4 SVM model uses 6 orientations and 864 features, as recorded in `best_config.json`. Week 6 loads the Week 3 baseline artifacts with the Week 3 configuration and the optimized SVM with its saved Week 4 configuration. These are different experimental stages and should remain labelled separately.

### 5.2 CNN stages

The CNN run log shows that the initial Original, CLAHE and Histogram Equalization runs used 15 epochs without class weights or augmentation.

The later CLAHE run used a different recipe: 25 epochs, learning rate `5e-4`, dropout `0.35`, class weights enabled and data augmentation enabled. The Week 6 table labels this as `regularized_checkpoint`, while Original and Histogram Equalization are labelled `saved_checkpoint`.

Therefore, the difference between the saved CLAHE CNN and the other CNN checkpoints cannot be attributed to CLAHE alone. Preprocessing and training recipe changed together.

### 5.3 Threshold scenario

The Week 6 provenance file records identical checkpoint SHA-256 values for `CNN clahe` and `CNN clahe threshold 0.21`. These are two decision-threshold scenarios for the same checkpoint, not two independently trained models.

## 6. Paired Test prediction analysis

The team's saved `predictions.csv` contains predictions for the same 624 Test images for each of nine model/checkpoint/threshold scenarios. I performed paired bootstrap resampling of image indices (4,000 replicates, deterministic seeds) to estimate 95% intervals for macro-F1 differences. These intervals are post-hoc descriptive summaries on the existing Test split; they do not correct for previous use of Test during model selection.

### 6.1 Per-scenario Test macro-F1

| Scenario | Test macro-F1 | Paired-image bootstrap 95% interval |
|---|---:|---:|
| SVM Original, Week 3 | 0.7610 | [0.7234, 0.7982] |
| SVM CLAHE, Week 3 | 0.7016 | [0.6615, 0.7410] |
| SVM Histogram Equalization, Week 3 | 0.7425 | [0.7032, 0.7801] |
| CNN Original checkpoint | 0.8573 | [0.8260, 0.8860] |
| CNN CLAHE regularized checkpoint | 0.8951 | [0.8679, 0.9204] |
| CNN Histogram Equalization checkpoint | 0.7657 | [0.7266, 0.8022] |
| SVM optimized, Week 4 | 0.7944 | [0.7592, 0.8280] |
| SVM CNN-branch baseline | 0.8286 | [0.7949, 0.8600] |
| CNN CLAHE, threshold 0.21 | 0.8347 | [0.8008, 0.8649] |

### 6.2 Selected paired comparisons

The difference below is `macro-F1(model B) - macro-F1(model A)`. Resampling is paired by image index.

| Model A | Model B | Difference | Paired bootstrap 95% interval | A-only errors | B-only errors |
|---|---|---:|---:|---:|---:|
| CNN Original | CNN CLAHE | +0.0379 | [+0.0119, +0.0649] | 36 | 18 |
| CNN Original | CNN Histogram Equalization | -0.0915 | [-0.1270, -0.0557] | 16 | 56 |
| SVM Original | SVM CLAHE | -0.0595 | [-0.0960, -0.0221] | 22 | 50 |
| SVM Original | SVM Histogram Equalization | -0.0185 | [-0.0498, +0.0115] | 18 | 26 |
| SVM optimized | SVM CNN-branch baseline | +0.0342 | [+0.0040, +0.0647] | 34 | 19 |
| CNN CLAHE, threshold 0.50 | CNN CLAHE, threshold 0.21 | -0.0604 | [-0.0876, -0.0351] | 11 | 40 |
| SVM Original | CNN Original | +0.0962 | [+0.0586, +0.1363] | 65 | 22 |
| SVM CLAHE | CNN CLAHE | +0.1936 | [+0.1529, +0.2357] | 109 | 20 |
| SVM Histogram Equalization | CNN Histogram Equalization | +0.0232 | [-0.0184, +0.0620] | 42 | 31 |

The bootstrap intervals describe variability under resampling of this fixed Test set. They do not provide a prospective generalization guarantee. Comparisons across architectures or checkpoints with different training recipes are not controlled preprocessing experiments.

### 6.3 Threshold trade-off for the same CLAHE checkpoint

Changing the same CNN CLAHE checkpoint from threshold `0.50` to `0.21` changes the saved Test summary as follows:

| Metric | Threshold 0.50 | Threshold 0.21 |
|---|---:|---:|
| Accuracy | 90.38% | 85.74% |
| Pneumonia recall | 95.38% | 98.21% |
| Specificity | 82.05% | 64.96% |
| Macro-F1 | 0.8951 | 0.8347 |

The lower threshold catches more Pneumonia cases but increases false positives substantially. It is a decision-policy trade-off, not evidence of a newly trained model.

## 7. Test-set interpretation

The source Week 6 audit explicitly states that Test is not a fresh holdout for all evaluated checkpoints. The CNN branch also contains a final benchmark that already reports Test results.

Accordingly, these results must be described as retrospective comparisons of saved checkpoints. They should not be presented as an untouched final estimate. The paired bootstrap intervals are descriptive and post-hoc for the same reason.

## 8. Recommendations before the final team conclusion

1. Keep Week 3 SVM baselines, Week 4 optimized SVM and CNN checkpoints as separate experimental stages.
2. Do not attribute the CLAHE CNN result to preprocessing alone. For a controlled CNN ablation, train Original, CLAHE and Histogram Equalization with the same architecture, optimizer, learning rate, epochs, dropout, class-weight policy, augmentation policy, random-seed protocol and validation-based checkpoint selection.
3. Keep threshold calibration on Validation. Present `0.50` and `0.21` as decision scenarios for one checkpoint.
4. Report false positives, false negatives, sensitivity and specificity together with F1/macro-F1. Pneumonia recall alone hides false-alarm burden for Normal images.
5. Retain both original and duplicate-filtered Validation views, with the exact-duplicate limitation.
6. Treat the current Test results as retrospective. Do not use the same Test split to select additional models or thresholds.
7. Preserve provenance for every reported result: checkpoint hash, preprocessing, training recipe, threshold source and evaluation split.

## 9. Conclusion

The saved Week 6 evidence is useful and can be checked at both the metric-table and per-image prediction levels. The paired analysis adds information about error overlap and the range of macro-F1 differences under resampling of the fixed Test set.

The defensible team conclusion is that the saved checkpoints exhibit different performance and error trade-offs, but the current results do not isolate the causal effect of preprocessing on CNN performance and do not constitute a fresh independent Test estimate. A final report should clearly separate model stage, training recipe, threshold scenario and evaluation split.

## 10. Reproducibility

From the repository root:

```powershell
python scripts/fetch_week6_reference.py
python -m src.week6_evaluation_audit
python -m pytest -q .\tests\test_week6_evaluation_audit.py
```

The audit writes:

- `outputs/malika_week6_evaluation_audit/audit_report.json`
- `outputs/malika_week6_evaluation_audit/test_model_metrics_bootstrap.csv`
- `outputs/malika_week6_evaluation_audit/paired_model_comparisons.csv`

No model is retrained and no checkpoint is changed. The analysis uses saved team predictions only.
