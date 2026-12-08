# Week 5 — Team Alignment and Cross-Model Comparison Audit

## 1. Objective

The objective of Week 5 was to review the consistency and comparability of the team's saved HOG + SVM and CNN validation results.

The analysis connects the two model families under the shared research question:

**How do Original, CLAHE and Histogram Equalization affect PneumoniaMNIST classification, and does the effect differ between HOG + SVM and CNN?**

## 2. Scope of the Comparison

This analysis reconstructs the team's Week 3 validation comparison.

It considers six saved configurations:

| Model family | Preprocessing conditions |
|---|---|
| HOG + SVM | Original, CLAHE, Histogram Equalization |
| CNN | Original, CLAHE, Histogram Equalization |

All reported configurations use the same validation split of 524 images:

- 135 Normal
- 389 Pneumonia

This is a comparison of saved Week 3 configurations. It is not a newly trained experiment in the current `preprocess` branch.

## 3. Data Sources

The comparison uses previously saved team evidence:

**SVM**
- Team `svm` branch.
- `outputs/results/svm_week3/validation_results.csv`.

**CNN**
- Confusion matrices embedded in the team's `src/compare_svm_cnn.py`.
- The original comparison source identifies these matrices as coming from the CNN Week 3 progress report.

The results should be interpreted according to their original source and experimental stage.

## 4. Reported Findings

The original Week 5 comparison audit reports the following observations:

- CNN has a higher reported macro-F1 than the SVM baseline in all three preprocessing conditions.
- Original is the best-performing preprocessing condition among the three reported SVM baseline runs.
- CLAHE has the highest reported macro-F1 among the three CNN runs.
- Histogram Equalization has the highest reported Pneumonia recall among the three CNN runs.

The comparison is based on previously saved team evidence:

- SVM Week 3 validation metrics from the team's `svm` branch.
- CNN validation confusion matrices documented in the team's comparison materials.

The generated Week 5 comparison CSV is not included in the current `preprocess` branch. Therefore, this report preserves the documented qualitative findings without presenting unavailable numerical values as independently verified results.
## 5. Interpretation and Limitations

The comparison does not establish that one preprocessing method universally improves classification.

The HOG + SVM and CNN pipelines differ in architecture, feature representation and training procedure. Therefore, differences between their saved results cannot be attributed to preprocessing alone.

The comparison is also limited to saved Week 3 validation configurations. It does not replace:

- The optimized SVM Week 4 validation experiment.
- The team's Week 5 test evaluation.
- A controlled experiment using identical model-selection and evaluation procedures.

## 6. Separation of Experimental Results

The following results must remain separate:

1. SVM Week 3 baseline validation results.
2. SVM Week 4 optimized validation results.
3. CNN Week 3 validation results.
4. Week 5 test evaluation results.

Validation and test metrics must not be combined into a single performance table without clearly identifying the model, experiment and dataset split.

Personal supplementary CNN experiments must also remain separate from the team's CNN results because they use a different architecture.

## 7. Dataset Integrity Consideration

The exact-pixel audit identified eight duplicate groups spanning Train and Validation.

This is a potential validation leakage concern and should be considered when interpreting the team's validation results.

The audit does not establish patient-level overlap, and the official dataset was not modified.

## 8. Conclusion

The Week 5 comparison provides a documented view of the team's saved SVM and CNN validation configurations under three preprocessing conditions.

Its main contribution is to align the evidence, clarify the sources and preserve the boundaries between experiments.

The comparison supports a careful discussion of model performance but does not establish a causal preprocessing effect or provide a new unified test benchmark.