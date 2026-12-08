# Week 3 — Preprocessing Quality Audit



## 1. Objective



The objective of Week 3 was to evaluate how Original, CLAHE and Histogram Equalization preprocessing methods change image intensity characteristics while preserving dataset structure.



The audit was performed on all three official PneumoniaMNIST splits: Train, Validation and Test.



## 2. Quality Measurements



The following properties were examined:



- Number of images in each split.

- Image dimensions.

- Data type.

- Label preservation.

- Mean image contrast.

- Percentage of near-extreme pixels.



Mean image contrast is calculated as the mean of the per-image pixel standard deviations.



Near-extreme pixels are defined as pixels with intensity values less than or equal to 5, or greater than or equal to 250.



## 3. Quantitative Results



| Split | Method | Mean contrast | Near-extreme pixels |

|---|---|---:|---:|

| Train | Original | 35.38 | 0.16% |

| Train | CLAHE | 53.83 | 0.12% |

| Train | Histogram Equalization | 74.14 | 4.69% |

| Validation | Original | 36.97 | 0.30% |

| Validation | CLAHE | 55.07 | 0.16% |

| Validation | Histogram Equalization | 74.13 | 4.74% |

| Test | Original | 38.13 | 0.28% |

| Test | CLAHE | 56.40 | 0.18% |

| Test | Histogram Equalization | 74.04 | 4.68% |



All nine split/method combinations retained the expected image counts, 28 × 28 dimensions, `uint8` data type and binary labels.



## 4. Interpretation



### Original



The original images provide the baseline intensity characteristics, with mean contrast ranging from 35.38 to 38.13 across the three splits.



### CLAHE



CLAHE increases mean contrast to approximately 54–56.



The percentage of near-extreme pixels remains relatively low, ranging from 0.12% to 0.18%.



### Histogram Equalization



Histogram Equalization produces the highest mean contrast, approximately 74 across all splits.



However, it also increases the percentage of near-extreme pixels to approximately 4.7%.



This indicates a stronger modification of the image intensity distribution compared with Original and CLAHE.



## 5. Generated Artifacts



The quality audit implementation is located at:



`src/preprocessing_quality_audit.py`



The reproducibility command is:



```powershell

python -m src.preprocessing_quality_audit --raw .\\pneumoniamnist.npz --processed .\\outputs\\malika_preprocessing\\processed --out .\\outputs\\malika_preprocessing

```



The audit generates:



- `results/week3/preprocessing_quality.csv`

- `figures/week3/preprocessing_quality_examples.png`



These artifacts are stored under:



`outputs/malika_preprocessing/`



## 6. Research Interpretation and Limitations



The results show that CLAHE and Histogram Equalization modify image contrast differently.



Histogram Equalization produces a larger increase in contrast and a higher proportion of near-extreme pixels.



However, these measurements describe image intensity characteristics only. They do not demonstrate improved pneumonia classification performance.



Model-level evaluation is required to determine whether these preprocessing changes affect classification results.



The Test split was included only in this descriptive image-quality audit. No model selection or performance tuning was performed using these measurements.



## 7. Conclusion



The preprocessing quality audit confirms that all three methods preserve the dataset's structural properties while producing different image intensity characteristics.



The results provide a quantitative foundation for interpreting subsequent HOG + SVM and CNN experiments.
