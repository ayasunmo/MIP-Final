# MIP Final Project

## Effect of Image Preprocessing on PneumoniaMNIST Classification



### 1. Project Overview



This project investigates how image preprocessing techniques affect pneumonia classification using the PneumoniaMNIST dataset.



The shared research question is:



**How do Original images, Contrast Limited Adaptive Histogram Equalization (CLAHE), and Histogram Equalization affect classification performance, and does the effect differ between HOG + SVM and CNN models?**



The project considers three image conditions:



\- Original images

\- CLAHE

\- Histogram Equalization



The research combines image preprocessing, classical machine learning and deep learning experiments.



### 2. Team Contributions



The project is developed collaboratively, with separate responsibilities:



| Area | Responsibility |

|---|---|

| HOG + SVM | SVM implementation and optimization |

| CNN | Team CNN implementation and experiments |

| Data preprocessing and reliability | Dataset exploration, reproducible preprocessing, quality assessment and dataset-integrity analysis |



The `preprocess` branch contains the individual data-preparation and reliability contribution.



### 3. Individual Contribution: Data Preprocessing and Reliability



The individual contribution focuses on making the dataset preparation process reproducible and evaluating the reliability of the input data.



Main activities:



1\. Dataset exploration and class-distribution analysis.

2\. Implementation of Original, CLAHE and Histogram Equalization preprocessing.

3\. Quantitative image-quality assessment.

4\. Dataset split-integrity verification.

5\. Exact duplicate detection across dataset splits.

6\. Automated tests for preprocessing and dataset contracts.

7\. Documentation of experimental provenance and limitations.



The extended preprocessing implementation is stored in `src/preprocessing\_reproducibility.py`.



It is kept separate from the team's existing `src/preprocessing.py` to avoid overwriting shared code.



### 4. Dataset



The project uses PneumoniaMNIST.



| Split | Images | Normal | Pneumonia |

|---|---:|---:|---:|

| Train | 3,882 | 388 | 3,494 |

| Validation | 524 | 135 | 389 |

| Test | 624 | 234 | 390 |

| **Total** | **5,030** | **757** | **4,273** |



Image properties:



\- Grayscale images

\- Resolution: 28 × 28 pixels

\- Data type: `uint8`



The original dataset archive is `pneumoniamnist.npz`.



### 5. Preprocessing Methods



Three image conditions are evaluated:



| Method | Description |

|---|---|

| Original | Preserves the original image intensities |

| CLAHE | Applies adaptive histogram equalization with `clipLimit=2.0` and `tileGridSize=(4,4)` |

| Histogram Equalization | Applies global histogram equalization using OpenCV |



The preprocessing pipeline preserves image dimensions, data types, labels and dataset split membership.



### 6. Preprocessing Quality Findings



The quality audit measures mean per-image pixel standard deviation as a contrast indicator and the percentage of near-extreme pixels (intensity values <=5 or >=250).



| Split | Original | CLAHE | Histogram Equalization |

|---|---:|---:|---:|

| Train | 35.38 | 53.83 | 74.14 |

| Validation | 36.97 | 55.07 | 74.13 |

| Test | 38.13 | 56.40 | 74.04 |



Histogram Equalization produces higher contrast measurements, but also increases the near-extreme pixel fraction to approximately 4.7%.



These findings describe changes in image intensity. They do not demonstrate that a preprocessing method improves classification performance.



### 7. Dataset Integrity Findings



The exact duplicate audit identified:



\- 26 exact duplicate groups in total.

\- 18 groups within individual splits.

\- 8 groups spanning Train and Validation.

\- 18 image records in cross-split groups.

\- 0 groups with conflicting labels.

\- 0 exact duplicate groups involving Test.



No images were removed or modified.



This is an exact pixel-level duplicate audit. It does not establish patient-level overlap or detect visually similar but non-identical images.



### 8. Repository Structure



```text

MIP-Final/

│

├── data/

│   ├── train\_images.npy

│   ├── train\_labels.npy

│   ├── val\_images.npy

│   ├── val\_labels.npy

│   ├── test\_images.npy

│   └── test\_labels.npy

│

├── src/

│   ├── preprocessing.py

│   ├── preprocessing\_reproducibility.py

│   ├── preprocessing\_quality\_audit.py

│   ├── dataset\_integrity\_audit.py

│   ├── hog\_svm.py

│   ├── svm\_optimization.py

│   ├── train\_cnn.py

│   └── ...

│

├── tests/

│   ├── test\_preprocessing.py

│   └── test\_dataset\_contract.py

│

├── outputs/

│   ├── figures/

│   ├── results/

│   ├── malika\_preprocessing/

│   └── malika\_dataset\_integrity/

│

├── reports/

│   ├── individual\_contribution.md

│   ├── overall\_research\_question.md

│   ├── week1\_dataset\_exploration.md

│   ├── week2\_preprocessing.md

│   ├── week3\_preprocessing\_quality.md

│   ├── week4\_dataset\_integrity.md

│   ├── week5\_team\_alignment\_audit.md

│   ├── technical\_audit.md

│   ├── verification\_status.md

│   └── source\_provenance.md

│

├── pneumoniamnist.npz

└── readme.md

```



### 9. How to Run the Individual Pipeline



Run commands from the repository root.



**Step 1 — Generate preprocessed datasets**



```powershell

python -m src.preprocessing\_reproducibility --input .\\pneumoniamnist.npz --output-dir .\\outputs\\malika\_preprocessing\\processed

```



**Step 2 — Run preprocessing quality assessment**



```powershell

python -m src.preprocessing\_quality\_audit --raw .\\pneumoniamnist.npz --processed .\\outputs\\malika\_preprocessing\\processed --out .\\outputs\\malika\_preprocessing

```



**Step 3 — Run dataset integrity audit**



```powershell

python -m src.dataset\_integrity\_audit --input .\\pneumoniamnist.npz --out .\\outputs\\malika\_dataset\_integrity

```



**Step 4 — Run individual tests**



```powershell

python -m pytest -q .\\tests\\test\_preprocessing.py

python -m pytest -q .\\tests\\test\_dataset\_contract.py

```



### 10. Verification Status



The following individual checks have been successfully executed in the `preprocess` branch:



| Component | Verification |

|---|---|

| Preprocessing pipeline | Successfully executed |

| Preprocessing quality audit | 9 records generated |

| Dataset integrity audit | Successfully executed |

| Preprocessing tests | 2 passed |

| Dataset contract test | 1 passed |



**Total: 3 individual tests passed.**



The SVM and CNN results documented in the project reports are historical team results. New SVM/CNN training and a unified final test-set comparison were not performed as part of this individual verification.



### 11. Important Research Limitations



\- Increased image contrast does not necessarily improve classification.

\- Exact duplicate detection does not prove patient-level overlap.

\- The dataset does not provide patient identifiers for patient-level split verification.

\- Validation results must not be presented as test results.

\- SVM and CNN differ in architecture and feature representation, so their performance differences cannot automatically be attributed to preprocessing alone.

\- Historical team results must be interpreted according to their original experimental sources.



### 12. Branch Organization



The project uses separate branches to preserve team contributions:



\- `svm` — SVM-related team work.

\- `cnn` — CNN-related team work.

\- `preprocess` — individual preprocessing, dataset-quality and integrity contribution.



The `preprocess` branch is intended to add the individual data-reliability work without replacing the existing team model implementations.



### 13. Reports and Documentation



Detailed methodology, weekly progress, technical verification and source attribution are available in the `reports/` directory.



For a detailed description of the individual contribution, see:



\- `reports/individual\_contribution.md`

\- `reports/technical\_audit.md`

\- `reports/verification\_status.md`

\- `reports/source\_provenance.md`



\---



**Project:** Medical Image Processing — Final Project

**Dataset:** PneumoniaMNIST

**Research focus:** Image preprocessing and pneumonia classification
