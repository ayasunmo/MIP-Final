# Overall Research Question — MIP Final Project



## 1. Research Question



**How do contrast-enhancement preprocessing methods (Original, CLAHE and Histogram Equalization) affect PneumoniaMNIST classification, and does the effect differ between HOG + SVM and CNN models?**



## 2. Team-Level Objective



The objective is to investigate how different image preprocessing conditions affect pneumonia classification using two model families:



- Traditional machine learning: HOG features combined with Support Vector Machine (SVM).

- Deep learning: Convolutional Neural Network (CNN).



The project also considers dataset quality, class imbalance, evaluation reliability and limitations of the experimental setup.



## 3. Experimental Design



The project considers three preprocessing conditions:



1. **Original** — original grayscale images without contrast enhancement.

2. **CLAHE** — Contrast Limited Adaptive Histogram Equalization.

3. **Histogram Equalization** — global histogram equalization applied independently to each image.



These conditions are considered across two model families:



| Model family | Preprocessing conditions |

|---|---|

| HOG + SVM | Original, CLAHE, Histogram Equalization |

| CNN | Original, CLAHE, Histogram Equalization |



This creates six model/preprocessing combinations for comparison.



## 4. Research Workflow



1. Explore the official PneumoniaMNIST dataset and its train, validation and test splits.

2. Generate reproducible Original, CLAHE and Histogram Equalization image variants.

3. Verify that preprocessing preserves image dimensions, data type, labels and split membership.

4. Perform quantitative preprocessing quality analysis.

5. Train and evaluate the HOG + SVM and CNN models using documented experimental procedures.

6. Compare model results using class-sensitive metrics.

7. Keep validation-based model selection separate from final test evaluation.

8. Discuss dataset integrity findings and other limitations affecting result interpretation.



## 5. Individual Team Contributions



**Malika Elmuratova — Data and Evaluation Reliability**



- Dataset exploration.

- Reproducible preprocessing implementation.

- Preprocessing quality assurance.

- Dataset integrity and exact duplicate analysis.

- Supporting analysis of model comparison reliability.



**SVM team member**



- HOG feature extraction.

- SVM model development and optimization.

- SVM experimental evaluation.



**CNN team member**



- CNN architecture and implementation.

- CNN training and evaluation.

- CNN experimental results.



Each contribution is documented separately to preserve clear attribution.



## 6. Evaluation Metrics



The project should not rely on accuracy alone because the dataset has different class proportions across its official splits.



Relevant metrics include:



- Accuracy

- Precision

- Recall

- F1-score

- Macro-F1

- Specificity

- Confusion matrix



Metrics should be interpreted in relation to the classification objective and class imbalance.



## 7. Data Integrity and Evaluation Constraints



The exact-pixel audit identified 26 duplicate groups across the combined dataset:



- 18 groups within individual splits.

- 8 groups spanning training and validation.

- 18 image records belonging to cross-split groups.

- No conflicting labels were found.

- No exact duplicate groups connected the test split with another split.



These findings indicate a potential train-validation leakage concern. They do not establish patient-level overlap.



The official dataset was not modified.



## 8. Interpretation Constraints



- Increased image contrast does not necessarily improve classification performance.

- Results from validation and test sets must not be mixed.

- Saved model configurations do not automatically establish a causal preprocessing effect.

- Threshold optimization on validation data is not evidence of clinical validation.

- Personal supplementary CNN experiments must remain separate from the team's CNN results.

- Model comparisons must clearly identify their source, model configuration and evaluation split.



## 9. Expected Research Contribution



The project aims to provide a reproducible comparison of traditional machine learning and deep learning under different image preprocessing conditions.



The individual data and evaluation work supports this objective by documenting dataset characteristics, preprocessing behavior, data integrity and limitations that should be considered when interpreting classification results.
