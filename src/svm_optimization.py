
from pathlib import Path
from itertools import product
import json

import numpy as np
import pandas as pd
import joblib

from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.preprocessing import preprocess


# 1. Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs/results/svm_week4"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load training and validation data
X_train = np.load(DATA_DIR / "train_images.npy")
y_train = np.load(DATA_DIR / "train_labels.npy").ravel()

X_val = np.load(DATA_DIR / "val_images.npy")
y_val = np.load(DATA_DIR / "val_labels.npy").ravel()

print("Training images:", X_train.shape)
print("Validation images:", X_val.shape)

# Test data is reserved for Week 5.


# 3. HOG feature extraction
def extract_features(images, orientations=9, cell_size=4):
    features = []

    for image in images:
        processed = preprocess(image, "original")

        feature = hog(
            processed,
            orientations=orientations,
            pixels_per_cell=(cell_size, cell_size),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        features.append(feature)

    features = np.array(features)

    assert np.isfinite(features).all()

    return features


# 4. Evaluation function
def evaluate_model(model, X):
    y_pred = model.predict(X)

    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "accuracy": accuracy_score(y_val, y_pred),
        "precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_val, y_pred, zero_division=0
        ),
        "macro_f1": f1_score(
            y_val, y_pred,
            average="macro",
            zero_division=0
        ),
        "specificity": tn / (tn + fp),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

    return metrics, cm, y_pred


# 5. Experiment tracking
results = []

best_model = None
best_config = None
best_cm = None
best_predictions = None
best_score = (-1, -1)


# 6. Train and evaluate one configuration
def run_experiment(
    X_train_hog,
    X_val_hog,
    kernel,
    C,
    class_weight,
    orientations,
    cell_size,
    stage
):
    global best_model
    global best_config
    global best_cm
    global best_predictions
    global best_score

    experiment_id = len(results) + 1

    config = {
        "experiment": experiment_id,
        "stage": stage,
        "preprocessing": "original",
        "kernel": kernel,
        "C": C,
        "class_weight": class_weight,
        "gamma": "scale",
        "orientations": orientations,
        "cell_size": cell_size,
        "cells_per_block": [2, 2],
        "block_norm": "L2-Hys",
        "feature_count": X_train_hog.shape[1]
    }

    print("\n" + "=" * 60)
    print(f"Experiment {experiment_id}/23")
    print(config)

    model = make_pipeline(
        StandardScaler(),
        SVC(
            kernel=kernel,
            C=C,
            gamma="scale",
            class_weight=class_weight
        )
    )

    model.fit(X_train_hog, y_train)

    metrics, cm, predictions = evaluate_model(
        model, X_val_hog
    )

    result = {**config, **metrics}
    results.append(result)

    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print(f"Macro-F1:    {metrics['macro_f1']:.4f}")
    print(f"Recall:      {metrics['recall']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    print("Confusion matrix:")
    print(cm)

    # Select by Macro-F1.
    # Use pneumonia recall as a tie-breaker.
    score = (metrics["macro_f1"], metrics["recall"])

    if score > best_score:
        best_score = score
        best_model = model
        best_config = config.copy()
        best_cm = cm.copy()
        best_predictions = predictions.copy()

        print("NEW BEST MODEL!")

    # Save intermediate results after each experiment
    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "optimization_results.csv",
        index=False
    )


# 7. Stage 1: SVM hyperparameter optimization
print("\nSTAGE 1: SVM OPTIMIZATION")
print("Extracting baseline HOG features...")

X_train_hog = extract_features(X_train)
X_val_hog = extract_features(X_val)

print("Training features:", X_train_hog.shape)
print("Validation features:", X_val_hog.shape)

kernels = ["linear", "rbf"]
C_values = [0.01, 0.1, 1.0, 10.0, 100.0]
class_weights = [None, "balanced"]

for kernel, C, weight in product(
    kernels, C_values, class_weights
):
    run_experiment(
        X_train_hog,
        X_val_hog,
        kernel=kernel,
        C=C,
        class_weight=weight,
        orientations=9,
        cell_size=4,
        stage="svm_optimization"
    )


# 8. Stage 2: HOG optimization
print("\nSTAGE 2: HOG OPTIMIZATION")

best_svm_config = best_config.copy()

hog_configs = [
    (6, 4),
    (12, 4),
    (9, 7)
]

for orientations, cell_size in hog_configs:

    X_train_new = extract_features(
        X_train, orientations, cell_size
    )

    X_val_new = extract_features(
        X_val, orientations, cell_size
    )

    run_experiment(
        X_train_new,
        X_val_new,
        kernel=best_svm_config["kernel"],
        C=best_svm_config["C"],
        class_weight=best_svm_config["class_weight"],
        orientations=orientations,
        cell_size=cell_size,
        stage="hog_optimization"
    )


# 9. Save all results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    ["macro_f1", "recall"],
    ascending=False,
    kind="stable"
)

results_df.to_csv(
    OUTPUT_DIR / "optimization_results.csv",
    index=False
)


# 10. Save the best model
joblib.dump(
    best_model,
    OUTPUT_DIR / "best_svm.joblib"
)

with open(
    OUTPUT_DIR / "best_config.json", "w"
) as file:
    json.dump(best_config, file, indent=4)

np.save(
    OUTPUT_DIR / "best_confusion_matrix.npy",
    best_cm
)

pd.DataFrame({
    "image_index": np.arange(len(y_val)),
    "true_label": y_val,
    "predicted_label": best_predictions
}).to_csv(
    OUTPUT_DIR / "best_predictions.csv",
    index=False
)


# 11. Print final results
print("\n" + "=" * 60)
print("TOP 10 CONFIGURATIONS")
print("=" * 60)

columns = [
    "experiment",
    "kernel",
    "C",
    "class_weight",
    "orientations",
    "cell_size",
    "accuracy",
    "recall",
    "macro_f1",
    "specificity"
]

print(
    results_df[columns]
    .head(10)
    .to_string(index=False)
)

print("\nBEST CONFIGURATION:")
print(json.dumps(best_config, indent=4))

print("\nBEST VALIDATION METRICS:")
print(results_df.iloc[0].to_string())

print("\nBEST CONFUSION MATRIX:")
print(best_cm)

print("\nAll experiments completed!")
print("Results saved to:", OUTPUT_DIR)
