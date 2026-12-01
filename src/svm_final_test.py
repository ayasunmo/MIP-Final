from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from skimage.feature import hog

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

from src.preprocessing import preprocess


# 1. Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
WEEK4 = ROOT / "outputs/results/svm_week4"
RESULTS = ROOT / "outputs/results/svm_week5"
FIGURES = ROOT / "outputs/figures/svm_week5"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

plt.style.use("ggplot")


# 2. Load the frozen Week 4 model
model = joblib.load(WEEK4 / "best_svm.joblib")

with open(WEEK4 / "best_config.json") as file:
    config = json.load(file)

print("SELECTED MODEL:")
print(json.dumps(config, indent=4))


# 3. Load held-out test data
X_test = np.load(DATA / "test_images.npy")
y_test = np.load(DATA / "test_labels.npy").ravel()

print("\nTEST DATASET")
print("Images:", X_test.shape)
print("Normal:", np.sum(y_test == 0))
print("Pneumonia:", np.sum(y_test == 1))

assert len(X_test) == len(y_test)
assert set(np.unique(y_test)) == {0, 1}


# 4. Extract HOG features using Week 4 settings
def extract_features(images):
    features = []

    for image in images:
        processed = preprocess(
            image,
            config["preprocessing"]
        )

        feature = hog(
            processed,
            orientations=config["orientations"],
            pixels_per_cell=(
                config["cell_size"],
                config["cell_size"]
            ),
            cells_per_block=tuple(
                config["cells_per_block"]
            ),
            block_norm=config["block_norm"]
        )

        features.append(feature)

    return np.array(features)


print("\nExtracting test HOG features...")

X_test_hog = extract_features(X_test)

print("Test features:", X_test_hog.shape)

assert np.isfinite(X_test_hog).all()
assert X_test_hog.shape[1] == config["feature_count"]
assert X_test_hog.shape[1] == model.n_features_in_
assert np.array_equal(model.classes_, [0, 1])


# 5. Final predictions
# No model.fit() or hyperparameter tuning.
y_pred = model.predict(X_test_hog)

# Continuous SVM scores for ROC and PR curves.
y_scores = model.decision_function(X_test_hog)


# 6. Calculate evaluation metrics
cm = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

metrics = {
    "model": "Optimized HOG + SVM",
    "split": "test",
    "samples": len(y_test),
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "f1": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "macro_f1": f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    ),
    "specificity": tn / (tn + fp),
    "roc_auc": roc_auc_score(y_test, y_scores),
    "average_precision": average_precision_score(
        y_test, y_scores
    ),
    "TN": tn,
    "FP": fp,
    "FN": fn,
    "TP": tp
}

print("\n" + "=" * 60)
print("FINAL TEST RESULTS")
print("=" * 60)

for key, value in metrics.items():
    if isinstance(value, float):
        print(f"{key}: {value:.6f}")
    else:
        print(f"{key}: {value}")

print("\nTEST CONFUSION MATRIX:")
print(cm)


# 7. Save test results
pd.DataFrame([metrics]).to_csv(
    RESULTS / "test_metrics.csv",
    index=False
)

np.save(
    RESULTS / "test_confusion_matrix.npy",
    cm
)

with open(RESULTS / "evaluated_config.json", "w") as file:
    json.dump(config, file, indent=4)

predictions = pd.DataFrame({
    "image_index": np.arange(len(y_test)),
    "true_label": y_test,
    "predicted_label": y_pred,
    "decision_score": y_scores
})

predictions["correct"] = (
    predictions["true_label"] ==
    predictions["predicted_label"]
)

predictions.to_csv(
    RESULTS / "test_predictions.csv",
    index=False
)

predictions[~predictions["correct"]].to_csv(
    RESULTS / "misclassified_images.csv",
    index=False
)


# 8. Figure saving helper
def save_figure(name):
    plt.tight_layout()
    plt.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# 9. Test confusion matrix
fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Pneumonia"]
).plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

ax.grid(False)
ax.set_title("Optimized SVM — Test Confusion Matrix")

save_figure("test_confusion_matrix.png")


# 10. ROC curve
fpr, tpr, thresholds = roc_curve(
    y_test, y_scores
)

fig, ax = plt.subplots(figsize=(7, 6))

ax.plot(
    fpr,
    tpr,
    color="#2563EB",
    linewidth=2,
    label=f"SVM AUC = {metrics['roc_auc']:.4f}"
)

ax.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray",
    label="Random classifier"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Test Dataset")
ax.legend(loc="lower right")

save_figure("test_roc_curve.png")


# 11. Precision-Recall curve
precision, recall, thresholds = precision_recall_curve(
    y_test, y_scores
)

fig, ax = plt.subplots(figsize=(7, 6))

ax.plot(
    recall,
    precision,
    color="#2563EB",
    linewidth=2,
    label=f"AP = {metrics['average_precision']:.4f}"
)

ax.axhline(
    np.mean(y_test),
    linestyle="--",
    color="gray",
    label="Positive class prevalence"
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve — Test Dataset")
ax.legend(loc="lower left")

save_figure("test_precision_recall_curve.png")


# 12. Validation vs test comparison
validation = pd.read_csv(
    WEEK4 / "optimization_results.csv"
)

best_val = validation[
    validation["experiment"] == config["experiment"]
].iloc[0]

metric_names = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "macro_f1",
    "specificity"
]

labels = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Macro-F1",
    "Specificity"
]

comparison = pd.DataFrame({
    "metric": metric_names,
    "validation": [
        best_val[m] for m in metric_names
    ],
    "test": [
        metrics[m] for m in metric_names
    ]
})

comparison["difference"] = (
    comparison["test"] -
    comparison["validation"]
)

comparison.to_csv(
    RESULTS / "validation_vs_test.csv",
    index=False
)

x = np.arange(len(metric_names))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

bars1 = ax.bar(
    x - width / 2,
    comparison["validation"] * 100,
    width,
    label="Validation",
    color="#94A3B8"
)

bars2 = ax.bar(
    x + width / 2,
    comparison["test"] * 100,
    width,
    label="Test",
    color="#2563EB"
)

ax.bar_label(bars1, fmt="%.1f", fontsize=9)
ax.bar_label(bars2, fmt="%.1f", fontsize=9)

ax.set_xticks(x, labels)
ax.set_ylim(0, 110)
ax.set_ylabel("Score (%)")
ax.set_title("Optimized SVM — Validation vs Test")
ax.legend()

save_figure("validation_vs_test.png")


# 13. Identify classification errors
false_positive_indices = np.where(
    (y_test == 0) & (y_pred == 1)
)[0]

false_negative_indices = np.where(
    (y_test == 1) & (y_pred == 0)
)[0]

print("\nERROR ANALYSIS")
print("False positives:", len(false_positive_indices))
print("False negatives:", len(false_negative_indices))
print("Total errors:", fp + fn)


# 14. Visualize misclassified X-rays
def visualize_errors(indices, title, filename):

    fig, axes = plt.subplots(
        2, 5, figsize=(12, 5)
    )

    axes = axes.ravel()

    # Largest absolute margins first.
    # Decision scores are not probabilities.
    indices = sorted(
        indices,
        key=lambda i: abs(y_scores[i]),
        reverse=True
    )[:10]

    for ax in axes:
        ax.axis("off")

    for ax, idx in zip(axes, indices):

        ax.imshow(
            X_test[idx].squeeze(),
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.set_title(
            f"Index: {idx}\n"
            f"True: {y_test[idx]} | Pred: {y_pred[idx]}\n"
            f"Score: {y_scores[idx]:.2f}",
            fontsize=9
        )

    fig.suptitle(title, fontsize=14)

    if not indices:
        axes[0].text(
            0.5, 0.5,
            "No errors",
            ha="center",
            va="center"
        )

    save_figure(filename)


visualize_errors(
    false_positive_indices,
    "False Positives — Normal predicted as Pneumonia",
    "false_positive_examples.png"
)

visualize_errors(
    false_negative_indices,
    "False Negatives — Pneumonia predicted as Normal",
    "false_negative_examples.png"
)


# 15. Classification error rates
val_fp_rate = best_val["FP"] / (
    best_val["FP"] + best_val["TN"]
)

val_fn_rate = best_val["FN"] / (
    best_val["FN"] + best_val["TP"]
)

test_fp_rate = fp / (fp + tn)
test_fn_rate = fn / (fn + tp)

fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(2)

bars1 = ax.bar(
    x - width / 2,
    [val_fp_rate * 100, val_fn_rate * 100],
    width,
    label="Validation",
    color="#94A3B8"
)

bars2 = ax.bar(
    x + width / 2,
    [test_fp_rate * 100, test_fn_rate * 100],
    width,
    label="Test",
    color="#2563EB"
)

ax.bar_label(bars1, fmt="%.2f", padding=3)
ax.bar_label(bars2, fmt="%.2f", padding=3)

ax.set_xticks(
    x,
    ["False Positive Rate", "False Negative Rate"]
)

ax.set_ylabel("Error rate (%)")
ax.set_title("Validation vs Test Error Rates")
ax.legend()

save_figure("error_rate_comparison.png")


# 16. Final summary
print("\nVALIDATION VS TEST")
print(comparison.to_string(index=False))

print("\nAll test experiments completed!")
print("Results saved to:", RESULTS)
print("Figures saved to:", FIGURES)
print("The Week 4 model was not retrained.")
