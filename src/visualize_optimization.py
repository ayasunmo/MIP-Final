
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "outputs/results/svm_week4"
FIGURES = ROOT / "outputs/figures/svm_week4"

FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    RESULTS / "optimization_results.csv",
    keep_default_na=False
)

best = df.iloc[0]
baseline = df[df["experiment"] == 5].iloc[0]

plt.style.use("ggplot")


def save_figure(name):
    plt.tight_layout()
    plt.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# 1. Baseline vs optimized model
metrics = [
    "accuracy", "precision", "recall",
    "f1", "macro_f1", "specificity"
]

labels = [
    "Accuracy", "Precision", "Recall",
    "F1", "Macro-F1", "Specificity"
]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

bars1 = ax.bar(
    x - width / 2,
    baseline[metrics].astype(float) * 100,
    width,
    label="Week 3 Baseline",
    color="#94A3B8"
)

bars2 = ax.bar(
    x + width / 2,
    best[metrics].astype(float) * 100,
    width,
    label="Week 4 Optimized",
    color="#2563EB"
)

ax.bar_label(bars1, fmt="%.1f", fontsize=9)
ax.bar_label(bars2, fmt="%.1f", fontsize=9)

ax.set_xticks(x, labels)
ax.set_ylim(0, 110)
ax.set_ylabel("Score (%)")
ax.set_title("Baseline vs Optimized HOG + SVM")
ax.legend()

save_figure("baseline_vs_optimized.png")


# 2. Effect of C, kernel and class weights
stage1 = df[df["stage"] == "svm_optimization"]

fig, ax = plt.subplots(figsize=(10, 6))

for (kernel, weight), group in stage1.groupby(
    ["kernel", "class_weight"]
):
    group = group.sort_values("C")

    ax.plot(
        group["C"],
        group["macro_f1"] * 100,
        marker="o",
        linewidth=2,
        label=f"{kernel.upper()} | {weight}"
    )

ax.set_xscale("log")
ax.set_xlabel("C parameter")
ax.set_ylabel("Validation Macro-F1 (%)")
ax.set_title("SVM Hyperparameter Optimization")
ax.legend()

save_figure("svm_hyperparameter_comparison.png")


# 3. HOG parameter comparison
hog_df = df[
    df["experiment"].isin([16, 21, 22, 23])
].sort_values("experiment")

hog_labels = [
    f"{row.orientations} orientations\n"
    f"{row.cell_size}x{row.cell_size} cells"
    for row in hog_df.itertuples()
]

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.bar(
    hog_labels,
    hog_df["macro_f1"] * 100,
    color=[
        "#2563EB" if i == 21 else "#94A3B8"
        for i in hog_df["experiment"]
    ]
)

ax.bar_label(bars, fmt="%.2f", padding=4)
ax.set_ylim(0, 105)
ax.set_ylabel("Macro-F1 (%)")
ax.set_title("Effect of HOG Parameters")

save_figure("hog_parameter_comparison.png")


# 4. Confusion matrix comparison
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, row, title in zip(
    axes,
    [baseline, best],
    ["Baseline SVM", "Optimized SVM"]
):
    cm = np.array([
        [row["TN"], row["FP"]],
        [row["FN"], row["TP"]]
    ], dtype=int)

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Pneumonia"]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(title)

save_figure("confusion_matrix_comparison.png")


# 5. Classification error comparison
fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(2)

bars1 = ax.bar(
    x - width / 2,
    [baseline["FP"], baseline["FN"]],
    width,
    label="Baseline",
    color="#94A3B8"
)

bars2 = ax.bar(
    x + width / 2,
    [best["FP"], best["FN"]],
    width,
    label="Optimized",
    color="#2563EB"
)

ax.bar_label(bars1, padding=3)
ax.bar_label(bars2, padding=3)

ax.set_xticks(x, ["False Positives", "False Negatives"])
ax.set_ylabel("Number of images")
ax.set_title("Classification Error Reduction")
ax.legend()

save_figure("error_comparison.png")


# 6. Top 10 experiments
top = df.head(10).sort_values("macro_f1")

fig, ax = plt.subplots(figsize=(10, 7))

labels = [
    f"Exp {r.experiment}: {r.kernel}, C={r.C}, "
    f"HOG={r.orientations}, cell={r.cell_size}, "
    f"weight={r.class_weight}"
    for r in top.itertuples()
]

bars = ax.barh(
    labels,
    top["macro_f1"] * 100,
    color=[
        "#2563EB" if i == 21 else "#94A3B8"
        for i in top["experiment"]
    ]
)

ax.bar_label(bars, fmt="%.2f", padding=3)
ax.set_xlim(0, 105)
ax.set_xlabel("Macro-F1 (%)")
ax.set_title("Top 10 SVM Configurations")

save_figure("top10_configurations.png")

print("All 6 figures generated successfully!")
print("Figures saved to:", FIGURES)
