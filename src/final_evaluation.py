import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.feature import hog
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cnn import PneumoniaCNN
from src.preprocessing import preprocess

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


def load_split(split: str, method: str = "original"):
    images = np.load(DATA_DIR / f"{split}_images.npy")
    labels = np.load(DATA_DIR / f"{split}_labels.npy").reshape(-1).astype(np.int64)
    if images.ndim == 4 and images.shape[-1] == 1:
        images = images.squeeze(-1)
    if images.dtype != np.uint8:
        scale = 255.0 if images.max() <= 1.0 else 1.0
        images = np.clip(images * scale, 0, 255).astype(np.uint8)
    processed = np.stack([preprocess(img, method=method) for img in images])
    return processed, labels


@torch.no_grad()
def predict_cnn_probs(ckpt_path: Path, images: np.ndarray, batch_size: int = 128) -> np.ndarray:
    model = PneumoniaCNN().to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()

    tensor_x = torch.from_numpy(images).unsqueeze(1).float() / 255.0
    probs = []
    for start in range(0, len(tensor_x), batch_size):
        batch = tensor_x[start : start + batch_size].to(DEVICE)
        logits = model(batch)
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "cm": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }


def find_optimal_threshold(val_labels: np.ndarray, val_probs: np.ndarray):
    """Sweep thresholds on Validation set to maximize F1 without touching Test set."""
    thresholds = np.linspace(0.20, 0.90, 71)
    records = []
    for tau in thresholds:
        preds = (val_probs >= tau).astype(int)
        m = compute_metrics(val_labels, preds)
        records.append((tau, m["accuracy"], m["precision"], m["recall"], m["f1"]))

    records = np.array(records)
    best_idx = int(np.argmax(records[:, 4]))
    best_tau = float(records[best_idx, 0])
    return best_tau, records


def plot_threshold_calibration(records: np.ndarray, best_tau: float, test_cm_default, test_cm_cal):
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4.3), gridspec_kw={"width_ratios": [1.5, 1.0, 1.0]}
    )

    axes[0].plot(records[:, 0], records[:, 2], label="Precision", lw=2)
    axes[0].plot(records[:, 0], records[:, 3], label="Recall", lw=2)
    axes[0].plot(records[:, 0], records[:, 4], label="F1 Score", lw=2.5, color="#2ca02c")
    axes[0].axvline(0.50, color="gray", linestyle="--", lw=1.2, label="Default (0.50)")
    axes[0].axvline(best_tau, color="#d62728", linestyle="-.", lw=1.5, label=f"Calibrated ({best_tau:.2f})")
    axes[0].set_title("Validation Threshold Sweep (CLAHE)", fontweight="bold")
    axes[0].set_xlabel("Decision Threshold (τ)")
    axes[0].set_ylabel("Validation Score")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower left", fontsize=8.5)

    ConfusionMatrixDisplay(test_cm_default, display_labels=["Normal", "Pneumonia"]).plot(
        ax=axes[1], cmap="Blues", colorbar=False
    )
    axes[1].set_title("Test CM (Default τ = 0.50)", fontweight="bold")

    ConfusionMatrixDisplay(test_cm_cal, display_labels=["Normal", "Pneumonia"]).plot(
        ax=axes[2], cmap="Greens", colorbar=False
    )
    axes[2].set_title(f"Test CM (Calibrated τ = {best_tau:.2f})", fontweight="bold")

    plt.tight_layout()
    out_path = FIGURES_DIR / "cnn_threshold_tuning.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


def plot_final_test_benchmark(results_dict: dict, test_labels: np.ndarray):
    fig, (ax_bar, ax_roc, ax_pr) = plt.subplots(1, 3, figsize=(15.5, 4.8))

    metric_names = ["Accuracy", "Precision", "Recall", "F1 Score"]
    x = np.arange(len(metric_names))
    n_models = len(results_dict)
    width = 0.78 / max(n_models, 1)

    for idx, (name, data) in enumerate(results_dict.items()):
        m = data["metrics"]
        vals = [m["accuracy"], m["precision"], m["recall"], m["f1"]]
        offset = (idx - (n_models - 1) / 2) * width
        bars = ax_bar.bar(x + offset, vals, width, label=name)
        for bar in bars:
            h = bar.get_height()
            ax_bar.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        scores = data["scores"]
        fpr, tpr, _ = roc_curve(test_labels, scores)
        ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc(fpr, tpr):.3f})")

        prec, rec, _ = precision_recall_curve(test_labels, scores)
        ap = average_precision_score(test_labels, scores)
        ax_pr.plot(rec, prec, lw=2, label=f"{name} (AP={ap:.3f})")

    ax_bar.set_ylim(0.75, 1.03)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metric_names)
    ax_bar.set_ylabel("Test Score")
    ax_bar.set_title("Test Set Metric Benchmark (n=624)", fontweight="bold")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    ax_bar.legend(loc="lower right", fontsize=8)

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax_roc.set_title("Test Set ROC Curves", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.grid(True, linestyle="--", alpha=0.4)
    ax_roc.legend(loc="lower right", fontsize=8)

    ax_pr.set_title("Test Set Precision-Recall Curves", fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.grid(True, linestyle="--", alpha=0.4)
    ax_pr.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    out_path = FIGURES_DIR / "final_model_benchmark.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


def main():
    val_orig, val_labels = load_split("val", method="original")
    val_clahe, _ = load_split("val", method="clahe")
    test_orig, test_labels = load_split("test", method="original")
    test_clahe, _ = load_split("test", method="clahe")

    benchmark = {}
    report_lines = ["=== FINAL UNIFIED TEST SET BENCHMARK (n = 624) ===\n"]

    # 1. HOG + Linear SVM (if saved)
    svm_path = RESULTS_DIR / "svm_baseline.joblib"
    if svm_path.exists():
        svm_model = joblib.load(svm_path)
        test_hog = np.stack(
            [
                hog(
                    img,
                    orientations=9,
                    pixels_per_cell=(4, 4),
                    cells_per_block=(2, 2),
                    block_norm="L2-Hys",
                )
                for img in test_orig
            ]
        )
        svm_preds = svm_model.predict(test_hog)
        svm_scores = svm_model.decision_function(test_hog)
        benchmark["HOG + SVM"] = {
            "metrics": compute_metrics(test_labels, svm_preds),
            "scores": svm_scores,
        }

    # 2. CNN (Original)
    base_ckpt = RESULTS_DIR / "cnn_baseline.pt"
    if base_ckpt.exists():
        base_probs = predict_cnn_probs(base_ckpt, test_orig)
        benchmark["CNN (Original)"] = {
            "metrics": compute_metrics(test_labels, (base_probs >= 0.50).astype(int)),
            "scores": base_probs,
        }

    # 3. CNN (CLAHE) Default vs. Validation-Calibrated Threshold
    clahe_ckpt = RESULTS_DIR / "cnn_clahe.pt"
    if clahe_ckpt.exists():
        val_clahe_probs = predict_cnn_probs(clahe_ckpt, val_clahe)
        best_tau, sweep_records = find_optimal_threshold(val_labels, val_clahe_probs)

        test_clahe_probs = predict_cnn_probs(clahe_ckpt, test_clahe)
        default_metrics = compute_metrics(test_labels, (test_clahe_probs >= 0.50).astype(int))
        cal_metrics = compute_metrics(test_labels, (test_clahe_probs >= best_tau).astype(int))

        benchmark["CNN CLAHE (τ=0.50)"] = {
            "metrics": default_metrics,
            "scores": test_clahe_probs,
        }
        benchmark[f"CNN CLAHE (τ={best_tau:.2f})"] = {
            "metrics": cal_metrics,
            "scores": test_clahe_probs,
        }

        plot_threshold_calibration(
            sweep_records, best_tau, default_metrics["cm"], cal_metrics["cm"]
        )

    for name, data in benchmark.items():
        m = data["metrics"]
        report_lines.extend(
            [
                f"Model: {name}",
                f"  Accuracy:  {m['accuracy']:.4f}",
                f"  Precision: {m['precision']:.4f}",
                f"  Recall:    {m['recall']:.4f}",
                f"  F1 Score:  {m['f1']:.4f}",
                f"  Confusion Matrix: {m['cm'].tolist()}",
                "",
            ]
        )

    report_text = "\n".join(report_lines)
    print(report_text)
    (RESULTS_DIR / "final_benchmark.txt").write_text(report_text, encoding="utf-8")

    if benchmark:
        plot_final_test_benchmark(benchmark, test_labels)


if __name__ == "__main__":
    main()