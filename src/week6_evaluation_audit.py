"""Independent integrity and paired-prediction audit for saved team Week 6 results.

This script does not load model checkpoints, retrain models, or generate new
predictions. It checks the saved metric table against both confusion matrices
and per-image predictions, then computes paired bootstrap intervals for
post-hoc descriptive comparisons on the existing Test split.

Run from repository root:
    python scripts/fetch_week6_reference.py
    python -m src.week6_evaluation_audit
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

EXPECTED_SPLIT_SIZES = {
    "validation": 524,
    "validation_no_train_duplicates": 516,
    "test": 624,
}
METRIC_COLUMNS = ("accuracy", "precision", "recall", "f1", "macro_f1", "specificity")
DEFAULT_PAIRS = (
    ("CNN original", "CNN clahe"),
    ("CNN original", "CNN hist_eq"),
    ("SVM original", "SVM clahe"),
    ("SVM original", "SVM hist_eq"),
    ("SVM optimized", "SVM CNN-branch baseline"),
    ("CNN clahe", "CNN clahe threshold 0.21"),
    ("SVM original", "CNN original"),
    ("SVM clahe", "CNN clahe"),
    ("SVM hist_eq", "CNN hist_eq"),
)


def metrics_from_confusion(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    total = tn + fp + fn + tp
    if total <= 0:
        raise ValueError("Confusion matrix must contain at least one sample.")

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1_positive = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    precision_negative = tn / (tn + fn) if (tn + fn) else 0.0
    f1_negative = (
        2 * precision_negative * specificity / (precision_negative + specificity)
        if (precision_negative + specificity)
        else 0.0
    )
    return {
        "samples": float(total),
        "accuracy": (tn + tp) / total,
        "precision": precision,
        "recall": recall,
        "f1": f1_positive,
        "macro_f1": (f1_positive + f1_negative) / 2,
        "specificity": specificity,
    }


def confusion_from_predictions(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    tn = fp = fn = tp = 0
    for row in rows:
        actual, predicted = int(row["true_label"]), int(row["prediction"])
        if actual == 0 and predicted == 0:
            tn += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        elif actual == 1 and predicted == 0:
            fn += 1
        elif actual == 1 and predicted == 1:
            tp += 1
        else:
            raise ValueError(f"Unexpected binary labels in row: {row}")
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def validate_metric_row(row: dict[str, str], tolerance: float = 1e-6) -> list[str]:
    problems: list[str] = []
    try:
        tn, fp, fn, tp = (int(row[key]) for key in ("TN", "FP", "FN", "TP"))
        samples = int(row["samples"])
        recorded = {metric: float(row[metric]) for metric in METRIC_COLUMNS}
    except (KeyError, TypeError, ValueError) as exc:
        return [f"missing or invalid required value: {exc}"]

    derived = metrics_from_confusion(tn, fp, fn, tp)
    if samples != tn + fp + fn + tp:
        problems.append(f"samples={samples}, but confusion matrix totals {tn + fp + fn + tp}")
    for metric in METRIC_COLUMNS:
        if not math.isclose(recorded[metric], derived[metric], rel_tol=0.0, abs_tol=tolerance):
            problems.append(
                f"{metric}: recorded={recorded[metric]:.8f}, recomputed={derived[metric]:.8f}"
            )
    return problems


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_prediction_groups(path: Path) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Load every saved model/split prediction group from the Week 6 CSV."""
    raw = load_csv(path)
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in raw:
        split = row.get("split", "")
        if split not in EXPECTED_SPLIT_SIZES:
            raise ValueError(f"Unexpected prediction split: {split!r}")
        try:
            parsed = {
                "model": row["model"],
                "index": int(row["index"]),
                "true_label": int(row["true_label"]),
                "prediction": int(row["prediction"]),
                "score": float(row["score"]),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid prediction row: {row}") from exc
        grouped[parsed["model"]][split].append(parsed)

    result: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for model, split_groups in grouped.items():
        result[model] = {}
        for split, rows in split_groups.items():
            rows.sort(key=lambda item: item["index"])
            indices = [row["index"] for row in rows]
            if len(indices) != len(set(indices)):
                raise ValueError(f"{model}/{split}: duplicate prediction indices")
            result[model][split] = rows
    return result


class LCG:
    """Small deterministic generator used to make bootstrap results reproducible."""
    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFF

    def random(self) -> float:
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state / 4294967296.0

    def index(self, n: int) -> int:
        return int(self.random() * n)


def percentile(sorted_values: list[float], probability: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, int(probability * len(sorted_values)))]


def bootstrap_single(
    rows: list[dict[str, Any]], replicates: int = 4000, seed: int = 2100
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        raise ValueError("Cannot bootstrap an empty prediction set.")
    point = metrics_from_confusion(**confusion_from_predictions(rows))
    rng = LCG(seed)
    accuracy_values: list[float] = []
    macro_f1_values: list[float] = []
    for _ in range(replicates):
        sample = [rows[rng.index(n)] for _ in range(n)]
        result = metrics_from_confusion(**confusion_from_predictions(sample))
        accuracy_values.append(result["accuracy"])
        macro_f1_values.append(result["macro_f1"])
    accuracy_values.sort()
    macro_f1_values.sort()
    return {
        "samples": n,
        "confusion_matrix": confusion_from_predictions(rows),
        "point_estimate": {key: point[key] for key in ("accuracy", "macro_f1", "recall", "specificity")},
        "bootstrap_95_ci": {
            "accuracy": [percentile(accuracy_values, 0.025), percentile(accuracy_values, 0.975)],
            "macro_f1": [percentile(macro_f1_values, 0.025), percentile(macro_f1_values, 0.975)],
        },
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
    }


def paired_bootstrap(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    replicates: int = 4000,
    seed: int = 7300,
) -> dict[str, Any]:
    if len(rows_a) != len(rows_b) or not rows_a:
        raise ValueError("Paired predictions must have identical non-zero lengths.")
    for a, b in zip(rows_a, rows_b):
        if a["index"] != b["index"] or a["true_label"] != b["true_label"]:
            raise ValueError("Paired model rows do not refer to the same image/label.")

    n = len(rows_a)
    rng = LCG(seed)
    differences: list[float] = []
    for _ in range(replicates):
        sample_indices = [rng.index(n) for _ in range(n)]
        sample_a = [rows_a[i] for i in sample_indices]
        sample_b = [rows_b[i] for i in sample_indices]
        metric_a = metrics_from_confusion(**confusion_from_predictions(sample_a))
        metric_b = metrics_from_confusion(**confusion_from_predictions(sample_b))
        differences.append(metric_b["macro_f1"] - metric_a["macro_f1"])
    differences.sort()

    both_wrong = a_only_wrong = b_only_wrong = both_correct = 0
    for a, b in zip(rows_a, rows_b):
        correct_a = a["prediction"] == a["true_label"]
        correct_b = b["prediction"] == b["true_label"]
        if not correct_a and not correct_b:
            both_wrong += 1
        elif not correct_a and correct_b:
            a_only_wrong += 1
        elif correct_a and not correct_b:
            b_only_wrong += 1
        else:
            both_correct += 1

    return {
        "samples": n,
        "macro_f1_difference_b_minus_a": (
            metrics_from_confusion(**confusion_from_predictions(rows_b))["macro_f1"]
            - metrics_from_confusion(**confusion_from_predictions(rows_a))["macro_f1"]
        ),
        "paired_bootstrap_95_ci": [
            percentile(differences, 0.025), percentile(differences, 0.975)
        ],
        "error_overlap": {
            "both_wrong": both_wrong,
            "only_model_a_wrong": a_only_wrong,
            "only_model_b_wrong": b_only_wrong,
            "both_correct": both_correct,
        },
        "bootstrap_replicates": replicates,
        "bootstrap_seed": seed,
    }


def run_audit(
    metrics_path: Path,
    provenance_path: Path,
    predictions_path: Path,
    replicates: int = 4000,
) -> dict[str, Any]:
    metric_rows = load_csv(metrics_path)
    if not metric_rows:
        raise ValueError("Week 6 unified metrics CSV is empty.")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8-sig"))
    predictions_by_model = load_prediction_groups(predictions_path)
    predictions = {
        model: split_groups["test"]
        for model, split_groups in predictions_by_model.items()
        if "test" in split_groups
    }

    issues: list[dict[str, Any]] = []
    metric_lookup: dict[tuple[str, str], dict[str, str]] = {}
    seen: set[tuple[str, str]] = set()
    split_sizes: dict[str, set[int]] = defaultdict(set)
    for line_number, row in enumerate(metric_rows, start=2):
        model, split = row.get("model", ""), row.get("split", "")
        key = (model, split)
        if key in seen:
            issues.append({"line": line_number, "model": model, "split": split, "issue": "duplicate model/split row"})
        seen.add(key)
        metric_lookup[key] = row
        problems = validate_metric_row(row)
        for problem in problems:
            issues.append({"line": line_number, "model": model, "split": split, "issue": problem})
        try:
            split_sizes[split].add(int(row["samples"]))
        except (KeyError, ValueError):
            pass

    split_size_issues = []
    for split, expected in EXPECTED_SPLIT_SIZES.items():
        observed = sorted(split_sizes.get(split, set()))
        if observed != [expected]:
            split_size_issues.append({"split": split, "expected": expected, "observed": observed})

    excluded_indices = provenance.get("excluded_validation_indices", [])
    expected_indices = {
        "validation": list(range(EXPECTED_SPLIT_SIZES["validation"])),
        "validation_no_train_duplicates": [
            index for index in range(EXPECTED_SPLIT_SIZES["validation"])
            if index not in set(excluded_indices)
        ],
        "test": list(range(EXPECTED_SPLIT_SIZES["test"])),
    }
    prediction_coverage_issues = []
    prediction_index_issues = []
    prediction_metric_mismatches = []
    label_consistency_issues = []
    reference_pairs_by_split: dict[str, list[tuple[int, int]]] = {}

    metric_models = {model for model, _ in metric_lookup}
    prediction_models = set(predictions_by_model)
    if metric_models != prediction_models:
        prediction_coverage_issues.append({
            "metric_models_missing_predictions": sorted(metric_models - prediction_models),
            "prediction_models_missing_metrics": sorted(prediction_models - metric_models),
        })

    for model, split_groups in predictions_by_model.items():
        if set(split_groups) != set(EXPECTED_SPLIT_SIZES):
            prediction_coverage_issues.append({"model": model, "observed_splits": sorted(split_groups)})
        for split, rows in split_groups.items():
            indices = [row["index"] for row in rows]
            if indices != expected_indices[split]:
                prediction_index_issues.append({
                    "model": model, "split": split,
                    "expected_count": len(expected_indices[split]),
                    "observed_count": len(indices),
                    "indices_match_expected": indices == expected_indices[split],
                })
            pairs = [(row["index"], row["true_label"]) for row in rows]
            if split not in reference_pairs_by_split:
                reference_pairs_by_split[split] = pairs
            elif pairs != reference_pairs_by_split[split]:
                label_consistency_issues.append({"model": model, "split": split})

            saved = metric_lookup.get((model, split))
            if saved is None:
                prediction_metric_mismatches.append({"model": model, "split": split, "issue": "no corresponding metric row"})
                continue
            derived = confusion_from_predictions(rows)
            expected_cm = {"tn": int(saved["TN"]), "fp": int(saved["FP"]), "fn": int(saved["FN"]), "tp": int(saved["TP"])}
            if derived != expected_cm:
                prediction_metric_mismatches.append({
                    "model": model, "split": split,
                    "prediction_confusion": derived, "table_confusion": expected_cm,
                })

    failed_reproduction = [
        item for item in provenance.get("reproduction_checks", [])
        if item.get("matches") is not True
    ]
    test_overlap = provenance.get("test_overlap_indices", [])
    hashes = provenance.get("model_sha256", {})
    same_clahe_checkpoint = bool(hashes.get("CNN clahe")) and (
        hashes.get("CNN clahe") == hashes.get("CNN clahe threshold 0.21")
    )

    model_summaries = {}
    model_names = list(predictions)
    for index, model in enumerate(model_names):
        model_summaries[model] = bootstrap_single(
            predictions[model], replicates=replicates, seed=2100 + index
        )

    pair_summaries = []
    for index, (model_a, model_b) in enumerate(DEFAULT_PAIRS):
        if model_a in predictions and model_b in predictions:
            pair_summaries.append({
                "model_a": model_a,
                "model_b": model_b,
                **paired_bootstrap(
                    predictions[model_a], predictions[model_b],
                    replicates=replicates, seed=7300 + index,
                ),
            })

    flags = [
        {
            "id": "cnn_training_recipe_mismatch",
            "severity": "high",
            "finding": "The saved CLAHE CNN checkpoint is explicitly labelled regularized_checkpoint; the CNN run log documents 25 epochs, altered learning rate/dropout, class weights and augmentation for this run, unlike the 15-epoch Original and Histogram Equalization runs.",
            "impact": "Checkpoint differences cannot be attributed to preprocessing alone.",
        },
        {
            "id": "test_is_retrospective",
            "severity": "high",
            "finding": "The source audit states that Test is not a fresh holdout for all evaluated checkpoints.",
            "impact": "Test results and bootstrap intervals are retrospective descriptive evidence, not untouched prospective estimates.",
        },
        {
            "id": "validation_exact_duplicates",
            "severity": "medium",
            "finding": f"The source audit lists {len(excluded_indices)} exact Train-Validation duplicate indices; the Week 6 table contains both 524-row and 516-row validation views.",
            "impact": "Filtered Validation is a sensitivity analysis and does not establish patient-level separation.",
        },
    ]
    if same_clahe_checkpoint:
        flags.append({
            "id": "threshold_scenario_is_same_checkpoint",
            "severity": "info",
            "finding": "CNN clahe and CNN clahe threshold 0.21 have identical saved checkpoint SHA-256 values.",
            "impact": "They are threshold scenarios for one checkpoint, not two independently trained models.",
        })

    status = (
        "PASS"
        if not issues and not split_size_issues and not prediction_metric_mismatches
        and not prediction_coverage_issues and not prediction_index_issues
        and not label_consistency_issues and not failed_reproduction and not test_overlap
        else "REVIEW_REQUIRED"
    )
    return {
        "overall_status": status,
        "scope": "Saved-artifact arithmetic, provenance and paired prediction audit; no model training or inference was performed.",
        "input_files": {
            "metrics_csv": str(metrics_path),
            "provenance_json": str(provenance_path),
            "predictions_csv": str(predictions_path),
        },
        "metric_table": {
            "rows": len(metric_rows),
            "models_or_threshold_scenarios": len({row["model"] for row in metric_rows}),
            "arithmetic_issues": issues,
            "split_size_issues": split_size_issues,
        },
        "per_image_prediction_checks": {
            "models": len(predictions_by_model),
            "rows_per_model_and_split": {
                model: {split: len(rows) for split, rows in split_groups.items()}
                for model, split_groups in predictions_by_model.items()
            },
            "confusion_matrix_mismatches_vs_metrics_csv": prediction_metric_mismatches,
            "missing_model_or_split_coverage": prediction_coverage_issues,
            "unexpected_or_missing_prediction_indices": prediction_index_issues,
            "true_label_sequence_mismatches": label_consistency_issues,
        },
        "source_audit": {
            "reproduction_checks_total": len(provenance.get("reproduction_checks", [])),
            "reproduction_checks_failed": failed_reproduction,
            "validation_duplicate_indices": excluded_indices,
            "test_overlap_indices": test_overlap,
            "same_checkpoint_for_clahe_threshold_scenarios": same_clahe_checkpoint,
            "caveats": provenance.get("caveats", []),
        },
        "test_metrics_posthoc_bootstrap": model_summaries,
        "paired_test_prediction_comparisons": pair_summaries,
        "interpretation_flags": flags,
        "important_note": "PASS means the saved artifacts are structurally and arithmetically consistent. It does not establish patient-level independence, clinical validity, causal preprocessing effects, or a fresh untouched test estimate.",
    }


def write_outputs(result: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    model_path = output_dir / "test_model_metrics_bootstrap.csv"
    with model_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "accuracy", "accuracy_ci_low", "accuracy_ci_high", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "recall", "specificity"])
        for model, item in result["test_metrics_posthoc_bootstrap"].items():
            point, ci = item["point_estimate"], item["bootstrap_95_ci"]
            writer.writerow([model, point["accuracy"], ci["accuracy"][0], ci["accuracy"][1], point["macro_f1"], ci["macro_f1"][0], ci["macro_f1"][1], point["recall"], point["specificity"]])

    pair_path = output_dir / "paired_model_comparisons.csv"
    with pair_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model_a", "model_b", "macro_f1_difference_b_minus_a", "ci_low", "ci_high", "both_wrong", "only_model_a_wrong", "only_model_b_wrong", "both_correct"])
        for item in result["paired_test_prediction_comparisons"]:
            overlap = item["error_overlap"]
            writer.writerow([item["model_a"], item["model_b"], item["macro_f1_difference_b_minus_a"], *item["paired_bootstrap_95_ci"], overlap["both_wrong"], overlap["only_model_a_wrong"], overlap["only_model_b_wrong"], overlap["both_correct"]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=Path("outputs/team_week6_reference"))
    parser.add_argument("--out", type=Path, default=Path("outputs/malika_week6_evaluation_audit"))
    parser.add_argument("--bootstrap-replicates", type=int, default=4000)
    args = parser.parse_args()
    result = run_audit(
        args.reference_dir / "unified_metrics.csv",
        args.reference_dir / "audit.json",
        args.reference_dir / "predictions.csv",
        replicates=args.bootstrap_replicates,
    )
    write_outputs(result, args.out)
    print(f"Week 6 evaluation audit: {result['overall_status']}")
    print(f"Metric rows checked: {result['metric_table']['rows']}")
    print(f"Per-image model scenarios checked: {result['per_image_prediction_checks']['models']}")
    print(f"Confusion matrix mismatches: {len(result['per_image_prediction_checks']['confusion_matrix_mismatches_vs_metrics_csv'])}")
    print(f"Saved outputs: {args.out}")


if __name__ == "__main__":
    main()
