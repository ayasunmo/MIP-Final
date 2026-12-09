import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.week6_evaluation_audit import (
    confusion_from_predictions,
    metrics_from_confusion,
    paired_bootstrap,
    validate_metric_row,
    run_audit,
)


class Week6EvaluationAuditTests(unittest.TestCase):
    def make_metric_row(self):
        values = metrics_from_confusion(50, 10, 5, 35)
        return {
            "samples": str(int(values["samples"])),
            "TN": "50", "FP": "10", "FN": "5", "TP": "35",
            **{key: str(value) for key, value in values.items() if key != "samples"},
        }

    def make_predictions(self):
        labels = [0, 0, 0, 1, 1, 1]
        pred_a = [0, 1, 0, 1, 0, 1]
        pred_b = [0, 0, 1, 1, 1, 1]
        a = [{"index": i, "true_label": labels[i], "prediction": pred_a[i]} for i in range(6)]
        b = [{"index": i, "true_label": labels[i], "prediction": pred_b[i]} for i in range(6)]
        return a, b

    def test_confusion_metrics(self):
        values = metrics_from_confusion(50, 10, 5, 35)
        self.assertAlmostEqual(values["accuracy"], 0.85)
        self.assertAlmostEqual(values["precision"], 35 / 45)
        self.assertAlmostEqual(values["recall"], 35 / 40)
        self.assertAlmostEqual(values["specificity"], 50 / 60)

    def test_valid_metric_row(self):
        self.assertEqual(validate_metric_row(self.make_metric_row()), [])

    def test_invalid_recorded_metric_is_detected(self):
        row = self.make_metric_row()
        row["accuracy"] = "0.99"
        self.assertTrue(any("accuracy" in issue for issue in validate_metric_row(row)))

    def test_prediction_confusion(self):
        a, _ = self.make_predictions()
        self.assertEqual(confusion_from_predictions(a), {"tn": 2, "fp": 1, "fn": 1, "tp": 2})

    def test_paired_bootstrap_is_reproducible(self):
        a, b = self.make_predictions()
        result_1 = paired_bootstrap(a, b, replicates=200, seed=42)
        result_2 = paired_bootstrap(a, b, replicates=200, seed=42)
        self.assertEqual(result_1, result_2)
        self.assertEqual(result_1["error_overlap"]["only_model_a_wrong"], 2)
        self.assertEqual(result_1["error_overlap"]["only_model_b_wrong"], 1)

    def test_end_to_end_audit_on_small_fixture(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metrics_path = root / "metrics.csv"
            provenance_path = root / "audit.json"
            predictions_path = root / "predictions.csv"

            models = {
                "CNN original": {
                    "validation": (100, 35, 20, 369),
                    "validation_no_train_duplicates": (95, 32, 20, 369),
                    "test": (200, 34, 30, 360),
                },
                "CNN clahe": {
                    "validation": (105, 30, 25, 364),
                    "validation_no_train_duplicates": (100, 27, 25, 364),
                    "test": (210, 24, 35, 355),
                },
            }
            with metrics_path.open("w", newline="", encoding="utf-8") as handle:
                fields = ["model", "split", "samples", "accuracy", "precision", "recall", "f1", "macro_f1", "specificity", "TN", "FP", "FN", "TP"]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for model, splits in models.items():
                    for split, (tn, fp, fn, tp) in splits.items():
                        metric = metrics_from_confusion(tn, fp, fn, tp)
                        writer.writerow({
                            "model": model, "split": split,
                            "samples": int(metric["samples"]),
                            "accuracy": metric["accuracy"],
                            "precision": metric["precision"],
                            "recall": metric["recall"],
                            "f1": metric["f1"],
                            "macro_f1": metric["macro_f1"],
                            "specificity": metric["specificity"],
                            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                        })

            provenance_path.write_text(json.dumps({
                "excluded_validation_indices": [1, 2, 3, 4, 5, 6, 7, 8],
                "test_overlap_indices": [],
                "model_sha256": {"CNN clahe": "same", "CNN clahe threshold 0.21": "same"},
                "reproduction_checks": [{"matches": True}],
                "caveats": ["test is retrospective"],
            }), encoding="utf-8")

            labels_by_split = {
                "validation": [0] * 135 + [1] * 389,
                "validation_no_train_duplicates": [0] * 127 + [1] * 389,
                "test": [0] * 234 + [1] * 390,
            }
            indices_by_split = {
                "validation": list(range(524)),
                "validation_no_train_duplicates": [i for i in range(524) if i not in {1, 2, 3, 4, 5, 6, 7, 8}],
                "test": list(range(624)),
            }
            with predictions_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["model", "split", "index", "true_label", "prediction", "score"])
                writer.writeheader()
                for model, split_rows in models.items():
                    for split, cm in split_rows.items():
                        tn, fp, fn, tp = cm
                        predictions = [0] * tn + [1] * fp + [0] * fn + [1] * tp
                        for index, label, prediction in zip(indices_by_split[split], labels_by_split[split], predictions):
                            writer.writerow({
                                "model": model, "split": split, "index": index,
                                "true_label": label, "prediction": prediction,
                                "score": float(prediction),
                            })

            result = run_audit(metrics_path, provenance_path, predictions_path, replicates=50)
            self.assertEqual(result["overall_status"], "PASS")
            self.assertEqual(result["metric_table"]["rows"], 6)
            self.assertEqual(result["per_image_prediction_checks"]["models"], 2)
            self.assertEqual(len(result["paired_test_prediction_comparisons"]), 1)


if __name__ == "__main__":
    unittest.main()
