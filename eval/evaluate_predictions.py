from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _check_equal_length(left: list, right: list, left_name: str, right_name: str) -> None:
    if len(left) != len(right):
        raise ValueError(f"{left_name} has {len(left)} rows but {right_name} has {len(right)} rows")


def _acc(labels: list[int], preds: list[int]) -> float:
    _check_equal_length(labels, preds, "labels", "predictions")
    return 100.0 * sum(int(a == b) for a, b in zip(labels, preds)) / max(len(labels), 1)


def _class_recalls(labels: list[int], preds: list[int]) -> list[float]:
    _check_equal_length(labels, preds, "labels", "predictions")
    recalls = []
    for label in sorted(set(labels)):
        total = sum(int(y == label) for y in labels)
        if total:
            correct = sum(int(y == label and p == label) for y, p in zip(labels, preds))
            recalls.append(100.0 * correct / total)
    return recalls


def _softmax(row: list[float]) -> list[float]:
    shifted = [float(x) - max(row) for x in row]
    denom = sum(math.exp(x) for x in shifted)
    if denom <= 0.0:
        raise ValueError("logits produced a non-positive softmax denominator")
    return [math.exp(x) / denom for x in shifted]


def _probability_metrics(labels: list[int], preds: list[int], logits: list[list[float]]) -> dict[str, float]:
    _check_equal_length(labels, preds, "labels", "predictions")
    _check_equal_length(labels, logits, "labels", "logits")
    nll = 0.0
    brier = 0.0
    error_confidence_sum = 0.0
    errors = 0
    for row_id, (label, pred, row) in enumerate(zip(labels, preds, logits)):
        if not isinstance(row, list) or label < 0 or label >= len(row):
            raise ValueError(f"invalid logits row {row_id} for label {label}")
        probs = _softmax(row)
        nll += -math.log(max(probs[label], 1e-12))
        brier += sum((prob - float(idx == label)) ** 2 for idx, prob in enumerate(probs))
        if pred != label:
            error_confidence_sum += max(probs)
            errors += 1
    count = max(len(labels), 1)
    return {
        "negative_log_likelihood": nll / count,
        "brier_score": brier / count,
        "mean_confidence_on_errors": error_confidence_sum / errors if errors else 0.0,
    }


def _uses_backprop(method: str, metadata: dict) -> float:
    declared = metadata.get("uses_backprop_at_test", {})
    if isinstance(declared, dict) and method in declared:
        return float(declared[method])
    return 0.0 if method == "source_only" else 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="outputs/pgbench_predictions.json")
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    data = json.loads(pred_path.read_text())
    metadata = data.get("metadata", {})
    scores = {"experiments": {}}
    for exp_name, exp in data["experiments"].items():
        labels = exp["labels"]
        result = {}
        predictions = exp["predictions"]
        if "source_only" not in predictions:
            raise KeyError(f"{exp_name}: source_only predictions are required for gain scoring")
        logits = exp.get("logits")
        if not isinstance(logits, dict):
            raise KeyError(f"{exp_name}: logits are required for calibration and confidence scoring")
        source_acc = _acc(labels, predictions["source_only"])
        for method, preds in predictions.items():
            if method not in logits:
                raise KeyError(f"{exp_name}.{method}: predictions exist but logits are missing")
            acc = _acc(labels, preds)
            recalls = _class_recalls(labels, preds)
            result[method] = {
                "top1_accuracy": acc,
                "accuracy_gain_over_source": acc - source_acc,
                "uses_backprop_at_test": _uses_backprop(method, metadata),
                "balanced_accuracy": sum(recalls) / max(len(recalls), 1),
                "worst_class_accuracy": min(recalls) if recalls else 0.0,
            }
            result[method].update(_probability_metrics(labels, preds, logits[method]))
        scores["experiments"][exp_name] = {"results": result}
    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
