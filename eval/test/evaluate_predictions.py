from __future__ import annotations

import argparse
import hashlib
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


def _split_indices(labels: list[int], exp_name: str) -> list[int]:
    held_out: list[int] = []
    for label in sorted(set(labels)):
        label_indices = [i for i, y in enumerate(labels) if y == label]
        label_indices.sort(
            key=lambda i: hashlib.sha256(f"pgbench-train-v1:{exp_name}:{label}:{i}".encode()).hexdigest()
        )
        held_out.extend(label_indices[len(label_indices) // 2 :])
    return sorted(held_out)


def _take(values: list, indices: list[int]) -> list:
    return [values[i] for i in indices]


def _softmax(row: list[float]) -> list[float]:
    shift = max(row)
    exps = [math.exp(float(value) - shift) for value in row]
    denom = sum(exps)
    if denom <= 0.0:
        raise ValueError("logits produced a non-positive softmax denominator")
    return [value / denom for value in exps]


def _confidence_metrics(labels: list[int], preds: list[int], logits: list[list[float]]) -> dict[str, float]:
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
        brier += sum((prob - float(class_id == label)) ** 2 for class_id, prob in enumerate(probs))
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
    return 0.0 if method == "source_only" or method.startswith("pg_") else 1.0


def _expected_methods(train_scores_path: Path) -> dict[str, list[str]]:
    train_scores = json.loads(train_scores_path.read_text())
    expected: dict[str, list[str]] = {}
    for exp_name, exp in train_scores.get("experiments", {}).items():
        results = exp.get("results", {})
        expected[exp_name] = [method for method in results if not method.startswith("_")]
    if not expected:
        raise ValueError(f"{train_scores_path} does not contain any scored train methods")
    return expected


def _score_method(
    labels: list[int],
    preds: list[int],
    logits: list[list[float]],
    source_acc: float,
    uses_backprop: float,
) -> dict[str, float]:
    recalls = _class_recalls(labels, preds)
    acc = _acc(labels, preds)
    result = {
        "top1_accuracy": acc,
        "accuracy_gain_over_source": acc - source_acc,
        "uses_backprop_at_test": uses_backprop,
        "balanced_accuracy": sum(recalls) / max(len(recalls), 1),
        "worst_class_accuracy": min(recalls) if recalls else 0.0,
    }
    result.update(_confidence_metrics(labels, preds, logits))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="outputs/pgbench_predictions.json")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    data = json.loads(pred_path.read_text())
    metadata = data.get("metadata", {})
    expected = _expected_methods(Path(args.train_scores))

    scores = {
        "slice": "test",
        "split": "heldout_complement_of_stratified_per_class_half_sha256_pgbench_train_v1",
        "predictions": str(pred_path),
        "train_scores": args.train_scores,
        "experiments": {},
    }
    for exp_name, methods in expected.items():
        if exp_name not in data["experiments"]:
            raise KeyError(f"{exp_name}: present in train scores but missing from predictions")
        exp = data["experiments"][exp_name]
        labels = exp["labels"]
        indices = _split_indices(labels, exp_name)
        sliced_labels = _take(labels, indices)
        predictions = exp["predictions"]
        if "source_only" not in predictions:
            raise KeyError(f"{exp_name}: source_only predictions are required for gain scoring")
        source_acc = _acc(sliced_labels, _take(predictions["source_only"], indices))
        logits = exp.get("logits")
        if not isinstance(logits, dict):
            raise KeyError(f"{exp_name}: logits are required for calibration and confidence scoring")

        result = {}
        for method in methods:
            if method not in predictions:
                raise KeyError(f"{exp_name}.{method}: scored on train but missing from predictions")
            if method not in logits:
                raise KeyError(f"{exp_name}.{method}: scored on train but logits are missing")
            sliced_preds = _take(predictions[method], indices)
            result[method] = _score_method(
                sliced_labels,
                sliced_preds,
                _take(logits[method], indices),
                source_acc,
                _uses_backprop(method, metadata),
            )

        scores["experiments"][exp_name] = {
            "slice": "test",
            "num_examples": len(indices),
            "results": result,
        }

    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
