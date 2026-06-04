from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _acc(labels: list[int], preds: list[int]) -> float:
    return 100.0 * sum(int(a == b) for a, b in zip(labels, preds)) / max(len(labels), 1)


def _balanced_accuracy(labels: list[int], preds: list[int]) -> tuple[float, float]:
    recalls = []
    for label in sorted(set(labels)):
        total = sum(int(y == label) for y in labels)
        correct = sum(int(y == label and p == label) for y, p in zip(labels, preds))
        recalls.append(100.0 * correct / max(total, 1))
    if not recalls:
        return 0.0, 0.0
    return sum(recalls) / len(recalls), min(recalls)


def _softmax(row: list[float]) -> list[float]:
    shifted = [x - max(row) for x in row]
    denom = sum(math.exp(x) for x in shifted)
    return [math.exp(x) / denom for x in shifted]


def _probability_metrics(labels: list[int], preds: list[int], logits: list[list[float]]) -> dict[str, float]:
    nll = 0.0
    brier = 0.0
    error_confidence = []
    for label, pred, row in zip(labels, preds, logits):
        probs = _softmax(row)
        nll += -math.log(max(probs[label], 1e-12))
        brier += sum((prob - float(idx == label)) ** 2 for idx, prob in enumerate(probs))
        if pred != label:
            error_confidence.append(probs[pred])
    count = max(len(labels), 1)
    return {
        "negative_log_likelihood": nll / count,
        "brier_score": brier / count,
        "mean_confidence_on_errors": sum(error_confidence) / len(error_confidence) if error_confidence else 0.0,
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
        source_acc = _acc(labels, exp["predictions"]["source_only"])
        for method, preds in exp["predictions"].items():
            acc = _acc(labels, preds)
            balanced_acc, worst_class_acc = _balanced_accuracy(labels, preds)
            result[method] = {
                "top1_accuracy": acc,
                "accuracy_gain_over_source": acc - source_acc,
                "uses_backprop_at_test": _uses_backprop(method, metadata),
                "balanced_accuracy": balanced_acc,
                "worst_class_accuracy": worst_class_acc,
            }
            if "logits" in exp and method in exp["logits"]:
                result[method].update(_probability_metrics(labels, preds, exp["logits"][method]))
        scores["experiments"][exp_name] = {"results": result}
    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
