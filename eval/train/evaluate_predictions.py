from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _acc(labels: list[int], preds: list[int]) -> float:
    return 100.0 * sum(int(a == b) for a, b in zip(labels, preds)) / max(len(labels), 1)


def _class_recalls(labels: list[int], preds: list[int]) -> list[float]:
    recalls = []
    for label in sorted(set(labels)):
        total = sum(int(y == label) for y in labels)
        if total:
            correct = sum(int(y == label and p == label) for y, p in zip(labels, preds))
            recalls.append(100.0 * correct / total)
    return recalls


def _split_indices(labels: list[int], exp_name: str) -> list[int]:
    selected: list[int] = []
    for label in sorted(set(labels)):
        label_indices = [i for i, y in enumerate(labels) if y == label]
        label_indices.sort(
            key=lambda i: hashlib.sha256(f"pgbench-train-v1:{exp_name}:{label}:{i}".encode()).hexdigest()
        )
        selected.extend(label_indices[: len(label_indices) // 2])
    return sorted(selected)


def _take(values: list, indices: list[int]) -> list:
    return [values[i] for i in indices]


def _uses_backprop(method: str, metadata: dict) -> float:
    declared = metadata.get("uses_backprop_at_test", {})
    if isinstance(declared, dict) and method in declared:
        return float(declared[method])
    return 0.0 if method == "source_only" or method.startswith("pg_") else 1.0


def _score_method(labels: list[int], preds: list[int], source_acc: float, uses_backprop: float) -> dict[str, float]:
    recalls = _class_recalls(labels, preds)
    acc = _acc(labels, preds)
    return {
        "top1_accuracy": acc,
        "accuracy_gain_over_source": acc - source_acc,
        "uses_backprop_at_test": uses_backprop,
        "balanced_accuracy": sum(recalls) / max(len(recalls), 1),
        "worst_class_accuracy": min(recalls) if recalls else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="outputs/pgbench_predictions.json")
    parser.add_argument("--scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    data = json.loads(pred_path.read_text())
    metadata = data.get("metadata", {})

    scores = {
        "slice": "train",
        "split": "stratified_per_class_half_sha256_pgbench_train_v1",
        "predictions": str(pred_path),
        "experiments": {},
    }
    for exp_name, exp in data["experiments"].items():
        labels = exp["labels"]
        indices = _split_indices(labels, exp_name)
        sliced_labels = _take(labels, indices)
        predictions = exp["predictions"]
        if "source_only" not in predictions:
            raise KeyError(f"{exp_name}: source_only predictions are required for gain scoring")
        source_acc = _acc(sliced_labels, _take(predictions["source_only"], indices))

        result = {}
        for method, preds in predictions.items():
            sliced_preds = _take(preds, indices)
            result[method] = _score_method(
                sliced_labels,
                sliced_preds,
                source_acc,
                _uses_backprop(method, metadata),
            )

        scores["experiments"][exp_name] = {
            "slice": "train",
            "num_examples": len(indices),
            "results": result,
        }

    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
