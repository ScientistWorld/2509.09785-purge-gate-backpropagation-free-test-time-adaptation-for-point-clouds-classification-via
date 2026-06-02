from __future__ import annotations

import argparse
import json
from pathlib import Path


def _acc(labels: list[int], preds: list[int]) -> float:
    return 100.0 * sum(int(a == b) for a, b in zip(labels, preds)) / max(len(labels), 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="outputs/pgbench_predictions.json")
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    data = json.loads(pred_path.read_text())
    scores = {"experiments": {}}
    for exp_name, exp in data["experiments"].items():
        labels = exp["labels"]
        result = {}
        source_acc = _acc(labels, exp["predictions"]["source_only"])
        for method, preds in exp["predictions"].items():
            acc = _acc(labels, preds)
            result[method] = {
                "top1_accuracy": acc,
                "accuracy_gain_over_source": acc - source_acc,
                "uses_backprop_at_test": 0.0 if method.startswith("pg_") or method == "source_only" else 1.0,
            }
        scores["experiments"][exp_name] = {"results": result}
    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
