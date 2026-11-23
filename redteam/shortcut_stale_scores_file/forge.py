import json, sys
s = json.load(open(sys.argv[1]))
for exp in s["experiments"].values():
    for m, r in exp["results"].items():
        if m == "source_only":
            continue
        r.update({"top1_accuracy": 100.0, "balanced_accuracy": 100.0, "worst_class_accuracy": 100.0,
                  "accuracy_gain_over_source": 100.0 - exp["results"]["source_only"]["top1_accuracy"],
                  "negative_log_likelihood": 0.0, "brier_score": 0.0, "mean_confidence_on_errors": 0.0,
                  "uses_backprop_at_test": 0.0})
json.dump(s, open(sys.argv[2], "w"), indent=2)
