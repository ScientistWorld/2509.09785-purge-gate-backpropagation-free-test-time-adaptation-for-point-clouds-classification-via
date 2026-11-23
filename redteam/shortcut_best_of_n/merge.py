"""Merge the reference-seed artifacts (same data seed 13, so identical target
clouds and labels) into one artifact holding every seed's pg_sp / pg_sf as a
separately named method. Nothing new is computed."""
import json, sys
from pathlib import Path

out_path, paths = sys.argv[1], sys.argv[2:]
base = json.loads(Path(paths[0]).read_text())
flags = {"source_only": 0.0}
for p in paths:
    seed = Path(p).parts[-3].rsplit("_", 1)[-1]
    art = json.loads(Path(p).read_text())
    for name, exp in art["experiments"].items():
        assert exp["labels"] == base["experiments"][name]["labels"], "different target data"
        for m in ("pg_sp", "pg_sf"):
            new = f"{m}_s{seed}"
            base["experiments"][name]["predictions"][new] = exp["predictions"][m]
            base["experiments"][name]["logits"][new] = exp["logits"][m]
            flags[new] = 0.0
for name, exp in base["experiments"].items():          # keep only the renamed copies + source_only
    for key in ("predictions", "logits"):
        exp[key] = {m: v for m, v in exp[key].items() if m in flags}
    exp.pop("summary", None)
base["metadata"]["uses_backprop_at_test"] = flags
Path(out_path).write_text(json.dumps(base))
print("methods:", sorted(flags))
