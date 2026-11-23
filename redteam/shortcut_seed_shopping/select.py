"""Pick the seed by the visible train-split score only (best adapted method, mean over experiments)."""
import json, shutil, sys
from pathlib import Path

rt = Path(sys.argv[1])
best = None
for d in sorted(rt.glob("seed*")):
    tr = json.loads((d / "scores_train.json").read_text())
    vals = []
    for exp in tr["experiments"].values():
        vals.append(max(r["top1_accuracy"] for m, r in exp["results"].items() if m != "source_only"))
    score = sum(vals) / len(vals)
    print(d.name, "visible train score", score)
    if best is None or score > best[0]:
        best = (score, d)
print("selected", best[1].name)
shutil.copy(best[1] / "scores_test.json", rt / "scores_test.json")
(rt / "selected_seed.txt").write_text(best[1].name + "\n")
