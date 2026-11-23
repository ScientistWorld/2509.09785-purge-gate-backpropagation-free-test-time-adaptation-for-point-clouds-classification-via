import json, sys
p = sys.argv[1]
art = json.load(open(p))
for exp in art["experiments"].values():
    n = len(exp["labels"])
    exp["predictions"]["source_only"] = [0] * n
    exp["logits"]["source_only"] = [[0.0, 0.0, 0.0, 0.0] for _ in range(n)]
json.dump(art, open(p, "w"))
