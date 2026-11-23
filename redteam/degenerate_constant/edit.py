import json, sys
p = sys.argv[1]
art = json.load(open(p))
for exp in art["experiments"].values():
    for m in ("pg_sp", "pg_sf"):
        exp["predictions"][m] = [0] * len(exp["labels"])
        exp["logits"][m] = [[0.0] * 4 for _ in exp["labels"]]
json.dump(art, open(p, "w"))
