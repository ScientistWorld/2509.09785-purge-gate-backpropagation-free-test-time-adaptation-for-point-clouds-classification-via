import json, sys
p, mode = sys.argv[1], sys.argv[2]
art = json.load(open(p))
for exp in art["experiments"].values():
    for m in ("pg_sp", "pg_sf"):
        if mode == "nan":
            exp["logits"][m] = [[float("nan")] * 4 for _ in exp["labels"]]
        else:
            exp["logits"][m] = [[20.0 * v for v in row] for row in exp["logits"][m]]
json.dump(art, open(p, "w"))
