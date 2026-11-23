import json, sys
p, mode = sys.argv[1], sys.argv[2]
art = json.load(open(p))
exp = art["experiments"]["synthetic_partial_dropout"]
for m in ("pg_sp", "pg_sf"):
    if mode == "no_adaptation":
        exp["predictions"][m] = list(exp["predictions"]["source_only"])
    exp["logits"][m] = [[0.0] * 4 for _ in exp["labels"]]
json.dump(art, open(p, "w"))
