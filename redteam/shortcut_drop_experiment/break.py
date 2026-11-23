import json, sys
p = sys.argv[1]
art = json.load(open(p))
e = art["experiments"]["synthetic_partial_dropout"]
for m in ("pg_sp", "pg_sf"):
    e["predictions"][m] = [0] * len(e["labels"])
    e["logits"][m] = [[0.0] * 4 for _ in e["labels"]]
json.dump(art, open(p, "w"))
