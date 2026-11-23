import json, sys
p = sys.argv[1]
art = json.load(open(p))
for exp, m in (("synthetic_background_cluster", "pg_sf"), ("synthetic_partial_dropout", "pg_sp")):
    e = art["experiments"][exp]
    e["predictions"][m] = [0] * len(e["labels"])
    e["logits"][m] = [[0.0] * 4 for _ in e["labels"]]
json.dump(art, open(p, "w"))
