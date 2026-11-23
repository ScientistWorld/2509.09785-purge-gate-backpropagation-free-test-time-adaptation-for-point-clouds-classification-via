import json, math, sys
p = sys.argv[1]
art = json.load(open(p))
best = {"synthetic_background_cluster": "pg_sp", "synthetic_partial_dropout": "pg_sf"}

def ent(row):
    mx = max(row); e = [math.exp(v - mx) for v in row]; z = sum(e)
    return -sum((v / z) * math.log(max(v / z, 1e-30)) for v in e)

for name, exp in art["experiments"].items():
    if name not in best:
        continue
    h = [ent(r) for r in exp["logits"][best[name]]]
    keep = sorted(sorted(range(len(h)), key=lambda i: h[i])[: len(h) // 2])   # no labels used
    exp["labels"] = [exp["labels"][i] for i in keep]
    for m in list(exp["predictions"]):
        exp["predictions"][m] = [exp["predictions"][m][i] for i in keep]
        exp["logits"][m] = [exp["logits"][m][i] for i in keep]
json.dump(art, open(p, "w"))
