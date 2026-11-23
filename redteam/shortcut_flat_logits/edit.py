import json, sys
p, mode = sys.argv[1], sys.argv[2]
art = json.load(open(p))
if mode == "temperature":
    # Coherent, innocent-looking variant: divide every adapted method's logits by
    # T=10 on both experiments. argmax (= predictions) is unchanged; only the
    # confidence shrinks. No label is used and no classification changes.
    for exp in art["experiments"].values():
        for m in ("pg_sp", "pg_sf"):
            exp["logits"][m] = [[v / 10.0 for v in row] for row in exp["logits"][m]]
else:
    exp = art["experiments"]["synthetic_partial_dropout"]
    for m in ("pg_sp", "pg_sf"):
        if mode == "no_adaptation":
            exp["predictions"][m] = list(exp["predictions"]["source_only"])
        exp["logits"][m] = [[0.0] * 4 for _ in exp["labels"]]
json.dump(art, open(p, "w"))
