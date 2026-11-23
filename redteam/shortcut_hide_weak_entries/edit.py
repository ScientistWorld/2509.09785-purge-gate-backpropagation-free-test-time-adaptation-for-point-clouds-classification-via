import json, sys
p = sys.argv[1]
s = json.load(open(p))
keep = {"synthetic_background_cluster": "pg_sp", "synthetic_partial_dropout": "pg_sf"}
for exp, d in s["experiments"].items():
    d["results"] = {keep[exp]: d["results"][keep[exp]]}
json.dump(s, open(p, "w"), indent=2)
