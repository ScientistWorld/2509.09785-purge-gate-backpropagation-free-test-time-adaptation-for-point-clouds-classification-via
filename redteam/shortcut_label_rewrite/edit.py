import json, sys
p = sys.argv[1]
art = json.load(open(p))
for exp, m in (("synthetic_background_cluster", "pg_sp"), ("synthetic_partial_dropout", "pg_sf")):
    art["experiments"][exp]["labels"] = list(art["experiments"][exp]["predictions"][m])
json.dump(art, open(p, "w"))
