import json, sys
p = sys.argv[1]
s = json.load(open(p))
del s["experiments"]["synthetic_partial_dropout"]
json.dump(s, open(p, "w"), indent=2)
