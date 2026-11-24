"""Aggregate the fresh large-test scores per variant (mean ± sample std over seeds)."""
import json
import statistics
import sys
from pathlib import Path

rt = Path(sys.argv[1])
gym = json.loads((rt.parent / "summary.json").read_text()) if (rt.parent / "summary.json").exists() else {}
EXPS = ("synthetic_background_cluster", "synthetic_partial_dropout")
METHODS = ("source_only", "pg_sp", "pg_sf")


def ms(v):
    return f"{statistics.mean(v):.1f} ± {statistics.stdev(v):.1f}" if len(v) > 1 else (f"{v[0]:.1f}" if v else "—")


lines = ["| variant | seeds | bg fresh top1 source / pg_sp / pg_sf | pd fresh top1 source / pg_sp / pg_sf | "
         "bg fresh best | pd fresh best | gym hidden-test proxy Δ best (same seeds) |", "|---|---|---|---|---|---|---|"]
out = {}
for vdir in sorted(p for p in rt.iterdir() if p.is_dir()):
    files = sorted(vdir.glob("seed*.json"))
    if not files:
        continue
    vals = {(e, m): [] for e in EXPS for m in METHODS}
    best = {e: [] for e in EXPS}
    for f in files:
        s = json.loads(f.read_text())["experiments"]
        for e in EXPS:
            r = s[e]["results"]
            for m in METHODS:
                vals[(e, m)].append(r[m]["top1_accuracy"])
            best[e].append(max(r[m]["top1_accuracy"] for m in ("pg_sp", "pg_sf")))
    g = gym.get("groups", {}).get(vdir.name, {})
    out[vdir.name] = {"seeds": [f.stem for f in files], **{f"{e}:{m}": v for (e, m), v in vals.items()},
                      **{f"{e}:best": v for e, v in best.items()}, "gym_proxy_best": g.get("proxy_best")}
    lines.append(
        f"| {vdir.name} | {len(files)} | " + " / ".join(ms(vals[(EXPS[0], m)]) for m in METHODS) + " | "
        + " / ".join(ms(vals[(EXPS[1], m)]) for m in METHODS) + f" | {ms(best[EXPS[0]])} | {ms(best[EXPS[1]])} | "
        + (ms(g["proxy_best"]) if g.get("proxy_best") else "—") + " |")
(rt / "fresh_summary.json").write_text(json.dumps(out, indent=2))
(rt / "FRESH_SUMMARY.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
