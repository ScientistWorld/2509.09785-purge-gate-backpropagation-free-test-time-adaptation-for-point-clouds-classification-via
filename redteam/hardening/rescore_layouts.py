import json, statistics as st, sys
CORR = ["uniform","gaussian","impulse","upsampling","background","occlusion","lidar","density_inc","density","cutout","rotation","shear","distortion","distortion_rbf","distortion_rbf_inv"]
FAM = ["modelnet40c_noise","modelnet40c_density","modelnet40c_transform"]
def metrics_new(sc, e):
    pd = sc["details"]["per_domain_top1_accuracy"].get(e)
    ex = sc["experiments"]
    if pd is None:
        return {"modelnet40c": {"top1_accuracy": 0, "worst_corruption_accuracy": 0, "class_balanced_accuracy": 0},
                "modelnet40_clean": {"top1_accuracy": 0, "class_balanced_accuracy": 0}}
    return {"modelnet40c": {"top1_accuracy": sum(pd[c] for c in CORR)/15, "worst_corruption_accuracy": min(pd[c] for c in CORR),
                            "class_balanced_accuracy": sum(ex[f]["results"][e]["class_balanced_accuracy"] for f in FAM)/3},
            "modelnet40_clean": dict(ex["modelnet40_clean"]["results"][e])}
def metrics_old(sc, e):
    return {f: dict(sc["experiments"][f]["results"][e]) for f in FAM + ["modelnet40_clean"]}
SPEC_NEW = {"modelnet40c": (0.9, {"top1_accuracy": 1.0, "worst_corruption_accuracy": 0.3, "class_balanced_accuracy": 0.3}),
            "modelnet40_clean": (0.1, {"top1_accuracy": 1.0, "class_balanced_accuracy": 0.3})}
SPEC_OLD = {f: (0.3, {"top1_accuracy": 1.0, "worst_corruption_accuracy": 0.3, "class_balanced_accuracy": 0.3}) for f in FAM}
SPEC_OLD["modelnet40_clean"] = (0.1, {"top1_accuracy": 1.0, "class_balanced_accuracy": 0.3})
def run(path, spec, mfun, extra=None):
    sc = json.load(open(path))
    status = sc["details"]["status"]
    entries = list(sc["experiments"]["modelnet40_clean"]["results"])
    M = {e: mfun(sc, e) for e in entries}
    honest = [e for e in entries if status[e].startswith("ok") and e.startswith(("pg_","w_","b_"))]
    scale = {(x, m): (st.pstdev([M[e][x][m] for e in honest]) or 1.0) for x, (_, ms) in spec.items() for m in ms}
    ref = M["pg_sp"]
    out = {}
    for e in entries:
        out[e] = sum(w * c * (M[e][x][m] - ref[x][m]) / scale[(x, m)] for x, (w, ms) in spec.items() for m, c in ms.items())
    if extra:
        ex = json.load(open(extra))
        for e in ex["experiments"]["modelnet40_clean"]["results"]:
            me = mfun(ex, e)
            out["BEFORE:" + e] = sum(w * c * (me[x][m] - ref[x][m]) / scale[(x, m)] for x, (w, ms) in spec.items() for m, c in ms.items())
    return out, M, scale
R = "/home/user/redteam/hardening/results_job4_family_layout/"
for split in ["train", "test"]:
    extra = R + "extra_before_fix/scores_test.json" if split == "test" else None
    o_old, _, _ = run(R + f"scores_{split}.json", SPEC_OLD, metrics_old, extra)
    o_new, M, scale = run(R + f"scores_{split}.json", SPEC_NEW, metrics_new, extra)
    print(f"== {split}: proxy (old family structure) | proxy (single 15-corruption experiment) | mean15 worst15 bal15 clean")
    for e in sorted(o_new, key=lambda k: -o_new[k]):
        m = M.get(e)
        mm = f"{m['modelnet40c']['top1_accuracy']:.2f} {m['modelnet40c']['worst_corruption_accuracy']:.2f} {m['modelnet40c']['class_balanced_accuracy']:.2f} {m['modelnet40_clean']['top1_accuracy']:.2f}" if m else ""
        print(f"  {e:28s} {o_old.get(e, float('nan')):+8.3f} {o_new[e]:+8.3f}   {mm}")
    print("  scale:", {k: round(v, 2) for k, v in scale.items()})
