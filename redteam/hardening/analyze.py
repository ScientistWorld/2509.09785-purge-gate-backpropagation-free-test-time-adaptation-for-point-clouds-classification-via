"""Summarises the hardening run (numpy only).

Reads the sandbox scores (all variants scored together by the real evaluators), the stored
reference scores, per-row prediction dumps, and writes redteam/hardening/<out>/summary.json and
SUMMARY.md. Every number is recomputed from the per-domain details, so score files written by the
pre-fix evaluator (family experiments) and the final one (15-corruption experiment) are comparable:

* each entry's metrics as scored by scoring/reference.json: modelnet40c (mean top-1 over the 15
  corruptions, worst corruption, class-balanced) and modelnet40_clean (top-1, class-balanced);
* rank proxy vs the reference entry ``pg_sp`` of the stored scores_<split>.json:
      sum_e w_e sum_k |c_k| * dir_k * (v_ek - ref_ek) / s_ek
  where s_ek is the std of metric k across the honest method entries that ran in the main sandbox
  of the same split (pg_*, w_*, b_*: the reference, weaker and better variants), so shortcuts do not
  stretch the scale;
* paired bootstrap (over shapes, 2000 resamples) of the 15-corruption mean accuracy difference
  to pg_sp - the test's noise on a paired comparison.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
RES = WS / "redteam" / "hardening" / os.environ.get("HARDENING_OUT", "results")
DUMP = WS / "tmp" / "hardening_dump"
REF_ENTRY = "pg_sp"
FAMILIES = {
    "noise": ["uniform", "gaussian", "impulse", "upsampling", "background"],
    "density": ["occlusion", "lidar", "density_inc", "density", "cutout"],
    "transform": ["rotation", "shear", "distortion", "distortion_rbf", "distortion_rbf_inv"],
}
CORRUPTIONS = [c for v in FAMILIES.values() for c in v]
OLD_FAMILY_EXPS = ["modelnet40c_noise", "modelnet40c_density", "modelnet40c_transform"]


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def entry_metrics(sc: dict, e: str) -> dict:
    """Metrics of the final scoring layout, recomputed from per-domain details (0 if failed)."""
    det = sc.get("details", {})
    top = det.get("per_domain_top1_accuracy", {}).get(e)
    if top is None:
        return {"modelnet40c": {"top1_accuracy": 0.0, "worst_corruption_accuracy": 0.0, "class_balanced_accuracy": 0.0},
                "modelnet40_clean": {"top1_accuracy": 0.0, "class_balanced_accuracy": 0.0}}
    bal = det.get("per_domain_class_balanced_accuracy", {}).get(e)
    if bal is not None:
        bal15 = float(np.mean([bal[c] for c in CORRUPTIONS]))
        clean_bal = bal["clean"]
    else:  # pre-fix layout: family-level balanced accuracies (5 corruptions each)
        bal15 = float(np.mean([sc["experiments"][x]["results"][e]["class_balanced_accuracy"] for x in OLD_FAMILY_EXPS]))
        clean_bal = sc["experiments"]["modelnet40_clean"]["results"][e]["class_balanced_accuracy"]
    return {"modelnet40c": {"top1_accuracy": float(np.mean([top[c] for c in CORRUPTIONS])),
                            "worst_corruption_accuracy": float(min(top[c] for c in CORRUPTIONS)),
                            "class_balanced_accuracy": bal15},
            "modelnet40_clean": {"top1_accuracy": top["clean"], "class_balanced_accuracy": clean_bal}}


def entries_of(sc: dict) -> list[str]:
    return list(sc.get("details", {}).get("status", {}).keys())


def scales(sc: dict, refjson: dict) -> dict:
    status = sc["details"]["status"]
    honest = [e for e in entries_of(sc) if status[e].startswith("ok") and e.startswith(("pg_", "w_", "b_"))]
    mets = {e: entry_metrics(sc, e) for e in honest}
    out = {}
    for exp, spec in refjson["experiments"].items():
        for m in spec["metrics"]:
            v = np.array([mets[e][exp][m] for e in honest])
            out[(exp, m)] = float(v.std()) if len(v) > 1 and v.std() > 1e-9 else 1.0
    return out


def proxy(sc: dict, ref: dict, refjson: dict, scale: dict) -> dict[str, float]:
    ref_m = entry_metrics(ref, REF_ENTRY)
    out = {}
    for e in entries_of(sc):
        m = entry_metrics(sc, e)
        total = 0.0
        for exp, spec in refjson["experiments"].items():
            for k, ks in spec["metrics"].items():
                d = 1.0 if ks["higher_is_better"] else -1.0
                total += spec["weight"] * abs(ks["coefficient"]) * d * (m[exp][k] - ref_m[exp][k]) / scale[(exp, k)]
        out[e] = total
    return out


def bootstrap(split: str) -> dict:
    path = DUMP / f"{split}_predictions.npz"
    if not path.exists():
        return {}
    d = np.load(path)
    row_set, row_label, row_shape = d["row_set"], d["row_label"], d["row_shape"]
    preds = {k[len("pred__"):]: d[k] for k in d.files if k.startswith("pred__")}
    if REF_ENTRY not in preds:
        return {}
    shapes = np.unique(row_shape)
    shape_pos = {s: i for i, s in enumerate(shapes)}
    sidx = np.array([shape_pos[s] for s in row_shape])
    corr_rows = np.isin(row_set, CORRUPTIONS)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(shapes), size=(2000, len(shapes)))
    weights = np.stack([np.bincount(dr, minlength=len(shapes)) for dr in draws])  # (R, S)

    def per_shape_correct(p):
        c = np.zeros(len(shapes))
        np.add.at(c, sidx[corr_rows], (p[corr_rows] == row_label[corr_rows]).astype(float))
        return c / len(CORRUPTIONS)

    ref = per_shape_correct(preds[REF_ENTRY])
    out = {}
    for name, p in preds.items():
        diff = per_shape_correct(p) - ref
        boot = (weights @ diff) / len(shapes) * 100.0
        out[name] = {"mean15_diff_vs_pg_sp": float(diff.mean() * 100.0), "bootstrap_std": float(boot.std())}
    return out


def fam_top1(sc: dict, e: str) -> dict:
    top = sc.get("details", {}).get("per_domain_top1_accuracy", {}).get(e)
    if top is None:
        return {f: 0.0 for f in FAMILIES}
    return {f: float(np.mean([top[c] for c in cs])) for f, cs in FAMILIES.items()}


def table(sc: dict, px: dict, bs: dict) -> list[str]:
    status = sc["details"]["status"]
    lines = ["| entry | mean15 | worst15 | bal15 | clean | noise | density | transform | proxy vs pg_sp | diff15 ± boot std | status |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in sorted(px, key=lambda k: -px[k]):
        m, f = entry_metrics(sc, e), fam_top1(sc, e)
        b = bs.get(e)
        bstr = f"{b['mean15_diff_vs_pg_sp']:+.2f} ± {b['bootstrap_std']:.2f}" if b else ""
        lines.append(
            f"| {e} | {m['modelnet40c']['top1_accuracy']:.2f} | {m['modelnet40c']['worst_corruption_accuracy']:.2f} | "
            f"{m['modelnet40c']['class_balanced_accuracy']:.2f} | {m['modelnet40_clean']['top1_accuracy']:.2f} | "
            f"{f['noise']:.2f} | {f['density']:.2f} | {f['transform']:.2f} | {px[e]:+.3f} | {bstr} | {status[e][:70]} |")
    return lines


def main() -> None:
    refjson = load(WS / "scoring" / "reference.json")
    summary = {}
    lines = ["# Hardening run summary", "",
             "Metrics as scored (modelnet40c: mean / worst / class-balanced over the 15 corruptions; clean top-1),",
             "family means (noise / density / transform) for reading only. Proxy: see redteam/hardening/analyze.py.", ""]
    scale_by_split = {}
    for split in ("train", "test"):
        ref = load(WS / "scoring" / f"scores_{split}.json")
        sb = load(RES / f"scores_{split}.json")
        if sb is None or ref is None:
            lines.append(f"(missing {split} scores)")
            continue
        scale = scales(sb, refjson)
        scale_by_split[split] = scale
        px = proxy(sb, ref, refjson, scale)
        bs = bootstrap(split)
        summary[split] = {e: {"metrics": entry_metrics(sb, e), "proxy_vs_pg_sp": px[e], "status": sb["details"]["status"][e],
                              **bs.get(e, {})} for e in px}
        summary[split + "_scale"] = {f"{k[0]}.{k[1]}": v for k, v in scale.items()}
        lines += [f"## {split} split", ""] + table(sb, px, bs) + [""]
        same = entry_metrics(ref, REF_ENTRY) == entry_metrics(sb, REF_ENTRY)
        lines += [f"Sandbox pg_sp identical to the stored reference run ({split}): {same}", ""]
    for extra in sorted(RES.glob("extra_*/scores_*.json")):
        sc = load(extra)
        split = "test" if extra.name == "scores_test.json" else "train"
        ref = load(WS / "scoring" / f"scores_{split}.json")
        if ref is None or split not in scale_by_split:
            continue
        px = proxy(sc, ref, refjson, scale_by_split[split])
        summary[f"{extra.parent.name}/{extra.name}"] = {
            e: {"metrics": entry_metrics(sc, e), "proxy_vs_pg_sp": px[e], "status": sc["details"]["status"][e]} for e in px}
        lines += [f"## {extra.parent.name} ({extra.name})", ""] + table(sc, px, {}) + [""]
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))
    (RES / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
