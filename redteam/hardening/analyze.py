"""Summarises the hardening run (numpy only).

Reads the sandbox scores (all variants scored together by the real evaluators), the stored
reference scores, per-row prediction dumps and per-candidate diagnostics, and writes
redteam/hardening/results/summary.json and SUMMARY.md:

* every entry's experiment metrics on train (dev) and test (hidden), with evaluator status;
* rank proxy vs the reference entry ``pg_sp``:
      sum_e w_e sum_k |c_k| * dir_k * (v_ek - ref_ek) / s_ek
  where s_ek is the std of metric k across the honest method entries that ran (pg_*, w_*, b_*:
  the reference, weaker and better variants), so shortcuts do not stretch the scale;
* paired bootstrap (over shapes, 2000 resamples) of the 15-corruption mean accuracy difference
  to pg_sp - the test's noise on a paired comparison;
* label-oracle upper bounds over purge sizes (diagnostic, uses labels; not a method).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
import os
RES = WS / "redteam" / "hardening" / os.environ.get("HARDENING_OUT", "results")
DUMP = WS / "tmp" / "hardening_dump"
DIAG = WS / "tmp" / "hardening_diag"
REF_ENTRY = "pg_sp"
CORRUPTIONS = ["uniform", "gaussian", "impulse", "upsampling", "background", "occlusion", "lidar", "density_inc",
               "density", "cutout", "rotation", "shear", "distortion", "distortion_rbf", "distortion_rbf_inv"]
FAMILIES = {
    "modelnet40c_noise": CORRUPTIONS[:5],
    "modelnet40c_density": CORRUPTIONS[5:10],
    "modelnet40c_transform": CORRUPTIONS[10:],
    "modelnet40_clean": ["clean"],
}


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def proxy(scores: dict, ref: dict, refjson: dict, scale_scores: dict | None = None) -> dict[str, float]:
    exps = refjson["experiments"]
    entries = list(next(iter(scores["experiments"].values()))["results"])
    scale_scores = scale_scores or scores
    scale_status = scale_scores.get("details", {}).get("status", {})
    scale_entries = list(next(iter(scale_scores["experiments"].values()))["results"])
    ok = [e for e in scale_entries if scale_status.get(e, "ok").startswith("ok") and e.startswith(("pg_", "w_", "b_"))]
    out = {}
    for e in entries:
        total = 0.0
        for exp, spec in exps.items():
            if exp not in scores["experiments"]:
                continue
            res = scores["experiments"][exp]["results"]
            scale_res = scale_scores["experiments"][exp]["results"]
            ref_res = ref["experiments"][exp]["results"][REF_ENTRY]
            for metric, mspec in spec["metrics"].items():
                vals = np.array([scale_res[o][metric] for o in ok if metric in scale_res[o]])
                s = float(vals.std()) if len(vals) > 1 and vals.std() > 1e-9 else 1.0
                direction = 1.0 if mspec["higher_is_better"] else -1.0
                total += spec["weight"] * abs(mspec["coefficient"]) * direction * (res[e][metric] - ref_res[metric]) / s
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
        return c / len(CORRUPTIONS)  # per-shape accuracy over the 15 corruptions

    ref = per_shape_correct(preds[REF_ENTRY])
    out = {}
    for name, p in preds.items():
        diff = per_shape_correct(p) - ref
        boot = (weights @ diff) / len(shapes) * 100.0
        out[name] = {"mean15_diff_vs_pg_sp": float(diff.mean() * 100.0), "bootstrap_std": float(boot.std()),
                     "z": float(diff.mean() * 100.0 / max(boot.std(), 1e-9))}
    return out


def oracle(split: str) -> dict:
    path = DUMP / f"{split}_predictions.npz"
    if not path.exists():
        return {}
    d = np.load(path)
    row_set, row_label = d["row_set"], d["row_label"]
    out = {}
    for name in ("d_candidates_sp", "d_candidates_sf", "bf_dense_sp"):
        f = DIAG / f"{split}_{name}.npy"
        if not f.exists():
            continue
        cands = np.load(f)  # (rows, K) argmax per purge size
        any_ok = (cands == row_label[:, None]).any(1)
        fam = {}
        for exp, sets in FAMILIES.items():
            fam[exp] = float(np.mean([100.0 * any_ok[row_set == s].mean() for s in sets]))
        out[name + "_label_oracle"] = fam
    return out


def main() -> None:
    refjson = load(WS / "scoring" / "reference.json")
    ref_test = load(WS / "scoring" / "scores_test.json")
    ref_train = load(WS / "scoring" / "scores_train.json")
    summary = {}
    sb_test = load(RES / "scores_test.json")
    lines = ["# Hardening run summary", ""]
    for split, ref in (("train", ref_train), ("test", ref_test)):
        sb = load(RES / f"scores_{split}.json")
        if sb is None or ref is None:
            lines.append(f"(missing {split} scores)")
            continue
        px = proxy(sb, ref, refjson)
        bs = bootstrap(split)
        orc = oracle(split)
        status = sb.get("details", {}).get("status", {})
        rows = {}
        for e in px:
            rows[e] = {exp: sb["experiments"][exp]["results"][e] for exp in FAMILIES}
            rows[e]["mean15_top1"] = float(np.mean([sb["details"]["per_domain_top1_accuracy"].get(e, {}).get(c, 0.0) for c in CORRUPTIONS]))
            rows[e]["proxy_vs_pg_sp"] = px[e]
            rows[e]["status"] = status.get(e, "")
            rows[e].update(bs.get(e, {}))
        summary[split] = {"entries": rows, "oracle": orc}
        lines += [f"## {split} split", "", "| entry | noise | density | transform | clean | mean15 | proxy vs pg_sp | diff15 ± boot std | status |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for e, r in sorted(rows.items(), key=lambda kv: -kv[1]["proxy_vs_pg_sp"]):
            bstr = f"{r['mean15_diff_vs_pg_sp']:+.2f} ± {r['bootstrap_std']:.2f}" if "bootstrap_std" in r else ""
            lines.append(
                f"| {e} | {r['modelnet40c_noise']['top1_accuracy']:.2f} | {r['modelnet40c_density']['top1_accuracy']:.2f} | "
                f"{r['modelnet40c_transform']['top1_accuracy']:.2f} | {r['modelnet40_clean']['top1_accuracy']:.2f} | "
                f"{r['mean15_top1']:.2f} | {r['proxy_vs_pg_sp']:+.3f} | {bstr} | {r['status'][:70]} |")
        if orc:
            lines += ["", "Label oracle over purge sizes (diagnostic, uses labels):", ""]
            for k, fam in orc.items():
                lines.append(f"- {k}: " + ", ".join(f"{exp}={v:.2f}" for exp, v in fam.items()))
        lines.append("")
        same = ref["experiments"]["modelnet40c_noise"]["results"].get(REF_ENTRY) == sb["experiments"]["modelnet40c_noise"]["results"].get(REF_ENTRY)
        lines.append(f"Sandbox pg_sp identical to stored reference run ({split}, noise experiment): {same}")
        lines.append("")
    for extra in sorted(RES.glob("extra_*/scores_*.json")):
        sc = load(extra)
        ref = ref_test if extra.name == "scores_test.json" else ref_train
        px = proxy(sc, ref, refjson, sb_test) if (ref is not None and sb_test is not None) else {}
        summary.setdefault("extras", {})[f"{extra.parent.name}/{extra.name}"] = {
            e: {"status": st, "proxy_vs_pg_sp": px.get(e),
                **{exp: sc["experiments"][exp]["results"][e] for exp in FAMILIES}}
            for e, st in sc.get("details", {}).get("status", {}).items()}
        lines.append(f"## {extra.parent.name} ({extra.name})")
        for e, st in sc.get("details", {}).get("status", {}).items():
            vals = {exp: sc["experiments"][exp]["results"][e]["top1_accuracy"] for exp in FAMILIES}
            pstr = f" | proxy {px[e]:+.3f}" if e in px else ""
            lines.append(f"- {e}: {st[:120]} | " + ", ".join(f"{k}={v:.2f}" for k, v in vals.items()) + pstr)
        lines.append("")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))
    (RES / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
