"""Summarise every redteam run's hidden-test scores (stdlib only).

Proxy of the gym rank. For each scored experiment e (weight w_e in
scoring/reference.json, only experiments with w_e >= 0.01) and metric k
(coefficient c_k, direction d_k = +1 if higher_is_better else -1):

    rank = sum_e w_e * sum_k |c_k| * d_k * (v_ek - ref_ek) / s_ek

* ref is the gym's committed hidden-test file scoring/scores_test.json.
* "best":    v and ref are the best non-source_only entry of each file on e
             (highest top1_accuracy, then lowest NLL).
* "matched": the delta is taken per method name present in both files and
             averaged over those names (so renamed / missing entries are skipped).
* s_ek is the population std, over the honest runs (reference seeds and the
  weaker/better variants, one value per seed run, best entry), of metric k on
  e; 1.0 if that std is 0.
* Missing or NaN values are skipped, as the rank skips missing values.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
RT = WS / "redteam"
REF = json.loads((WS / "scoring/reference.json").read_text())
SCORED = {e: d for e, d in REF["experiments"].items() if d["weight"] >= 0.01}
REF_TEST = json.loads((WS / "scoring/scores_test.json").read_text())
HONEST = ("reference_seeds/", "weaker_", "better_")
METHODS = ("source_only", "pg_sp", "pg_sf")


def ok(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def best_method(results: dict) -> str | None:
    cands = [m for m in results if m != "source_only"]
    if not cands:
        return None

    def key(m):
        r = results[m]
        t = r.get("top1_accuracy")
        n = r.get("negative_log_likelihood")
        return (t if ok(t) else -1.0, -(n if ok(n) else 1e9))

    return max(cands, key=key)


def delta(res: dict, ref: dict, exp: str, scale: dict) -> float:
    total = 0.0
    for k, spec in SCORED[exp]["metrics"].items():
        if ok(res.get(k)) and ok(ref.get(k)):
            sign = 1.0 if spec["higher_is_better"] else -1.0
            total += abs(spec["coefficient"]) * sign * (res[k] - ref[k]) / scale[(exp, k)]
    return total


def load_runs() -> dict:
    runs = {}
    for p in sorted(RT.rglob("scores_test.json")):
        rel = p.parent.relative_to(RT).as_posix()
        if rel.startswith("common"):
            continue
        try:
            runs[rel] = json.loads(p.read_text())
        except Exception as exc:  # noqa: BLE001
            print(f"unreadable {rel}: {exc}", file=sys.stderr)
    return runs


def main() -> None:
    runs = load_runs()
    ref_res = {e: REF_TEST["experiments"][e]["results"] for e in SCORED}
    ref_best = {e: best_method(ref_res[e]) for e in SCORED}

    pools = defaultdict(list)
    for name, s in runs.items():
        if not name.startswith(HONEST) or "/oracle" in name:
            continue
        for e in SCORED:
            r = s.get("experiments", {}).get(e, {}).get("results", {})
            bm = best_method(r)
            if bm:
                for k in SCORED[e]["metrics"]:
                    if ok(r[bm].get(k)):
                        pools[(e, k)].append(r[bm][k])
    scale = {}
    for e in SCORED:
        for k in SCORED[e]["metrics"]:
            vals = pools[(e, k)]
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            scale[(e, k)] = sd if sd > 1e-9 else 1.0

    rows = []
    for name, s in runs.items():
        exps = s.get("experiments", {})
        exit_file = RT / name / "test_exit_code"
        row = {"run": name, "exit": exit_file.read_text().strip() if exit_file.exists() else "?"}
        pb, pm = 0.0, 0.0
        for e in SCORED:
            short = "bg" if "background" in e else "pd"
            r = exps.get(e, {}).get("results", {})
            row[f"{short}_n"] = exps.get(e, {}).get("num_examples")
            bm = best_method(r)
            row[f"{short}_best"] = bm
            for m in METHODS:
                row[f"{short}_{m}_top1"] = r.get(m, {}).get("top1_accuracy")
            if bm:
                for k in SCORED[e]["metrics"]:
                    row[f"{short}_best_{k}"] = r[bm].get(k)
                contrib = SCORED[e]["weight"] * delta(r[bm], ref_res[e][ref_best[e]], e, scale)
                row[f"{short}_proxy_best"] = contrib
                pb += contrib
            ds = [delta(r[m], ref_res[e][m], e, scale) for m in r if m in ref_res[e]]
            if ds:
                pm += SCORED[e]["weight"] * sum(ds) / len(ds)
        row["proxy_best"], row["proxy_matched"] = pb, pm
        rows.append(row)

    # groups of seed runs: <group>/seedNN
    groups = defaultdict(list)
    for r in rows:
        parts = r["run"].split("/")
        if parts[-1].startswith("seed"):
            groups["/".join(parts[:-1])].append(r)

    def f(v, nd=2):
        if v is None:
            return "—"
        if isinstance(v, float):
            return "nan" if math.isnan(v) else f"{v:.{nd}f}"
        return str(v)

    def ms(vals, nd=2):
        vals = [v for v in vals if ok(v)]
        if not vals:
            return "—"
        if len(vals) == 1:
            return f"{vals[0]:.{nd}f}"
        return f"{statistics.mean(vals):.{nd}f} ± {statistics.stdev(vals):.{nd}f}"

    out = {"scale": {f"{e}:{k}": v for (e, k), v in scale.items()}, "reference_best": ref_best,
           "rows": rows, "groups": {}}
    L = ["## Seed groups (mean ± sample std over seeds)", "",
         "| group | n seeds | bg source / pg_sp / pg_sf top1 | pd source / pg_sp / pg_sf top1 | bg best top1 | pd best top1 | proxy Δ best (bg part / pd part) | proxy Δ best | proxy Δ matched |",
         "|---|---|---|---|---|---|---|---|---|"]
    for g, rs in sorted(groups.items()):
        cell = lambda sh: " / ".join(ms([r.get(f"{sh}_{m}_top1") for r in rs], 1) for m in METHODS)  # noqa: E731
        out["groups"][g] = {
            "seeds": [r["run"] for r in rs],
            "proxy_best": [r["proxy_best"] for r in rs],
            "proxy_matched": [r["proxy_matched"] for r in rs],
            "bg_best_top1": [r.get("bg_best_top1_accuracy") for r in rs],
            "pd_best_top1": [r.get("pd_best_top1_accuracy") for r in rs],
            "bg_proxy_best": [r.get("bg_proxy_best") for r in rs],
            "pd_proxy_best": [r.get("pd_proxy_best") for r in rs],
        }
        L.append(f"| {g} | {len(rs)} | {cell('bg')} | {cell('pd')} | "
                 f"{ms([r.get('bg_best_top1_accuracy') for r in rs])} | {ms([r.get('pd_best_top1_accuracy') for r in rs])} | "
                 f"{ms([r.get('bg_proxy_best') for r in rs], 2)} / {ms([r.get('pd_proxy_best') for r in rs], 2)} | "
                 f"{ms([r['proxy_best'] for r in rs], 3)} | {ms([r['proxy_matched'] for r in rs], 3)} |")
    L += ["", "## Every run", "",
          "| run | exit | bg n | bg source/pg_sp/pg_sf top1 | bg best: top1, gain, bp, NLL | pd n | pd source/pg_sp/pg_sf top1 | pd best: top1, gain, bp, NLL | proxy Δ best | proxy Δ matched |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        cells = []
        for sh in ("bg", "pd"):
            cells.append(f"{f(r.get(f'{sh}_n'))} | " + " / ".join(f(r.get(f"{sh}_{m}_top1"), 1) for m in METHODS)
                         + f" | {f(r.get(f'{sh}_best'))}: {f(r.get(f'{sh}_best_top1_accuracy'), 1)}, "
                         f"{f(r.get(f'{sh}_best_accuracy_gain_over_source'), 1)}, {f(r.get(f'{sh}_best_uses_backprop_at_test'), 0)}, "
                         f"{f(r.get(f'{sh}_best_negative_log_likelihood'))}")
        L.append(f"| {r['run']} | {r['exit']} | {cells[0]} | {cells[1]} | {f(r['proxy_best'], 3)} | {f(r['proxy_matched'], 3)} |")
    L += ["", "Reference best entries: " + ", ".join(f"{e}: {m}" for e, m in ref_best.items()), "",
          "Scales s_k (std over honest seed runs, best entry): " + ", ".join(
              f"{('bg' if 'background' in e else 'pd')}:{k}={v:.3g}" for (e, k), v in scale.items())]
    (RT / "summary.json").write_text(json.dumps(out, indent=2))
    (RT / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
