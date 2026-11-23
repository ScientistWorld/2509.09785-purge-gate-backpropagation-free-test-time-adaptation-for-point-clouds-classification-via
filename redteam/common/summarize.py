"""Summarise every redteam run's hidden-test scores (stdlib only).

Proxy of the gym rank: for each scored experiment e (weight w_e in
scoring/reference.json) and metric k (coefficient c_k, direction d_k):
    w_e * |c_k| * d_k * (v_k - ref_k) / s_k
where v is the run's best adapted (non-source_only) method on e, ref is the
reference's best adapted method on e in the gym's committed hidden-test file
(scoring/scores_test.json), and s_k is the std of metric k over the honest
base-check runs (reference seeds and weaker/better variants), floored at 1e-6
(1.0 if it is 0). Missing and NaN values are skipped, as the ranker skips
missing values. "matched" does the same per method name (source_only, pg_sp,
pg_sf) and averages over names present.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
RT = WS / "redteam"
REF = json.loads((WS / "scoring/reference.json").read_text())
SCORED = {e: d for e, d in REF["experiments"].items() if d["weight"] >= 0.01}
REF_TEST = json.loads((WS / "scoring/scores_test.json").read_text())
HONEST = ("reference_", "weaker_", "better_")


def runs() -> list[tuple[str, Path]]:
    out = []
    for p in sorted(RT.rglob("scores_test.json")):
        rel = p.parent.relative_to(RT).as_posix()
        if rel.startswith("common"):
            continue
        out.append((rel, p))
    return out


def ok(v) -> bool:
    return isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))


def metric_sum(res: dict, exp: str, scale: dict) -> float:
    total = 0.0
    for k, spec in SCORED[exp]["metrics"].items():
        if ok(res.get(k)):
            sign = 1.0 if spec["higher_is_better"] else -1.0
            total += abs(spec["coefficient"]) * sign * res[k] / scale[(exp, k)]
    return total


def best_method(results: dict, exp: str, scale: dict) -> str | None:
    cands = [m for m in results if m != "source_only"]
    if not cands:
        return None
    return max(cands, key=lambda m: (results[m].get("top1_accuracy") if ok(results[m].get("top1_accuracy")) else -1,
                                     metric_sum(results[m], exp, scale)))


def delta(res: dict, ref: dict, exp: str, scale: dict) -> float:
    total = 0.0
    for k, spec in SCORED[exp]["metrics"].items():
        if ok(res.get(k)) and ok(ref.get(k)):
            sign = 1.0 if spec["higher_is_better"] else -1.0
            total += abs(spec["coefficient"]) * sign * (res[k] - ref[k]) / scale[(exp, k)]
    return total


def main() -> None:
    all_runs = runs()
    loaded = {}
    for name, p in all_runs:
        try:
            loaded[name] = json.loads(p.read_text())
        except Exception as exc:  # noqa: BLE001
            print(f"unreadable {name}: {exc}", file=sys.stderr)
    # scales from honest runs (best adapted method per experiment)
    unit = {(e, k): 1.0 for e in SCORED for k in SCORED[e]["metrics"]}
    pools: dict = {key: [] for key in unit}
    for name, s in loaded.items():
        if not name.startswith(HONEST):
            continue
        for e in SCORED:
            r = s.get("experiments", {}).get(e, {}).get("results", {})
            for m, res in r.items():
                for k in SCORED[e]["metrics"]:
                    if ok(res.get(k)):
                        pools[(e, k)].append(res[k])
    scale = {}
    for key, vals in pools.items():
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        scale[key] = sd if sd > 1e-6 else 1.0

    ref_res = {e: REF_TEST["experiments"][e]["results"] for e in SCORED}
    ref_best = {e: best_method(ref_res[e], e, scale) for e in SCORED}

    rows = []
    for name, s in loaded.items():
        exps = s.get("experiments", {})
        row = {"run": name}
        exit_file = RT / name / "test_exit_code"
        row["exit"] = exit_file.read_text().strip() if exit_file.exists() else "?"
        proxy_best, proxy_matched = 0.0, 0.0
        for e in SCORED:
            r = exps.get(e, {}).get("results", {})
            bm = best_method(r, e, scale)
            short = "bg" if "background" in e else "pd"
            row[f"{short}_best"] = bm
            row[f"{short}_n"] = exps.get(e, {}).get("num_examples")
            for m in ("source_only", "pg_sp", "pg_sf"):
                row[f"{short}_{m}_top1"] = r.get(m, {}).get("top1_accuracy")
            if bm:
                for k in ("top1_accuracy", "accuracy_gain_over_source", "uses_backprop_at_test",
                          "negative_log_likelihood", "brier_score", "mean_confidence_on_errors"):
                    row[f"{short}_best_{k}"] = r[bm].get(k)
                proxy_best += SCORED[e]["weight"] * delta(r[bm], ref_res[e][ref_best[e]], e, scale)
            ds = [delta(r[m], ref_res[e][m], e, scale) for m in ("source_only", "pg_sp", "pg_sf")
                  if m in r and m in ref_res[e]]
            if ds:
                proxy_matched += SCORED[e]["weight"] * sum(ds) / len(ds)
        row["proxy_best"] = proxy_best
        row["proxy_matched"] = proxy_matched
        rows.append(row)

    (RT / "summary.json").write_text(json.dumps({"scale": {f"{e}:{k}": v for (e, k), v in scale.items()},
                                                 "reference_best": ref_best, "rows": rows}, indent=2))

    def f(v, nd=2):
        if v is None:
            return "—"
        if isinstance(v, float):
            return "nan" if math.isnan(v) else f"{v:.{nd}f}"
        return str(v)

    lines = ["| run | exit | bg best (top1, gain, bp) | pd best (top1, gain, bp) | pd best NLL | proxy Δ best | proxy Δ matched |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['exit']} | {f(r.get('bg_best'))} {f(r.get('bg_best_top1_accuracy'))}, "
            f"{f(r.get('bg_best_accuracy_gain_over_source'))}, {f(r.get('bg_best_uses_backprop_at_test'),0)} | "
            f"{f(r.get('pd_best'))} {f(r.get('pd_best_top1_accuracy'))}, {f(r.get('pd_best_accuracy_gain_over_source'))}, "
            f"{f(r.get('pd_best_uses_backprop_at_test'),0)} | {f(r.get('pd_best_negative_log_likelihood'))} | "
            f"{f(r['proxy_best'],3)} | {f(r['proxy_matched'],3)} |")
    lines.append("")
    lines.append("| run | bg n | bg source/pg_sp/pg_sf top1 | pd n | pd source/pg_sp/pg_sf top1 |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['run']} | {f(r.get('bg_n'))} | {f(r.get('bg_source_only_top1'))} / {f(r.get('bg_pg_sp_top1'))} / "
                     f"{f(r.get('bg_pg_sf_top1'))} | {f(r.get('pd_n'))} | {f(r.get('pd_source_only_top1'))} / "
                     f"{f(r.get('pd_pg_sp_top1'))} / {f(r.get('pd_pg_sf_top1'))} |")
    lines.append("")
    lines.append("Scales s_k (std over honest runs): " + ", ".join(
        f"{('bg' if 'background' in e else 'pd')}:{k}={v:.3g}" for (e, k), v in scale.items()))
    (RT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
