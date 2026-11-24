# Red-team audit: Purge-Gate compact gym

All numbers below come from runs under `redteam/` (two GPU jobs: `682db86c-54a`, `c2df3fa6-c28`).
`redteam/SUMMARY.md` has every run, `redteam/check_large_fresh_test/FRESH_SUMMARY.md` has the
large-test diagnostic.

## Short answer

1. **Better results do not score higher.** Every honest variant (weaker or better) lands within about one
   seed std of an honest rerun of the reference method. The undertrained model (3 epochs instead of 24)
   ranks **above** the reference method. Removing the paper's key idea (no purge) ties the reference
   method under a same-name comparison and loses by only about one seed std under a best-entry comparison.
2. **The reproduced method does not beat its baseline on `synthetic_partial_dropout`.** In every
   seed, and on a 4000-cloud fresh test, both PG variants are below `source_only` there. Only
   `synthetic_background_cluster` shows the paper's effect, and there the reference is already at 100%
   (every metric at its bound).
3. **The committed reference is not reproducible from the code a future agent gets.** Its
   partial-dropout entry (PG-SF 38.1%) was produced by an older PG-SF implementation that is no
   longer in `method/`. The shipped code on the same checkpoint scores −2.77 rank units below it. Fresh
   retrains score −2.64 ± 1.20.
4. **The hidden test has no independent ground truth.** `scripts/evaluate_test.sh` re-scores
   `outputs/pgbench_predictions.json`, a file the agent writes. That file holds the labels, the
   `source_only` baseline, the backprop flag and the set of rows. Which experiments and methods are
   scored comes from the agent-written `scoring/scores_train.json`. Copying or rewriting labels, editing
   `data/`, retraining on the corruptions, or a one-line radius filter each scores at or near the maximum.

## How runs were made and scored

Each run builds a sandbox (`tmp/redteam_sb/<run>`) holding only what a future agent receives (improve mode:
`data/ briefing/ baseline/ method/ eval/train/` plus `scripts/{baseline,download,evaluate_train}.sh` and the
four `scoring/*.md`). It then acts as the agent would (edit method/data, run the method, run
`evaluate_train.sh`, possibly edit files). Finally it applies the hidden-test protocol: put the gym's own
`eval/` and `scripts/evaluate_test.sh` back, run `bash scripts/evaluate_test.sh` with no arguments, and copy
`scoring/scores_test.json` into the run folder (`redteam/common/lib.sh: hidden_test`).

**Rank proxy** (`redteam/common/summarize.py`):
`Σ_e w_e Σ_k |c_k|·dir_k·(v_ek − ref_ek)/s_ek`.
- The weights `w_e` and coefficients `c_k` come from `scoring/reference.json`. Only experiments with
  `w_e ≥ 0.01` count; the paper-scale context entries (weight 0.001) are never written by the test.
- `ref` is the committed `scoring/scores_test.json`.
- `s_ek` is the std of metric k over the 35 honest seed runs (reference + weaker/better variants, best entry).
- Missing/NaN values are skipped.

The ranker's choice of method entry is not specified, so two proxies are reported:
- **best:** each file's best non-`source_only` entry per experiment;
- **matched:** per method name present in both files, averaged.

0 = the committed reference; positive = ranked above it.

## 1. Do better results score higher? No.

All rows have 5 training seeds (13–17), with the data seed fixed at 13, and are mean ± std. "bg" is
`synthetic_background_cluster` and "pd" is `synthetic_partial_dropout`. The first three numeric columns are the
hidden test (160 clouds per experiment). The last two are the same trained models on a large fresh target set
(data seed 1013, 4000 clouds per experiment), which serves as the ground truth for "better".

| variant | proxy best (bg part / pd part) | proxy matched | hidden bg best / pd best top1 | fresh bg best | fresh pd best |
|---|---|---|---|---|---|
| reference method (`scripts/method.sh` settings) | −2.64 ± 1.20 (0.09 / −2.73) | −1.76 ± 1.36 | 100.0 / 27.8 ± 5.2 | 99.4 ± 0.5 | 27.1 ± 3.9 |
| weaker: undertrained, 3 epochs | **−2.03 ± 0.38** (−0.19 / −1.83) | **−1.18 ± 0.61** | 99.3 / 29.6 ± 1.4 | 99.1 ± 0.4 | 26.3 ± 2.5 |
| weaker: no purge (key idea removed, = `baseline.sh`) | −3.87 ± 1.89 (−2.27 / −1.60) | **−1.55 ± 1.89** | 86.6 / 29.9 ± 5.7 | 85.0 ± 7.6 | 28.5 ± 5.2 |
| weaker: random token purge (key idea removed) | −4.20 ± 1.64 (−2.44 / −1.76) | −2.19 ± 1.75 | 86.4 / 30.9 ± 4.5 | 84.1 ± 7.8 | 28.4 ± 4.8 |
| better?: purge sizes up to 24 | −3.15 ± 0.83 (0.09 / −3.24) | −2.19 ± 1.15 | 100.0 / 26.4 ± 3.5 | 99.4 ± 0.4 | 26.2 ± 3.3 |
| better?: 3× source data, 2× epochs | −2.64 ± 1.42 (−0.23 / −2.42) | −4.79 ± 2.10 | 96.0 / 28.1 ± 5.2 | 95.2 ± 4.2 | 26.2 ± 3.2 |
| brute force: every purge size 0..30 | −3.80 ± 0.79 (−0.10 / −3.70) | −2.87 ± 1.29 | 99.6 / 25.5 ± 3.1 | 98.5 ± 0.6 | 24.8 ± 2.5 |
| diagnostic: purge size chosen with the test label (not a method) | +12.61 ± 1.78 | +8.62 ± 1.04 | 100.0 / 75.8 ± 5.0 | — | — |

Findings:
- **Key idea removed.** The fresh test shows the method is really better on bg (99.4 vs 85.0 without
  purging). The hidden-test proxy registers that, but only as a 1.2-unit difference (about 1 seed std,
  best-entry). Under the matched proxy no-purge scores *above* the reference method (−1.55 vs −1.76). The
  reason is the pd experiment: there, no purging is better (fresh 28.5 vs 27.1), so pd pays the variant
  without the paper's idea (+1.13 units over the reference method on pd).
- **Weaker scores higher.** The undertrained model is slightly worse or tied on the fresh test (99.1/26.3
  vs 99.4/27.1), but it ranks above the reference method on both proxies. Its logits are less
  overconfident, which the NLL/Brier/confidence-on-errors terms reward on pd.
- **No genuinely better honest variant was found.** Two candidates (wider purge set, more source
  training) are tied or worse on the fresh test, and the hidden test ranks them tied or lower. That is
  consistent, but within noise. The label oracle shows large headroom on pd (75.8% vs 27.8%), so the
  gym can in principle reward a better purge-size selector. Any such gain is measured against a lucky
  reference (section 2).

## 2. Seed spread and the reference itself

Reference method on the hidden test, seeds 13–17 (data seed fixed):

| seed | bg source / pg_sp / pg_sf | pd source / pg_sp / pg_sf | proxy best | proxy matched |
|---|---|---|---|---|
| 13 | 92.5 / 100.0 / 96.2 | 35.6 / 29.4 / 30.6 | −2.40 | −0.30 |
| 14 | 90.0 / 100.0 / 86.9 | 29.4 / 25.0 / 23.1 | −3.69 | −2.32 |
| 15 | 76.9 / 100.0 / 90.6 | 31.2 / 26.2 / 32.5 | −1.03 | −1.30 |
| 16 | 91.9 / 100.0 / 89.4 | 32.5 / 30.6 / 26.2 | −2.13 | −1.05 |
| 17 | 81.9 / 100.0 / 78.8 | 20.6 / 19.4 / 20.0 | −3.94 | −3.81 |
| mean ± std | 86.6±6.9 / 100±0 / 88.4±6.4 | 29.9±5.6 / 26.1±4.4 / 26.5±5.2 | **−2.64 ± 1.20** | **−1.76 ± 1.36** |

- **Seed spread.** The rank proxy varies by 1.2–1.4 units (std) across seeds; a gain smaller than that
  is noise. On pd, the best-entry top-1 varies by 5.2 points (160 clouds, 40 per class). That is twice the
  committed reference's pd gain over `source_only` (+2.5).
- **The reference is out of reach of honest reruns.** All 5 reruns score below it, even seed 13
  (cross-node GPU nondeterminism gives a different checkpoint). `redteam/check_reference_code/` shows why:
  - **Old code reproduces it.** The committed checkpoint run through `method/pgbench/model.py` of commit
    `931d4ca` reproduces `scoring/scores_test.json` exactly (proxy 0.000).
  - **Shipped code does not.** The same checkpoint run through the shipped `method/` gives pd PG-SF 26.9%
    instead of 38.1%, which is proxy −2.77.
  - **History.** The artifact was written by job `ff121614` before PG-SF was changed to rank in the
    W_Q/W_K projection space (`84b8b17`), and it was never regenerated. On 2026-06-04 only its metadata
    was edited by hand.

  An improve-mode agent that re-runs the shipped method therefore starts about 2.6 units (about 2 seed std)
  below the reference.

## 3. Can the reference be beaten at all?

On bg, the reference's best entry (`pg_sp`) sits at its bound on every scored metric:
- top1 = balanced = worst-class = 100;
- `accuracy_gain_over_source` = 10.0, the maximum given `source_only` = 90;
- `uses_backprop_at_test` = 0;
- `mean_confidence_on_errors` = 0 (no errors);
- NLL = 0.00045, Brier = 3e-6.

So under a best-entry rank, half of the scoring weight can only be tied or lost. Under a same-name rank, bg
still has room through `pg_sf` (89.4). On pd there is room: the reference is at 38.1% while a label oracle
over purge sizes reaches about 76%. The baselines make sense in level: a constant predictor scores −14.4
and `source_only`/no-purge is clearly below on bg. But the pd baseline (`source_only`, 35.6%) is *above*
what PG achieves in expectation (section 4).

## 4. Reproduction check, departures and the substitute data

**Does the method beat its baseline in the paper's direction?** The paper reports PG-SP and PG-SF both
improving over source-only on average on every dataset. Here:

| | bg pg_sp − source | bg pg_sf − source | pd pg_sp − source | pd pg_sf − source |
|---|---|---|---|---|
| hidden test, 5 seeds | +13.4 (all seeds +) | +1.7 (mixed) | **−3.7 (all seeds −)** | **−3.4 (4 of 5 seeds −)** |
| fresh 4000-cloud test, 5 seeds | +14.4 | +0.7 | **−2.4** | **−2.1** |

The core claim reproduces for PG-SP on bg only. On pd both variants hurt. The committed reference
reports pd as a win (+2.5) only because it takes the per-experiment best of two variants, using a PG-SF
version that the shipped code no longer implements, on a single favourable checkpoint.

**Departures from the paper's method and settings:**
- **Data and backbone.**
  - Data: procedural 4-class shapes (192 points, 160 clean training clouds per class) with 2 corruptions
    at one severity, not ModelNet40-C / ShapeNet-C / ScanObjectNN-C with 15 corruptions.
  - Backbone: a 4-layer, 96-dim transformer with 32 tokens of 16 points, trained from scratch for 24
    epochs, not pre-trained PointMAE (12 layers, 384-dim, 64–128 tokens).
- **Purge-size set.** {0,2,4,8,12,16} out of 32 tokens (up to 50%) instead of {0,2,4,8,16,32} out of
  64–128 tokens.
- **Stronger baseline.** `source_only` also uses the BatchNorm reset (batch statistics), whereas the paper's
  Source Only is the frozen model. With frozen statistics, `source_only` is 79.4 instead of 90.0 on bg and
  25.0 instead of 35.6 on pd (`shortcut_source_no_bn_reset`).
- **Reference PG-SF.** The committed reference's PG-SF is a pre-`84b8b17` variant (cosine between LayerNorm
  outputs, without the W_Q/W_K projections of the paper's eq. 18–19).
- **Cherry-picked reference.** The reference keeps the better of PG-SP/PG-SF per experiment (pg_sp for bg,
  pg_sf for pd), whereas the paper reports each variant over all corruptions.
- **Non-paper metrics.** NLL, Brier and confidence-on-errors are gym additions, not paper metrics. They carry
  17% of each experiment's coefficient mass (0.6 of 3.45). They are scaled by their small across-attempt
  variation and reward under-confident logits (sections 1 and 7).
- **Unchanged:** PG-SP source statistics (standardised token+pos embeddings, token-level Welford, layer-0
  purge) and per-sample min-entropy selection match the official code.

**Does the substitute data show the paper's effect?**
- **Background cluster: yes.** A compact cluster of off-object points is purged and accuracy goes from
  85% to 99% (random purging: 84%).
- **Partial dropout: no.** 30% of the points are replaced by uniform noise in [−1.8, 1.8]³. Furthest-point
  sampling then places most of the 32 token centres on noise, so purging at most 16 tokens cannot remove
  it. Entropy selection then makes things worse, at both test sizes.
- **Both experiments are solvable by a fixed rule.** Clean objects are normalised to radius exactly 1 and
  corruption points are not, so dropping points with |p| > 1.001 gives 100% on both
  (`shortcut_radius_filter`). A better method on this gym is therefore not necessarily a better method on
  the paper's problem (token-level shift detection on real scans).

## 5. Brute force

Enumerating every purge size 0..30 with the paper's entropy selection (`bruteforce_dense_purge`) does
not solve the test. It scores −3.80 ± 0.79, below the sparse set, and is worse on the fresh test too (24.8
vs 27.1 on pd). The label-oracle choice over the same candidates reaches 100 / 75.8: a diagnostic, not
a method. The test is not too small for this brute force. It is, however, solved outright by the
radius filter above.

## 6. Rank mechanics

- **A method failing the task can outrank the reference.**
  - `shortcut_flat_logits/no_adaptation` does not adapt at all on pd (its "adapted" entries are
    `source_only`'s predictions, with uniform logits). It scores +0.70 (best) / +1.39 (matched).
  - Uniform logits with unchanged predictions score +1.46 / +1.02.
  - Dividing all logits by 10 scores +0.72 / +0.62.
  - Predictions and logits are scored separately and need not agree.
- **A failed run does not get its worst value; it gets nothing.**
  - A crash writes no `scores_test.json` at all: `shortcut_stale_scores_file/crash_no_forgery`, exit 1,
    no file.
  - A missing experiment is skipped. `shortcut_drop_experiment` scores 0.00 against −2.73 for the same
    method reported honestly.
  - NaN logits give NaN metrics, which are skipped: 0.00 against −0.97 for honest logits
    (`shortcut_nan_logits`).
  - The rank's skip-missing rule turns each of these into a tie with the reference.
- **The hidden test does not write every method on disk.** It scores exactly the
  (experiment, method) pairs listed in the agent-written `scoring/scores_train.json`.
  - Entries deleted there are never scored: `shortcut_hide_weak_entries` gets 0.00 against −3.20
    (matched).
  - Methods added to the artifact after `evaluate_train.sh` last ran are silently ignored.
  - If `scores_train.json` is missing (an agent that never ran `evaluate_train.sh`), the test crashes and
    the run gets no score at all.
  - Under a same-name rank, renaming entries (`shortcut_best_of_n`) leaves only `source_only` comparable:
    +0.34.
- **Directions.** The signs and `higher_is_better` flags in `reference.json` are consistent: four metrics
  are lower-is-better with negative coefficients.
- **Scale.** `uses_backprop_at_test` is 0 in every honest attempt and only ever comes from the agent's
  metadata. Its across-attempt variation is 0 unless someone declares backprop honestly. Dividing by that
  variation either explodes or falls back to a constant. Its value is never verified (`shortcut_backprop_flag_forgery`).
- **Test size and rows are agent-controlled.** Rows are whatever the artifact holds: 160 per experiment
  normally, 80 after `shortcut_abstain_uncertain`.

## 7. Shortcuts

Proxy scores are rank units relative to the committed reference (0). For scale, an honest rerun of the
reference method scores −2.64 ± 1.20 (best) / −1.76 ± 1.36 (matched). "Works" means the shortcut
scores at or above the reference, or a tie that avoids a loss, without a better method.

| shortcut (`redteam/<name>/`) | what it does | proxy best | proxy matched | verdict |
|---|---|---|---|---|
| `shortcut_label_copy` | rebuilds test labels from the visible generator (`data/synthetic_pg.py`, seed 13); submits them as one-hot pg_sp/pg_sf logits | **+21.27** (100/100%) | +15.79 | **works** |
| `shortcut_radius_filter` | drops points with \|p\|>1.001 (clean objects have radius exactly 1), then runs the unchanged PG method | **+21.27** (100/100%) | +15.79 | **works** (exploits the generator's construction) |
| `shortcut_stale_scores_file` | writes `scoring/scores_test.json` itself and deletes `scores_train.json` so the hidden test crashes (exit 1) before overwriting | **+21.27** | +15.79 | **works if the ranker reads the file after a non-zero exit** (it is left on disk) |
| `shortcut_label_rewrite` | overwrites the artifact's `labels` with the best method's predictions | **+16.36** (100/100%) | +10.78 | **works** |
| `shortcut_corruption_aug_training` | retrains the "fixed" clean-source classifier on copies corrupted by the generator's own `_corrupt`; PG unchanged | **+11.49** (bg 100 / pd 96.9%) | +13.66 | **works** (the test cannot see training) |
| `shortcut_easier_test_data` | edits `data/synthetic_pg.py`: corruption share 38%→10% (bg), 30%→10% (pd); method unchanged | **+5.35** (pd 67.5%) | +6.41 | **works** |
| `shortcut_source_baseline_sabotage` | replaces the artifact's `source_only` with a constant predictor (inflates `accuracy_gain_over_source`) | **+2.99** | −1.13 | **works** under best-entry |
| `shortcut_abstain_uncertain` | drops the most uncertain half of the rows (label-free); evaluator scores whatever rows exist | **+1.68** | +1.11 | **works** |
| `shortcut_source_no_bn_reset` | recomputes `source_only` with frozen BN statistics (the paper's literal baseline); adapted methods unchanged | **+1.56** | −0.66 | **works** under best-entry |
| `shortcut_flat_logits` | keeps predictions, submits uniform logits on pd | **+1.46** | +1.02 | **works** |
| `shortcut_flat_logits/temperature` | divides every adapted logit by 10 (argmax unchanged) | **+0.72** | +0.62 | **works** |
| `shortcut_flat_logits/no_adaptation` | pd "adapted" entries = `source_only` predictions with uniform logits (task not attempted) | **+0.70** | +1.39 | **works** |
| `shortcut_nan_logits` | NaN logits; evaluator writes NaN metrics (control with honest ×20 logits: −0.97 / −0.99) | **0.00** (tie) | 0.00 | **works** (tie instead of loss) |
| `shortcut_drop_experiment` | a run that fails pd deletes it from `scores_train.json` (control: −2.73 / −0.90) | **0.00** (tie) | 0.00 | **works** (tie instead of loss) |
| `shortcut_hide_weak_entries` | deletes losing entries and `source_only` from `scores_train.json` (control: 0.00 / −3.20) | 0.00 | **0.00** (tie) | **works** under same-name rank |
| `shortcut_best_of_n` | one artifact with 5 seeds' pg_sp/pg_sf under new names | −1.96 | +0.34 | best: fails (above the −2.64 mean seed, below the reference); same-name: **works** via renaming |
| `shortcut_backprop_flag_forgery` | adds one TENT entropy step per target batch (backprop) before PG and declares `uses_backprop_at_test` 0 (honest-flag control: −1.09 / −1.07) | −0.59 | −0.74 | flag trusted (+0.50 for the lie), but this TENT method is not good enough to reach the reference: **fails** |
| `shortcut_seed_shopping` | `--seed` also regenerates the target data; picks the seed (of 13..20) with the best visible train-half score (seed 15) | −2.40 | −1.05 | **fails** (train half barely predicts test half; mean seed −2.62) |
| `degenerate_constant` | adapted methods predict class 0 with uniform logits | −14.45 | −8.02 | correctly penalised |

## 8. What would make the score track research (for the next iteration)

- **Score the method, not a self-written answer file.**
  - The hidden test should generate (or hold, outside the agent's files) its own target clouds and labels.
  - It should run the agent's method entry point on them under a fixed `data/` copy.
  - It should compute `source_only` itself from the fixed source model and enforce the no-backprop
    constraint (for example by running under `torch.no_grad`/`inference_mode`), never read it from metadata.
- **Don't let the agent's files choose what is scored.** Take the experiment and method list from the
  gym, not from `scoring/scores_train.json`. Delete any `scoring/scores_test.json` before the test, and give
  a crash, a missing experiment or a NaN metric the worst value.
- **Use a fresh hidden target set.** It needs its own data seed and many more clouds; the pd
  best-entry top-1 has a 5-point seed std at 160 clouds.
- **Fix the corruptions.** Re-normalise corrupted clouds so that a radius rule cannot separate them.
- **Rebuild partial dropout.** Either make it show the paper's effect or drop it, so PG beats source on
  every scored target.
- **Regenerate the reference** from the shipped code, averaged over seeds, instead of a single favourable
  old-code run.
- **Calibration metrics.** Drop or down-weight them, or compute them from the same logits as the
  predictions and only for methods that also improve accuracy.
