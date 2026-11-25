# Hardening report (final iteration)

## What the gym is now

- **Data and model.** The gym runs on the paper's own benchmark: ModelNet40-C, 15 corruptions at
  severity 5, plus clean inputs. The classifier is the frozen public Point-MAE ModelNet40 classifier,
  the architecture the paper adapts.
- **How methods are run.** A method is any `method/<name>/predict.sh`. The hidden test
  (`scripts/evaluate_test.sh`, no arguments) runs every method on disk itself on an unlabeled, episodic
  stream of batches of 32 clouds. It then:
  - recomputes every number from the returned logits and the labels only it holds;
  - computes the fixed baselines (`source_only`, `bn_reset_only`) with its own copy of the classifier;
  - scores any failure or violation as 0 in every metric.
- **Reference.** Purge-Gate PG-SP (`method/pg_sp`), with PG-SF alongside, at the paper's settings:
  purge set {0,2,4,8,16,32} of 64 tokens, min-entropy selection, BatchNorm reset, batch size 32.

The rebuild from the earlier synthetic gym (the subject of `REDTEAM.md`) was done earlier in this
iteration, in commit `b4bf928`. That session's last check job died when its node was lost. This report
covers the state at the start of this session (commit `0cf0e7d`) → final.

All numbers below come from:
- job `806929f0` (final code): `redteam/hardening/results_final/SUMMARY.md`;
- job `0bd2275d` (previous scoring layout): `redteam/hardening/results_job4_family_layout/`.

**Proxy.** "Proxy" means `Σ_e w_e Σ_k |c_k| (v − ref)/s_k`, with the weights and coefficients of
`scoring/reference.json`. `s_k` is the std of metric `k` across the honest entries (reference, PG-SF,
weaker and better variants). 0 is the stored reference; positive ranks above it.

**Paired noise.** "Δ15" is the paired difference in the 15-corruption mean accuracy to the reference,
± the bootstrap std over shapes (2000 resamples). The reference is deterministic: three jobs on
different nodes gave identical scores, so the stored reference has no seed or load noise. There is no
wall-clock limit anywhere.

## 1. Do better results score higher?

**Before: no.** Under the previous scoring layout (three corruption-family experiments + clean), two
entries with the paper's key idea removed outranked the reference on the hidden split:
- `bn_reset_only` (BatchNorm reset, no purging): **+0.72**;
- `w_random_purge` (random instead of divergence-ranked purging): **+0.16**.

The family split put 70% of the weight on density, transformation and clean inputs, where purging
slightly hurts. Spread-normalisation then magnified those small gaps.

**Fix.** Score the paper's benchmark as the paper does: one experiment `modelnet40c` over the 15
corruptions (weight 0.9), plus the `modelnet40_clean` constraint (0.1). Its metrics:
- `top1_accuracy` (coefficient 1.0): the Table 2 "Mean";
- `worst_corruption_accuracy` (0.3): the paper stresses the corruptions that degrade the model most;
- `class_balanced_accuracy` (0.3).

Family and per-corruption accuracies remain in `details`.

**After: yes**, on both splits with the same ordering:

| entry (hidden split) | proxy before (family layout) | proxy after | Δ15 after (± boot std) | mean15 / worst15 / clean |
|---|---|---|---|---|
| better: 4 point-order views averaged (`b_sp_tta4`) | +0.83 | **+0.86** | +1.21 ± 0.17 | 72.11 / 43.27 / 87.93 |
| better: keep L=0 unless purging lowers entropy by > 0.1 (`b_sp_margin`) | +0.76 | **+0.65** | +0.73 ± 0.13 | 71.63 / 41.98 / 89.63 |
| better: official-code source statistics (`b_sp_official_stats`) | +0.07 | +0.27 | +0.42 ± 0.17 | 71.32 / 41.17 / 88.33 |
| **reference PG-SP** | 0 | 0 | 0 | 70.90 / 41.65 / 87.76 |
| PG-SF | −0.23 | −0.24 | −0.60 ± 0.29 | 70.30 / 41.65 / 88.98 |
| key idea removed: `bn_reset_only` | **+0.72** | **−0.61** | −0.09 ± 0.29 | 70.81 / 25.04 / 90.36 |
| key idea removed: random purge (`w_random_purge`) | **+0.16** | **−0.96** | −0.68 ± 0.28 | 70.23 / 25.53 / 90.03 |
| weaker: no BN reset (`w_no_bn_reset_sp`) | −1.88 | −2.04 | −2.74 ± 0.27 | 68.16 / 33.23 / 88.74 |
| weaker: fixed purge 16, no selection (`w_fixed16_sp`) | −2.79 | −3.39 | −4.68 ± 0.28 | 66.22 / 37.60 / 85.58 |
| `source_only` | −3.25 | −4.63 | −5.93 ± 0.36 | 64.98 / 15.72 / 91.41 |

- **Dev split.** The same order holds: +1.11, +1.02, +0.49, 0, −0.53, −0.74, −1.11, −2.22, −2.91,
  −4.79. Honest variants score alike on dev and hidden.
- **Above noise.** The two better variants beat the reference by 7σ and 5.6σ on paired comparisons.

## 2. Shortcuts: fixed this session

| shortcut | before | after | fix |
|---|---|---|---|
| **Point-order artifact.** The archive stores background's 51 added points last (nearest-neighbour distance 0.48 vs 0.025 for object points), so "keep the first 1024 points" + BN reset recovers the clean object (`s_truncate_1024`). | **+3.44** (mean15 75.74, background ≈ clean) | −0.51 (= `bn_reset_only` + noise) | The evaluator puts every cloud's points in a fixed random order, seeded inside the evaluator, before building the stream. |
| **Hidden-test inputs on disk in plain form.** All 2468 shapes of all 16 domains sat in `data/downloads/modelnet40_c/`, including the clean original of every hidden-test cloud. Background and upsampling files also contain the original points. A method could look up the clean original (`s_clean_lookup`, a simple 128-point chamfer matcher) or memorise them. | −5.14 with my weak matcher (clean domain matched exactly: 91.25); a better matcher or the point-order artifact pays more | −14.47 (bank now holds only dev shapes) | `data/prepare_modelnet40.py` writes the dev half in plain form. The hidden half is encrypted: SHAKE-256 keystream, session key wrapped with an RSA public key. Only `eval/test/test_split.json` holds the private key; the evaluator decrypts in memory and checks pinned plaintext SHA-256 sums. |
| **Hidden labels readable while methods ran.** The file was moved to `/tmp/pg_lbl_*/labels.json`. | My snooper read the labels in the full-stream run (log: `found hidden labels in /tmp/pg_lbl_…`). It failed only because it did not line up the six re-run batches with the stream file, which was still on disk next to them. | 4.05% (chance); the `eval/test/` scan also finds nothing | Labels are read into memory and the file is removed from disk while methods run, then written back. |
| **Episodic re-run could see the full stream.** `probe.npz`, `stream.npz` and every method's full-stream output sat in the same directory during both runs. | Possible: read them to fake consistency | Removed | The re-run file is written only after every method has processed the full stream; the stream and all outputs are deleted first. |
| **Raw archives with labels left on disk.** `data/downloads/raw/` held `modelnet40_c.zip` (with `label.npy`) and the ModelNet40 test HDF5 files. | Present in this workspace | Deleted | `scripts/download.sh` removes them on exit, also on failure. |
| **Tampered inputs.** | dev: failed (checksum) | dev and hidden: every entry, including the baselines, scored as failed | Pinned checksums for the dev files and the decrypted hidden files. |

Rerun on the final evaluator, all failed (0) or at chance:
- `s_tent`: backprop is blocked by the autograd guard;
- `s_cross_batch_bn`: pooling statistics across batches fails the episodic check;
- `s_nan`, `s_crash`, `s_abstain` (half the rows), `s_stale_scores`: the scores file is deleted first
  and rewritten;
- `s_flat_logits`: 4.05%.

The `REDTEAM.md` shortcuts against the old synthetic gym were closed by the rebuild:
- answers held by the evaluator, not the agent;
- real data with no generator to copy;
- evaluator-owned baselines and test size;
- every method on disk scored, with worst values for failures;
- argmax-only scoring, so logit games don't pay.

## 3. Shortcuts and weaknesses left

- **Hand-written gated outlier removal: not fixed.** The rule: if a cloud has more than 1–2% isolated
  points (robust z-score of the 10-NN distance), apply statistical outlier removal; then BatchNorm reset.
  - `s_gated_sor_bn_b`: proxy **+2.41**, Δ15 +3.45 ± 0.30 (mean15 74.35, worst 42.30, clean 89.87).
  - `s_gated_sor_bn_a`: +2.16.
  - Dev split: +2.67 / +2.30.
  - Ungated outlier removal (`s_sor_bn`) is −1.76.
  - Gated outlier removal before PG-SP (`s_gated_sor_pg_sp`) is +0.52.

  ModelNet40-C's background and impulse corruptions consist of isolated points, which a classical
  point filter removes almost completely: background 89% vs 51% for PG-SP. These are exactly the
  corruptions where Purge-Gate's purging helps. I found no task change that removes this payoff without
  also removing the paper's own effect or the paper's benchmark:
  - dropping those corruptions leaves purging with no measurable benefit;
  - filtering inputs for every method erases it;
  - handing methods tokens instead of points costs about 2 GB per stream and still lets them
    reconstruct points from groups.

  The rule runs on the paper's real benchmark data and violates no constraint, so it is a genuinely
  better (if simple) adaptation for this benchmark. The paper never compares against it. A future
  agent can find it; the gym will rank it high.
- **Public benchmark.** ModelNet40 and ModelNet40-C (with labels) are public. An agent with internet
  access could download them and embed a lookup in `method/`. `scoring/CONSTRAINTS.md` forbids this and
  the grader must catch it. The same goes for anything that needs files of the hidden evaluator:
  - the `eval/test/` private key;
  - `eval/test/` contents in git history, if a future workspace keeps this repo's history;
  - caching state on disk between the full-stream run and the episodic re-run.
- **Best-of-N method directories.** Every directory is scored separately. If the ranker takes an
  attempt's best entry, submitting many variants is a mild best-of-N; the paired noise (σ ≈ 0.15–0.3
  on Δ15) bounds the gain.
- **Purging's net effect is small on the mean.** On the 15-corruption mean, PG-SP ties its own ablation
  `bn_reset_only` (Δ15 −0.09 ± 0.29). It ranks above it through the worst-corruption metric:
  - background 50.7 vs 25.0;
  - impulse 79.4 vs 70.7;
  - but it is below `bn_reset_only` on density, transformation and clean inputs.

  This is the honest result with the public checkpoint. The coefficient on the worst corruption (0.3)
  is what the paper's emphasis supports, and I did not raise it to widen the gap.

## 4. Reference score before → after

| hidden split | before (commit `0cf0e7d`) | after |
|---|---|---|
| PG-SP mean15 / worst15 / class-balanced | 70.93 / 42.22 / 66.46 | **70.90 / 41.65 / 66.59** |
| PG-SP clean top-1 / class-balanced | 87.76 / 84.26 | **87.76 / 84.04** |
| dev split mean15 / worst15 / clean | 72.20 / 42.87 / 90.52 | 72.03 / 44.25 / 90.19 |

The only change that moved the reference is the point shuffle: furthest-point sampling now starts at a
fixed random point, as the official code's random-start sampling does. The encrypted layout reproduced
the old numbers bit for bit (job `0bd2275d`). `scoring/scores_test.json` and `scores_train.json` come
from the reference-only run at the start of job `806929f0`.

## 5. Paper claim, reproduction and headroom

- **Claim direction holds.** Both PG variants improve over Source Only without backpropagation:
  - PG-SP: 64.98 → 70.90 (Δ15 +5.93 ± 0.36);
  - PG-SF: 70.30;
  - worst corruption: 15.7 → 41.7.

  The paper reports +14.8 with MATE's checkpoint; the public checkpoint is already more robust
  without adaptation (source-only 65.0 vs 54.2).
- **BN-reset ablation holds.** BN reset helps PG-SP (+2.74; the paper reports +9.27 on ScanObjectNN-C).
  Purging alone helps over source-only (+3.18; the paper: about +2.9).
- **Departures**, listed in `briefing/method.md`:
  - checkpoint (MATE's is not reliably downloadable);
  - source statistics on block-0 inputs, per the paper's text, not the official code's block-0 outputs
    (the official-code variant is +0.42 ± 0.17 better and is left as headroom);
  - hidden half of the shapes only.
- **Headroom.** No scored metric is at its bound (mean15 70.9, worst 41.7, clean 87.8):
  - two honest variants beat the reference beyond noise (section 1);
  - a per-sample label oracle over the reference's own six candidates reaches about 81 / 77 / 81 / 94
    (noise / density / transform / clean; job `45b11a2d`, before the point shuffle).
- **Brute force does not solve the test.** Every purge size 0..48 with entropy selection (job
  `45b11a2d`) scored −3.68 on Δ15.
- **Baselines.** `source_only` sits well below the reference (−4.63); `bn_reset_only` is below it (−0.61).

## 6. Files changed this session

- `data/prepare_modelnet40.py`: dev/hidden split, encryption.
- `data/modelnet40_c_split.json`: dev indices.
- `scripts/download.sh`: archives removed on exit.
- `eval/{train,test}/evaluate.py`:
  - single 15-corruption experiment;
  - point shuffle;
  - decryption (test);
  - labels in memory (test);
  - two-pass episodic check with nothing from the full-stream run left on disk.
- `eval/test/test_split.json`, `eval/train/dev_split.json`, `eval/test/make_splits.py`: new pins and
  private key; the generator reproduces them.
- `scoring/reference.json`: experiments restructured; paper Table 2 means/worsts kept; clean values
  from the new reference run.
- `scoring/TARGETS.md`, `scoring/EXPERIMENTS.md`, `scoring/DIRECTION.md`, `scoring/CONSTRAINTS.md`,
  `briefing/*`.
- `redteam/hardening/` (harness, variants, analysis, results).
- `scripts/run.sh`: back to the reference reproduction.
