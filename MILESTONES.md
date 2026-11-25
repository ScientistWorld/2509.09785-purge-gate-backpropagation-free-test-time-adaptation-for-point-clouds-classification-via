# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-11-25] - core_claim_plus (final hardening)
- The gym runs on the paper's ModelNet40-C benchmark with the frozen Point-MAE classifier. The hidden test runs every method itself: hidden inputs are encrypted for `eval/test/` only, labels are held in memory, points are shuffled per cloud, and the episodic check is two-pass.
- Scored as the paper does: one 15-corruption experiment (mean, worst, class-balanced) plus the clean constraint. Better variants rank above PG-SP beyond paired noise; ablations and baselines rank below.
- PG-SP improves over source-only by +5.9 (worst corruption 15.7 → 41.7) without backpropagation. See HARDENING.md.

### [2026-06-04 07:07] - core_claim_plus
- Hardened canonical artifact evaluation to reject prediction/logit length mismatches and missing logits.
- Updated compact `reference.json` entries to include every declared guardrail metric, matching `scoring/scores.json`.
- Re-ran `bash scripts/evaluate.sh outputs/pgbench_predictions.json` and `python validate.py --compare`; all checks passed.
- Kept the milestone at `core_claim_plus`: the compact reproduction still demonstrates the core Purge-Gate claim on two nontrivial target settings, while full paper-scale datasets remain unreproduced.

### [2026-06-02 14:05] - core_claim_plus
- Hardened `eval/evaluate_predictions.py` so `scoring/scores.json` includes the full compact-target metric set declared in `reference.json`.
- Updated PG-SF to rank tokens in attention query/key projection space, aligning the compact implementation with the paper's source-free purge gate.
- Set paper-scale reference entries to near-zero context weight and documented them as context until full-scale artifacts are produced.
- Revalidated the artifact-only evaluator and `python validate.py --compare`.
- Updated `scripts/run.sh` to exercise the end-to-end reproduction and both split evaluators in the next compute submission.

### [2026-06-02 13:43] - core_claim_plus
- Audited the continuation workspace and confirmed the implementation is a paper-identifiable Purge-Gate reproduction rather than a surrogate.
- Fixed `scoring/reference.json` to include paper-reported main-table summaries alongside the compact scored targets.
- Kept the milestone at `core_claim_plus` because the compact benchmark still demonstrates the core claim on two target settings.

### [2026-06-02 00:00] - core_claim_plus
- Verified the compact Purge-Gate reproduction across two scored target settings.
- PG-SP improves background-cluster accuracy without test-time backpropagation; PG-SF improves partial-dropout accuracy without test-time backpropagation.
- `scripts/evaluate.sh` reads prediction artifacts and `python validate.py --compare` passes.

## Stop Justification
- Completed at milestone `core_claim_plus`.
