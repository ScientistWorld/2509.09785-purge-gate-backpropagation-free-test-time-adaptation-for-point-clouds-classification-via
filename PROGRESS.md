# Progress

Current state (final hardening iteration, see `HARDENING.md` for the evidence):

- Benchmark: the paper's ModelNet40-C (15 corruptions, severity 5) + clean inputs, frozen public
  Point-MAE ModelNet40 classifier, episodic batches of 32, no backpropagation.
- Method: Purge-Gate PG-SP / PG-SF (`method/purge_gate/`, entry points `method/pg_sp`, `method/pg_sf`),
  paper settings (purge set {0,2,4,8,16,32} of 64 tokens, min-entropy selection, BN reset).
- Evaluation: `scripts/evaluate_train.sh` (dev half) and `scripts/evaluate_test.sh` (hidden half,
  inputs encrypted for `eval/test/` only) run every `method/<name>/predict.sh` and recompute all scores.
- Reference (hidden split): PG-SP 15-corruption mean 70.90 % (worst 41.65 %, source-only 64.98 %),
  clean 87.76 %. Paper (MATE checkpoint): 68.93 % vs source-only 54.16 %.

Earlier iterations built a compact synthetic benchmark; it was replaced by the ModelNet40-C gym in
iteration 11 (commit `b4bf928`). `REDTEAM.md` audits that earlier synthetic gym.
