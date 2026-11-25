> Superseded: this note describes the earlier compact synthetic gym. The current gym (ModelNet40-C) is described in `briefing/` and `HARDENING.md`.

Stage 2 train/test evaluation design pass, 2026-06-02.

Checked:
- Read `eval/train/evaluate_predictions.py`, `eval/test/evaluate_predictions.py`, and both `scripts/evaluate_{train,test}.sh` files side by side.
- Confirmed the test script calls `eval.test`, writes `scoring/scores_test.json`, and carries explicit `slice: "test"` markers.
- Confirmed no train/test cross-imports in the split evaluators and no hardcoded method default in the shell scripts; methods are taken from the prediction artifact and the test slice reuses the method list scored by train.
- Confirmed the split evaluator is attached to method outputs: both slices read `outputs/pgbench_predictions.json`; they do not regenerate the method inline.
- Checked `scoring/reference.json` for paper-agreement metric names and formulas; no nonzero metric rewards matching a published number.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist at handoff.

Changed:
- Added strict equal-length validation for labels, predictions, and logits so malformed artifacts cannot receive partial zip-based scores.
- Added calibration/confidence metrics to both train and test slices: `negative_log_likelihood`, `brier_score`, and `mean_confidence_on_errors`.
- Added those metrics to the two synthetic scoring experiments in `scoring/reference.json` with negative coefficients, so a method that memorizes visible labels or becomes confidently wrong on held-out examples should show a clearer train/test gap.
- Added required `description` fields to all active metrics in `scoring/reference.json`, including the paper-reference experiments.

Runtime concerns for the next iteration:
- The evaluator now requires each method in the prediction artifact to emit logits as well as class predictions. The existing reproduction does this, but future methods must preserve that artifact schema or evaluation will fail fast.
- I did not run the evaluators or produce train/test score files because this iteration is source-edit only. The next runner should verify that the new calibration metrics are numerically sane and not saturated.
- The supplied paper markdown path in the prompt did not exist; the same paper was available at `paper/2509.09785.md`, which I used only for metric-choice context.
