> Superseded: this note describes the earlier compact synthetic gym. The current gym (ModelNet40-C) is described in `briefing/` and `HARDENING.md`.

# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`, and that milestone is justified for the compact procedural benchmark. The reproduced method is paper-identifiable rather than a surrogate, the saved artifact demonstrates two nontrivial corrupted point-cloud settings, and the evaluator scores saved predictions/logits rather than rerunning the method.

## Issues Found

- Minor: `briefing/problem.md` and `scoring/EXPERIMENTS.md` contained wording that hinted at solution internals in files that must stay method-agnostic.
- Minor: `briefing/evaluation.md` described only the original three metrics and did not document the current logits-based guardrail metrics or artifact requirements.

## Fixes Applied

- Reworded `briefing/problem.md` and `scoring/EXPERIMENTS.md` to describe only the task, corruptions, and constraints without naming solution mechanisms.
- Expanded `briefing/evaluation.md` with the reusable prediction-artifact contract and the full scored metric set.
- Re-ran `bash scripts/evaluate.sh outputs/pgbench_predictions.json`, `bash scripts/evaluate_train.sh outputs/pgbench_predictions.json`, `bash scripts/evaluate_test.sh outputs/pgbench_predictions.json`, and `python validate.py --compare`. All checks passed; the only warnings are non-blocking syntax warnings in vendored upstream scripts.

## Final Judgment

The workspace is ready to serve as a compact research gym. Improve-mode agents can inspect the reproduced method, while from-scratch agents can use the method-agnostic problem, data, evaluation, constraints, and direction files without receiving solution-specific implementation details. The scoring rubric captures both benefit metrics and the no-target-backpropagation constraint, and the train/test evaluator split is wired to score the same submitted method set.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: compact procedural substitute benchmark only, not the full paper-scale ModelNet-C, ShapeNet-C, and ScanObjectNN-C suite.
