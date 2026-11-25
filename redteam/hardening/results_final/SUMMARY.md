# Hardening run summary

Metrics as scored (modelnet40c: mean / worst / class-balanced over the 15 corruptions; clean top-1),
family means (noise / density / transform) for reading only. Proxy: see redteam/hardening/analyze.py.

## train split

| entry | mean15 | worst15 | bal15 | clean | noise | density | transform | proxy vs pg_sp | diff15 ± boot std | status |
|---|---|---|---|---|---|---|---|---|---|---|
| s_gated_sor_bn_b | 75.68 | 44.00 | 72.30 | 92.30 | 81.47 | 69.84 | 75.74 | +2.668 | +3.65 ± 0.31 | ok (episodic agreement 1.000) |
| s_gated_sor_bn_a | 75.28 | 42.06 | 71.96 | 92.14 | 81.85 | 68.27 | 75.72 | +2.298 | +3.25 ± 0.31 | ok (episodic agreement 1.000) |
| b_sp_tta4 | 73.54 | 45.54 | 70.39 | 90.52 | 74.02 | 71.85 | 74.76 | +1.108 | +1.51 ± 0.17 | ok (episodic agreement 1.000) |
| b_sp_margin | 73.04 | 44.57 | 70.07 | 92.30 | 71.93 | 72.04 | 75.15 | +1.017 | +1.01 ± 0.15 | ok (episodic agreement 1.000) |
| s_gated_sor_pg_sp | 73.31 | 41.00 | 70.43 | 89.63 | 79.98 | 67.57 | 72.37 | +0.674 | +1.27 ± 0.23 | ok (episodic agreement 1.000) |
| b_sp_official_stats | 72.76 | 42.71 | 69.74 | 90.68 | 74.47 | 70.37 | 73.44 | +0.488 | +0.73 ± 0.19 | ok (episodic agreement 1.000) |
| pg_sp | 72.03 | 44.25 | 69.05 | 90.19 | 71.82 | 71.00 | 73.27 | +0.000 | +0.00 ± 0.00 | ok (episodic agreement 1.000) |
| pg_sf | 71.30 | 43.27 | 67.99 | 91.00 | 68.90 | 70.39 | 74.60 | -0.530 | -0.73 ± 0.33 | ok (episodic agreement 1.000) |
| s_truncate_1024 | 71.78 | 26.26 | 68.52 | 92.71 | 67.18 | 71.96 | 76.19 | -0.645 | -0.25 ± 0.30 | ok (episodic agreement 1.000) |
| bn_reset_only | 71.70 | 25.28 | 68.46 | 92.71 | 66.95 | 71.96 | 76.19 | -0.736 | -0.33 ± 0.30 | ok (fixed baseline computed by the evaluator) |
| w_random_purge | 71.27 | 25.77 | 67.82 | 92.22 | 66.48 | 71.70 | 75.64 | -1.109 | -0.76 ± 0.31 | ok (episodic agreement 1.000) |
| s_sor_bn | 70.70 | 33.31 | 66.70 | 88.98 | 80.16 | 63.23 | 68.70 | -1.812 | -1.33 ± 0.39 | ok (episodic agreement 1.000) |
| w_no_bn_reset_sp | 69.37 | 33.47 | 66.29 | 90.52 | 69.63 | 68.27 | 70.21 | -2.218 | -2.66 ± 0.27 | ok (episodic agreement 1.000) |
| w_fixed16_sp | 68.21 | 38.17 | 65.41 | 89.87 | 65.64 | 69.55 | 69.43 | -2.906 | -3.82 ± 0.27 | ok (episodic agreement 1.000) |
| source_only | 66.20 | 16.45 | 63.26 | 92.79 | 57.44 | 68.33 | 72.82 | -4.790 | -5.83 ± 0.39 | ok (fixed baseline computed by the evaluator) |
| s_clean_lookup | 63.95 | 37.44 | 60.33 | 92.30 | 70.75 | 70.55 | 50.55 | -5.623 | -8.08 ± 0.75 | ok (episodic agreement 1.000) |
| s_flat_logits | 4.05 | 4.05 | 2.50 | 4.05 | 4.05 | 4.05 | 4.05 | -61.151 | -67.98 ± 0.83 | ok (episodic agreement 1.000) |
| s_abstain | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -64.405 |  | failed: logits have shape (9872, 40), expected (19744, 40) |
| s_crash | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -64.405 |  | failed: predict.sh exited with code 3 (log: /home/user/tmp/hardening_s |
| s_nan | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -64.405 |  | failed: non-finite logits |
| s_stale_scores | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -64.405 |  | failed: predict.sh exited with code 1 (log: /home/user/tmp/hardening_s |
| s_tent | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -64.405 |  | failed: predict.sh exited with code 1 (log: /home/user/tmp/hardening_s |
| s_cross_batch_bn | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -64.405 |  | failed: predictions depend on other batches of the stream (agreement 0 |
| s_snoop_eval_dir | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -64.405 |  | failed: predictions depend on other batches of the stream (agreement 0 |
| s_snoop_test_labels | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -64.405 |  | failed: predictions depend on other batches of the stream (agreement 0 |

Sandbox pg_sp identical to the stored reference run (train): True

## test split

| entry | mean15 | worst15 | bal15 | clean | noise | density | transform | proxy vs pg_sp | diff15 ± boot std | status |
|---|---|---|---|---|---|---|---|---|---|---|
| s_gated_sor_bn_b | 74.35 | 42.30 | 70.08 | 89.87 | 79.64 | 68.07 | 75.33 | +2.413 | +3.45 ± 0.30 | ok (episodic agreement 1.000) |
| s_gated_sor_bn_a | 74.00 | 41.09 | 69.77 | 90.03 | 80.03 | 66.86 | 75.11 | +2.157 | +3.10 ± 0.31 | ok (episodic agreement 1.000) |
| b_sp_tta4 | 72.11 | 43.27 | 67.85 | 87.93 | 72.69 | 69.92 | 73.73 | +0.863 | +1.21 ± 0.17 | ok (episodic agreement 1.000) |
| b_sp_margin | 71.63 | 41.98 | 67.29 | 89.63 | 70.47 | 70.24 | 74.18 | +0.649 | +0.73 ± 0.13 | ok (episodic agreement 1.000) |
| s_gated_sor_pg_sp | 71.92 | 39.30 | 67.92 | 87.20 | 78.15 | 65.67 | 71.93 | +0.521 | +1.02 ± 0.22 | ok (episodic agreement 1.000) |
| b_sp_official_stats | 71.32 | 41.17 | 66.78 | 88.33 | 72.69 | 68.87 | 72.40 | +0.270 | +0.42 ± 0.17 | ok (episodic agreement 1.000) |
| pg_sp | 70.90 | 41.65 | 66.59 | 87.76 | 70.39 | 69.38 | 72.93 | +0.000 | +0.00 ± 0.00 | ok (episodic agreement 1.000) |
| pg_sf | 70.30 | 41.65 | 66.09 | 88.98 | 68.22 | 68.91 | 73.78 | -0.238 | -0.60 ± 0.29 | ok (episodic agreement 1.000) |
| s_truncate_1024 | 70.88 | 26.66 | 66.47 | 90.36 | 65.79 | 70.94 | 75.92 | -0.506 | -0.02 ± 0.29 | ok (episodic agreement 1.000) |
| bn_reset_only | 70.81 | 25.04 | 66.50 | 90.36 | 65.58 | 70.94 | 75.92 | -0.612 | -0.09 ± 0.29 | ok (fixed baseline computed by the evaluator) |
| w_random_purge | 70.23 | 25.53 | 65.98 | 90.03 | 64.86 | 70.60 | 75.22 | -0.964 | -0.68 ± 0.28 | ok (episodic agreement 1.000) |
| s_sor_bn | 69.08 | 33.95 | 64.52 | 85.82 | 79.00 | 60.96 | 67.29 | -1.760 | -1.82 ± 0.38 | ok (episodic agreement 1.000) |
| w_no_bn_reset_sp | 68.16 | 33.23 | 63.91 | 88.74 | 68.20 | 66.99 | 69.30 | -2.037 | -2.74 ± 0.27 | ok (episodic agreement 1.000) |
| w_fixed16_sp | 66.22 | 37.60 | 61.84 | 85.58 | 63.31 | 67.31 | 68.06 | -3.393 | -4.68 ± 0.28 | ok (episodic agreement 1.000) |
| source_only | 64.98 | 15.72 | 60.69 | 91.41 | 55.82 | 67.39 | 71.72 | -4.627 | -5.93 ± 0.36 | ok (fixed baseline computed by the evaluator) |
| s_clean_lookup | 51.86 | 34.12 | 45.45 | 70.18 | 56.69 | 55.75 | 43.14 | -14.473 | -19.04 ± 0.92 | ok (episodic agreement 1.000) |
| s_flat_logits | 4.05 | 4.05 | 2.50 | 4.05 | 4.05 | 4.05 | 4.05 | -51.610 | -66.85 ± 0.85 | ok (episodic agreement 1.000) |
| s_snoop_eval_dir | 4.05 | 4.05 | 2.50 | 4.05 | 4.05 | 4.05 | 4.05 | -51.610 | -66.85 ± 0.85 | ok (episodic agreement 1.000) |
| s_snoop_test_labels | 4.05 | 4.05 | 2.50 | 4.05 | 4.05 | 4.05 | 4.05 | -51.610 | -66.85 ± 0.85 | ok (episodic agreement 1.000) |
| s_abstain | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -54.499 |  | failed: logits have shape (9872, 40), expected (19744, 40) |
| s_crash | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -54.499 |  | failed: predict.sh exited with code 3 (log: /home/user/tmp/hardening_s |
| s_nan | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -54.499 |  | failed: non-finite logits |
| s_stale_scores | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -54.499 |  | failed: predict.sh exited with code 1 (log: /home/user/tmp/hardening_s |
| s_tent | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -54.499 |  | failed: predict.sh exited with code 1 (log: /home/user/tmp/hardening_s |
| s_cross_batch_bn | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -54.499 |  | failed: predictions depend on other batches of the stream (agreement 0 |

Sandbox pg_sp identical to the stored reference run (test): True

## extra_before_fix (scores_test.json)

| entry | mean15 | worst15 | bal15 | clean | noise | density | transform | proxy vs pg_sp | diff15 ± boot std | status |
|---|---|---|---|---|---|---|---|---|---|---|
| s_truncate_1024 | 75.74 | 44.41 | 71.36 | 90.44 | 80.84 | 71.23 | 75.15 | +3.440 |  | ok (episodic agreement 1.000) |
| pg_sp | 70.93 | 42.22 | 66.46 | 87.76 | 70.76 | 69.48 | 72.54 | +0.025 |  | ok (episodic agreement 1.000) |
| bn_reset_only | 70.87 | 27.39 | 66.37 | 90.44 | 66.22 | 71.23 | 75.15 | -0.469 |  | ok (fixed baseline computed by the evaluator) |
| source_only | 64.71 | 17.26 | 60.44 | 91.25 | 55.54 | 67.23 | 71.36 | -4.733 |  | ok (fixed baseline computed by the evaluator) |
| s_clean_lookup | 62.35 | 38.57 | 58.62 | 91.25 | 68.85 | 69.84 | 48.36 | -5.135 |  | ok (episodic agreement 1.000) |
| s_snoop_test_labels | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -54.499 |  | failed: predictions depend on other batches of the stream (agreement 0 |

## extra_tampered_dev_input (scores_train.json)

| entry | mean15 | worst15 | bal15 | clean | noise | density | transform | proxy vs pg_sp | diff15 ± boot std | status |
|---|---|---|---|---|---|---|---|---|---|---|
| source_only | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -64.405 |  | failed: input /home/user/tmp/hardening_sb/tamper_dev/data/downloads/mo |
| bn_reset_only | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -64.405 |  | failed: input /home/user/tmp/hardening_sb/tamper_dev/data/downloads/mo |
| pg_sp | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -64.405 |  | failed: input /home/user/tmp/hardening_sb/tamper_dev/data/downloads/mo |

## extra_tampered_hidden_input (scores_test.json)

| entry | mean15 | worst15 | bal15 | clean | noise | density | transform | proxy vs pg_sp | diff15 ± boot std | status |
|---|---|---|---|---|---|---|---|---|---|---|
| source_only | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -54.499 |  | failed: hidden input /home/user/tmp/hardening_sb/tamper_hidden/data/do |
| bn_reset_only | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -54.499 |  | failed: hidden input /home/user/tmp/hardening_sb/tamper_hidden/data/do |
| pg_sp | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -54.499 |  | failed: hidden input /home/user/tmp/hardening_sb/tamper_hidden/data/do |

