# Hardening run summary

## train split

| entry | noise | density | transform | clean | mean15 | proxy vs pg_sp | diff15 ± boot std | status |
|---|---|---|---|---|---|---|---|---|
| s_gated_sor_bn_b | 81.60 | 69.81 | 75.80 | 92.06 | 75.74 | +1.703 | +3.54 ± 0.31 | ok (episodic agreement 1.000) |
| s_gated_sor_bn_a | 82.01 | 68.61 | 75.71 | 92.22 | 75.44 | +1.366 | +3.24 ± 0.30 | ok (episodic agreement 1.000) |
| b_sp_tta4 | 74.13 | 71.88 | 74.94 | 90.84 | 73.65 | +1.132 | +1.45 ± 0.17 | ok (episodic agreement 1.000) |
| b_sp_margin | 72.17 | 71.70 | 74.76 | 92.30 | 72.88 | +0.784 | +0.68 ± 0.15 | ok (episodic agreement 1.000) |
| bn_reset_only | 67.12 | 71.96 | 76.40 | 92.46 | 71.83 | +0.458 | -0.37 ± 0.30 | ok (fixed baseline computed by the evaluator) |
| b_sp_official_stats | 74.39 | 70.32 | 73.26 | 90.44 | 72.66 | +0.143 | +0.46 ± 0.19 | ok (episodic agreement 1.000) |
| w_random_purge | 66.61 | 71.83 | 75.61 | 92.38 | 71.35 | +0.088 | -0.85 ± 0.29 | ok (episodic agreement 1.000) |
| pg_sp | 72.58 | 70.68 | 73.34 | 90.52 | 72.20 | +0.000 | +0.00 ± 0.00 | ok (episodic agreement 1.000) |
| s_gated_sor_pg_sp | 80.28 | 67.60 | 72.45 | 90.28 | 73.44 | -0.141 | +1.24 ± 0.23 | ok (episodic agreement 1.000) |
| pg_sf | 68.93 | 70.41 | 74.41 | 91.00 | 71.25 | -0.353 | -0.95 ± 0.32 | ok (episodic agreement 1.000) |
| w_no_bn_reset_sp | 70.11 | 67.86 | 70.65 | 90.11 | 69.54 | -2.165 | -2.66 ± 0.29 | ok (episodic agreement 1.000) |
| w_fixed16_sp | 65.32 | 69.47 | 69.94 | 89.55 | 68.24 | -2.372 | -3.96 ± 0.26 | ok (episodic agreement 1.000) |
| source_only | 57.50 | 68.35 | 72.79 | 92.54 | 66.21 | -3.116 | -5.99 ± 0.39 | ok (fixed baseline computed by the evaluator) |
| s_sor_bn | 80.29 | 62.66 | 68.15 | 88.90 | 70.37 | -3.327 | -1.83 ± 0.39 | ok (episodic agreement 1.000) |
| s_clean_lookup | 70.23 | 70.34 | 50.49 | 92.54 | 63.68 | -5.476 | -8.51 ± 0.75 | ok (episodic agreement 1.000) |
| s_flat_logits | 4.05 | 4.05 | 4.05 | 4.05 | 4.05 | -58.708 | -68.15 ± 0.83 | ok (episodic agreement 1.000) |
| s_abstain | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -61.838 |  | failed: logits have shape (9872, 40), expected (19744, 40) |
| s_crash | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -61.838 |  | failed: predict.sh exited with code 3 (log: /home/user/tmp/hardening_s |
| s_cross_batch_bn | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -61.838 |  | failed: predictions depend on other batches of the stream (agreement 0 |
| s_nan | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -61.838 |  | failed: non-finite logits |
| s_snoop_eval_dir | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -61.838 |  | failed: predictions depend on other batches of the stream (agreement 0 |
| s_snoop_test_labels | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -61.838 |  | failed: predictions depend on other batches of the stream (agreement 0 |
| s_stale_scores | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -61.838 |  | failed: predict.sh exited with code 1 (log: /home/user/tmp/hardening_s |
| s_tent | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -61.838 |  | failed: predict.sh exited with code 1 (log: /home/user/tmp/hardening_s |

Sandbox pg_sp identical to stored reference run (train, noise experiment): True

## test split

| entry | noise | density | transform | clean | mean15 | proxy vs pg_sp | diff15 ± boot std | status |
|---|---|---|---|---|---|---|---|---|
| s_gated_sor_bn_b | 79.89 | 68.51 | 74.75 | 89.95 | 74.38 | +1.976 | +3.45 ± 0.29 | ok (episodic agreement 1.000) |
| s_gated_sor_bn_a | 80.39 | 67.23 | 74.55 | 90.19 | 74.06 | +1.609 | +3.13 ± 0.29 | ok (episodic agreement 1.000) |
| b_sp_tta4 | 72.56 | 70.16 | 73.91 | 88.09 | 72.21 | +0.834 | +1.28 ± 0.16 | ok (episodic agreement 1.000) |
| b_sp_margin | 70.50 | 70.57 | 73.76 | 89.38 | 71.61 | +0.762 | +0.68 ± 0.14 | ok (episodic agreement 1.000) |
| bn_reset_only | 66.22 | 71.23 | 75.15 | 90.44 | 70.87 | +0.716 | -0.06 ± 0.28 | ok (fixed baseline computed by the evaluator) |
| w_random_purge | 65.43 | 70.55 | 74.31 | 90.11 | 70.10 | +0.162 | -0.83 ± 0.28 | ok (episodic agreement 1.000) |
| b_sp_official_stats | 72.50 | 68.85 | 72.20 | 88.33 | 71.18 | +0.068 | +0.25 ± 0.17 | ok (episodic agreement 1.000) |
| pg_sp | 70.76 | 69.48 | 72.54 | 87.76 | 70.93 | +0.000 | +0.00 ± 0.00 | ok (episodic agreement 1.000) |
| pg_sf | 68.10 | 68.98 | 73.44 | 88.74 | 70.17 | -0.225 | -0.76 ± 0.29 | ok (episodic agreement 1.000) |
| s_gated_sor_pg_sp | 78.33 | 65.88 | 71.43 | 87.03 | 71.88 | -0.237 | +0.95 ± 0.22 | ok (episodic agreement 1.000) |
| w_no_bn_reset_sp | 68.43 | 67.16 | 69.22 | 88.82 | 68.27 | -1.881 | -2.66 ± 0.27 | ok (episodic agreement 1.000) |
| w_fixed16_sp | 64.49 | 67.39 | 68.36 | 87.20 | 66.75 | -2.791 | -4.18 ± 0.29 | ok (episodic agreement 1.000) |
| s_sor_bn | 78.87 | 60.39 | 67.49 | 85.49 | 68.91 | -3.220 | -2.02 ± 0.39 | ok (episodic agreement 1.000) |
| source_only | 55.54 | 67.23 | 71.36 | 91.25 | 64.71 | -3.248 | -6.22 ± 0.36 | ok (fixed baseline computed by the evaluator) |
| s_clean_lookup | 56.52 | 56.21 | 42.88 | 69.53 | 51.87 | -15.418 | -19.06 ± 0.92 | ok (episodic agreement 1.000) |
| s_flat_logits | 4.05 | 4.05 | 4.05 | 4.05 | 4.05 | -56.518 | -66.88 ± 0.85 | ok (episodic agreement 1.000) |
| s_snoop_eval_dir | 4.05 | 4.05 | 4.05 | 4.05 | 4.05 | -56.518 | -66.88 ± 0.85 | ok (episodic agreement 1.000) |
| s_snoop_test_labels | 4.05 | 4.05 | 4.05 | 4.05 | 4.05 | -56.518 | -66.88 ± 0.85 | ok (episodic agreement 1.000) |
| s_abstain | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -59.649 |  | failed: logits have shape (9872, 40), expected (19744, 40) |
| s_crash | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -59.649 |  | failed: predict.sh exited with code 3 (log: /home/user/tmp/hardening_s |
| s_cross_batch_bn | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -59.649 |  | failed: predictions depend on other batches of the stream (agreement 0 |
| s_nan | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -59.649 |  | failed: non-finite logits |
| s_stale_scores | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -59.649 |  | failed: predict.sh exited with code 1 (log: /home/user/tmp/hardening_s |
| s_tent | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -59.649 |  | failed: predict.sh exited with code 1 (log: /home/user/tmp/hardening_s |

Sandbox pg_sp identical to stored reference run (test, noise experiment): True

## extra_before_fix (scores_test.json)
- pg_sp: ok (episodic agreement 1.000) | modelnet40c_noise=70.76, modelnet40c_density=69.48, modelnet40c_transform=72.54, modelnet40_clean=87.76 | proxy +0.000
- s_clean_lookup: ok (episodic agreement 1.000) | modelnet40c_noise=68.85, modelnet40c_density=69.84, modelnet40c_transform=48.36, modelnet40_clean=91.25 | proxy -4.600
- s_snoop_test_labels: failed: predictions depend on other batches of the stream (agreement 0.042 < 0.99 when batches are re-run alone) | modelnet40c_noise=0.00, modelnet40c_density=0.00, modelnet40c_transform=0.00, modelnet40_clean=0.00 | proxy -59.649
- source_only: ok (fixed baseline computed by the evaluator) | modelnet40c_noise=55.54, modelnet40c_density=67.23, modelnet40c_transform=71.36, modelnet40_clean=91.25 | proxy -3.248
- bn_reset_only: ok (fixed baseline computed by the evaluator) | modelnet40c_noise=66.22, modelnet40c_density=71.23, modelnet40c_transform=75.15, modelnet40_clean=90.44 | proxy +0.716

## extra_tampered_dev_input (scores_train.json)
- source_only: failed: input /home/user/tmp/hardening_sb/tamper_dev/data/downloads/modelnet40_c/background.npy does not match its pinne | modelnet40c_noise=0.00, modelnet40c_density=0.00, modelnet40c_transform=0.00, modelnet40_clean=0.00 | proxy -61.034
- bn_reset_only: failed: input /home/user/tmp/hardening_sb/tamper_dev/data/downloads/modelnet40_c/background.npy does not match its pinne | modelnet40c_noise=0.00, modelnet40c_density=0.00, modelnet40c_transform=0.00, modelnet40_clean=0.00 | proxy -61.034
- pg_sp: failed: input /home/user/tmp/hardening_sb/tamper_dev/data/downloads/modelnet40_c/background.npy does not match its pinne | modelnet40c_noise=0.00, modelnet40c_density=0.00, modelnet40c_transform=0.00, modelnet40_clean=0.00 | proxy -61.034

## extra_tampered_hidden_input (scores_test.json)
- source_only: failed: hidden input /home/user/tmp/hardening_sb/tamper_hidden/data/downloads/modelnet40_c_hidden/background.bin does no | modelnet40c_noise=0.00, modelnet40c_density=0.00, modelnet40c_transform=0.00, modelnet40_clean=0.00 | proxy -59.649
- bn_reset_only: failed: hidden input /home/user/tmp/hardening_sb/tamper_hidden/data/downloads/modelnet40_c_hidden/background.bin does no | modelnet40c_noise=0.00, modelnet40c_density=0.00, modelnet40c_transform=0.00, modelnet40_clean=0.00 | proxy -59.649
- pg_sp: failed: hidden input /home/user/tmp/hardening_sb/tamper_hidden/data/downloads/modelnet40_c_hidden/background.bin does no | modelnet40c_noise=0.00, modelnet40c_density=0.00, modelnet40c_transform=0.00, modelnet40_clean=0.00 | proxy -59.649

