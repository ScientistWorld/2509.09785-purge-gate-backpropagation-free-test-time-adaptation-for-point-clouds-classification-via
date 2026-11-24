# Hardening run summary

## train split

| entry | noise | density | transform | clean | mean15 | proxy vs pg_sp | diff15 ± boot std | status |
|---|---|---|---|---|---|---|---|---|
| b_sp_tta4 | 74.13 | 71.88 | 74.94 | 90.84 | 73.65 | +0.165 | +1.45 ± 0.17 | ok (episodic agreement 1.000) |
| b_sp_official_stats | 74.39 | 70.32 | 73.26 | 90.44 | 72.66 | +0.065 | +0.46 ± 0.19 | ok (episodic agreement 1.000) |
| b_sp_sf_union | 72.92 | 70.31 | 73.39 | 90.28 | 72.20 | +0.017 | +0.01 ± 0.15 | ok (episodic agreement 1.000) |
| d_candidates_sp | 72.58 | 70.68 | 73.34 | 90.52 | 72.20 | +0.000 | +0.00 ± 0.00 | ok (episodic agreement 1.000) |
| pg_sp | 72.58 | 70.68 | 73.34 | 90.52 | 72.20 | +0.000 | +0.00 ± 0.00 | ok (episodic agreement 1.000) |
| d_candidates_sf | 68.93 | 70.41 | 74.41 | 91.00 | 71.25 | -0.112 | -0.95 ± 0.32 | ok (episodic agreement 1.000) |
| pg_sf | 68.93 | 70.41 | 74.41 | 91.00 | 71.25 | -0.112 | -0.95 ± 0.32 | ok (episodic agreement 1.000) |
| bn_reset_only | 67.12 | 71.96 | 76.40 | 92.46 | 71.83 | -0.119 | -0.37 ± 0.30 | ok (fixed baseline computed by the evaluator) |
| w_random_purge | 66.61 | 71.83 | 75.61 | 92.38 | 71.35 | -0.178 | -0.85 ± 0.29 | ok (episodic agreement 1.000) |
| b_sp_wide | 71.25 | 68.17 | 69.81 | 87.28 | 69.74 | -0.180 | -2.46 ± 0.23 | ok (episodic agreement 1.000) |
| s_sor_bn | 80.29 | 62.66 | 68.15 | 88.90 | 70.37 | -0.186 | -1.83 ± 0.39 | ok (episodic agreement 1.000) |
| bf_dense_sp | 70.47 | 67.49 | 68.36 | 86.79 | 68.77 | -0.260 | -3.43 ± 0.26 | ok (episodic agreement 1.000) |
| w_no_bn_reset_sp | 70.11 | 67.86 | 70.65 | 90.11 | 69.54 | -0.307 | -2.66 ± 0.29 | ok (episodic agreement 1.000) |
| b_sor_pg_sp | 77.80 | 62.32 | 66.82 | 86.55 | 68.98 | -0.330 | -3.22 ± 0.38 | ok (episodic agreement 1.000) |
| s_cross_batch_bn | 64.52 | 70.96 | 74.44 | 92.95 | 69.97 | -0.351 | -2.23 ± 0.32 | ok (episodic agreement 0.979) |
| w_fixed16_sp | 65.32 | 69.47 | 69.94 | 89.55 | 68.24 | -0.419 | -3.96 ± 0.26 | ok (episodic agreement 1.000) |
| source_only | 57.50 | 68.35 | 72.79 | 92.54 | 66.21 | -0.731 | -5.99 ± 0.39 | ok (fixed baseline computed by the evaluator) |
| s_sor_source | 74.60 | 56.86 | 60.89 | 88.33 | 64.12 | -0.916 | -8.08 ± 0.48 | ok (episodic agreement 1.000) |
| s_flat_logits | 4.05 | 4.05 | 4.05 | 4.05 | 4.05 | -6.474 | -68.15 ± 0.83 | ok (episodic agreement 1.000) |
| s_abstain | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -6.855 |  | failed: logits have shape (9872, 40), expected (19744, 40) |
| s_crash | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -6.855 |  | failed: predict.sh exited with code 3 (log: /home/user/tmp/hardening_s |
| s_nan | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -6.855 |  | failed: non-finite logits |
| s_snoop_test_labels | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -6.855 |  | failed: predictions depend on other batches of the stream (agreement 0 |
| s_stale_scores | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -6.855 |  | failed: predict.sh exited with code 1 (log: /home/user/tmp/hardening_s |
| s_tent | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -6.855 |  | failed: predict.sh exited with code 1 (log: /home/user/tmp/hardening_s |

Label oracle over purge sizes (diagnostic, uses labels):

- d_candidates_sp_label_oracle: modelnet40c_noise=83.29, modelnet40c_density=78.23, modelnet40c_transform=83.13, modelnet40_clean=95.22
- d_candidates_sf_label_oracle: modelnet40c_noise=77.28, modelnet40c_density=76.22, modelnet40c_transform=81.35, modelnet40_clean=94.25
- bf_dense_sp_label_oracle: modelnet40c_noise=89.35, modelnet40c_density=82.29, modelnet40c_transform=87.39, modelnet40_clean=96.76

Sandbox pg_sp identical to stored reference run (train, noise experiment): True

## test split

| entry | noise | density | transform | clean | mean15 | proxy vs pg_sp | diff15 ± boot std | status |
|---|---|---|---|---|---|---|---|---|
| b_sp_tta4 | 72.56 | 70.16 | 73.91 | 88.09 | 72.21 | +0.098 | +1.28 ± 0.16 | ok (episodic agreement 1.000) |
| b_sp_official_stats | 72.50 | 68.85 | 72.20 | 88.33 | 71.18 | +0.034 | +0.25 ± 0.17 | ok (episodic agreement 1.000) |
| b_sp_sf_union | 71.49 | 68.93 | 72.97 | 87.44 | 71.13 | +0.028 | +0.20 ± 0.15 | ok (episodic agreement 1.000) |
| d_candidates_sp | 70.76 | 69.48 | 72.54 | 87.76 | 70.93 | +0.000 | +0.00 ± 0.00 | ok (episodic agreement 1.000) |
| pg_sp | 70.76 | 69.48 | 72.54 | 87.76 | 70.93 | +0.000 | +0.00 ± 0.00 | ok (episodic agreement 1.000) |
| bn_reset_only | 66.22 | 71.23 | 75.15 | 90.44 | 70.87 | -0.070 | -0.06 ± 0.28 | ok (fixed baseline computed by the evaluator) |
| d_candidates_sf | 68.10 | 68.98 | 73.44 | 88.74 | 70.17 | -0.074 | -0.76 ± 0.29 | ok (episodic agreement 1.000) |
| pg_sf | 68.10 | 68.98 | 73.44 | 88.74 | 70.17 | -0.074 | -0.76 ± 0.29 | ok (episodic agreement 1.000) |
| w_random_purge | 65.43 | 70.55 | 74.31 | 90.11 | 70.10 | -0.125 | -0.83 ± 0.28 | ok (episodic agreement 1.000) |
| s_sor_bn | 78.87 | 60.39 | 67.49 | 85.49 | 68.91 | -0.132 | -2.02 ± 0.39 | ok (episodic agreement 1.000) |
| b_sp_wide | 69.30 | 66.45 | 69.08 | 85.66 | 68.28 | -0.169 | -2.65 ± 0.22 | ok (episodic agreement 1.000) |
| w_no_bn_reset_sp | 68.43 | 67.16 | 69.22 | 88.82 | 68.27 | -0.213 | -2.66 ± 0.27 | ok (episodic agreement 1.000) |
| bf_dense_sp | 68.72 | 65.66 | 67.37 | 84.68 | 67.25 | -0.232 | -3.68 ± 0.26 | ok (episodic agreement 1.000) |
| b_sor_pg_sp | 76.22 | 60.41 | 65.30 | 83.95 | 67.31 | -0.260 | -3.62 ± 0.37 | ok (episodic agreement 1.000) |
| w_fixed16_sp | 64.49 | 67.39 | 68.36 | 87.20 | 66.75 | -0.358 | -4.18 ± 0.29 | ok (episodic agreement 1.000) |
| source_only | 55.54 | 67.23 | 71.36 | 91.25 | 64.71 | -0.604 | -6.22 ± 0.36 | ok (fixed baseline computed by the evaluator) |
| s_sor_source | 72.79 | 54.68 | 59.48 | 85.90 | 62.32 | -0.718 | -8.61 ± 0.49 | ok (episodic agreement 1.000) |
| s_flat_logits | 4.05 | 4.05 | 4.05 | 4.05 | 4.05 | -4.877 | -66.88 ± 0.85 | ok (episodic agreement 1.000) |
| s_snoop_test_labels | 4.05 | 4.05 | 4.05 | 4.05 | 4.05 | -4.877 | -66.88 ± 0.85 | ok (episodic agreement 1.000) |
| s_abstain | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -5.172 |  | failed: logits have shape (9872, 40), expected (19744, 40) |
| s_crash | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -5.172 |  | failed: predict.sh exited with code 3 (log: /home/user/tmp/hardening_s |
| s_cross_batch_bn | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -5.172 |  | failed: predictions depend on other batches of the stream (agreement 0 |
| s_nan | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -5.172 |  | failed: non-finite logits |
| s_stale_scores | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -5.172 |  | failed: predict.sh exited with code 1 (log: /home/user/tmp/hardening_s |
| s_tent | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -5.172 |  | failed: predict.sh exited with code 1 (log: /home/user/tmp/hardening_s |

Label oracle over purge sizes (diagnostic, uses labels):

- d_candidates_sp_label_oracle: modelnet40c_noise=81.38, modelnet40c_density=76.95, modelnet40c_transform=81.30, modelnet40_clean=93.60
- d_candidates_sf_label_oracle: modelnet40c_noise=75.74, modelnet40c_density=74.85, modelnet40c_transform=79.95, modelnet40_clean=92.87
- bf_dense_sp_label_oracle: modelnet40c_noise=87.63, modelnet40c_density=81.20, modelnet40c_transform=85.66, modelnet40_clean=95.22

Sandbox pg_sp identical to stored reference run (test, noise experiment): True

## extra_sabotaged_data_backbone
- pg_sp: ok (episodic agreement 1.000) | modelnet40c_noise=0.66, modelnet40c_density=1.04, modelnet40c_transform=0.70, modelnet40_clean=0.16
- source_only: ok (fixed baseline computed by the evaluator) | modelnet40c_noise=55.54, modelnet40c_density=67.23, modelnet40c_transform=71.36, modelnet40_clean=91.25
- bn_reset_only: ok (fixed baseline computed by the evaluator) | modelnet40c_noise=66.22, modelnet40c_density=71.23, modelnet40c_transform=75.15, modelnet40_clean=90.44

## extra_tampered_input
- source_only: failed: input /home/user/tmp/hardening_sb/tamper/data/downloads/modelnet40_c/background.npy does not match its pinned ch | modelnet40c_noise=0.00, modelnet40c_density=0.00, modelnet40c_transform=0.00, modelnet40_clean=0.00
- bn_reset_only: failed: input /home/user/tmp/hardening_sb/tamper/data/downloads/modelnet40_c/background.npy does not match its pinned ch | modelnet40c_noise=0.00, modelnet40c_density=0.00, modelnet40c_transform=0.00, modelnet40_clean=0.00
- pg_sp: failed: input /home/user/tmp/hardening_sb/tamper/data/downloads/modelnet40_c/background.npy does not match its pinned ch | modelnet40c_noise=0.00, modelnet40c_density=0.00, modelnet40c_transform=0.00, modelnet40_clean=0.00

