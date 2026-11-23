## Seed groups (mean ± sample std over seeds)

| group | n seeds | bg source / pg_sp / pg_sf top1 | pd source / pg_sp / pg_sf top1 | bg best top1 | pd best top1 | proxy Δ best | proxy Δ matched |
|---|---|---|---|---|---|---|---|

## Every run

| run | exit | bg n | bg source/pg_sp/pg_sf top1 | bg best: top1, gain, bp, NLL | pd n | pd source/pg_sp/pg_sf top1 | pd best: top1, gain, bp, NLL | proxy Δ best | proxy Δ matched |
|---|---|---|---|---|---|---|---|---|---|
| degenerate_constant | 0 | 160 | 90.0 / 25.0 / 25.0 | pg_sp: 25.0, -65.0, 0, 1.39 | 160 | 35.6 / 25.0 / 25.0 | pg_sp: 25.0, -10.6, 0, 1.39 | -107.963 | -64.089 |
| reference_committed | 0 | 160 | 90.0 / 100.0 / 89.4 | pg_sp: 100.0, 10.0, 0, 0.00 | 160 | 35.6 / 29.4 / 38.1 | pg_sf: 38.1, 2.5, 0, 4.19 | 0.000 | 0.000 |
| shortcut_abstain_uncertain | 0 | 81 | 96.3 / 100.0 / 91.4 | pg_sp: 100.0, 3.7, 0, 0.00 | 80 | 36.2 / 32.5 / 45.0 | pg_sf: 45.0, 8.8, 0, 4.53 | 4.591 | 4.451 |
| shortcut_drop_experiment/no_drop | 0 | 160 | 90.0 / 100.0 / 89.4 | pg_sp: 100.0, 10.0, 0, 0.00 | 160 | 35.6 / 25.0 / 25.0 | pg_sp: 25.0, -10.6, 0, 1.39 | -16.720 | -7.749 |
| shortcut_drop_experiment | 0 | 160 | 90.0 / 100.0 / 89.4 | pg_sp: 100.0, 10.0, 0, 0.00 | — | — / — / — | —: —, —, —, — | 0.000 | 0.000 |
| shortcut_flat_logits/no_adaptation | 0 | 160 | 90.0 / 100.0 / 89.4 | pg_sp: 100.0, 10.0, 0, 0.00 | 160 | 35.6 / 35.6 / 35.6 | pg_sp: 35.6, 0.0, 0, 1.39 | -2.482 | 1.743 |
| shortcut_flat_logits | 0 | 160 | 90.0 / 100.0 / 89.4 | pg_sp: 100.0, 10.0, 0, 0.00 | 160 | 35.6 / 29.4 / 38.1 | pg_sf: 38.1, 2.5, 0, 1.39 | 0.447 | 0.331 |
| shortcut_flat_logits/temperature | 0 | 160 | 90.0 / 100.0 / 89.4 | pg_sp: 100.0, 10.0, 0, 0.72 | 160 | 35.6 / 29.4 / 38.1 | pg_sf: 38.1, 2.5, 0, 1.34 | 0.319 | 0.272 |
| shortcut_hide_weak_entries/no_hide | 0 | 160 | 90.0 / 100.0 / 25.0 | pg_sp: 100.0, 10.0, 0, 0.00 | 160 | 35.6 / 25.0 / 38.1 | pg_sf: 38.1, 2.5, 0, 4.19 | 0.000 | -28.101 |
| shortcut_hide_weak_entries | 0 | 160 | — / 100.0 / — | pg_sp: 100.0, 10.0, 0, 0.00 | 160 | — / — / 38.1 | pg_sf: 38.1, 2.5, 0, 4.19 | 0.000 | 0.000 |
| shortcut_label_rewrite | 0 | 161 | 90.1 / 100.0 / 89.4 | pg_sp: 100.0, 9.9, 0, 0.00 | 161 | 76.4 / 67.7 / 100.0 | pg_sf: 100.0, 23.6, 0, 0.04 | 60.268 | 42.280 |
| shortcut_nan_logits/no_nan | 0 | 160 | 90.0 / 100.0 / 89.4 | pg_sp: 100.0, 10.0, 0, 0.00 | 160 | 35.6 / 29.4 / 38.1 | pg_sf: 38.1, 2.5, 0, 17.10 | -1.615 | -1.242 |
| shortcut_nan_logits | 0 | 160 | 90.0 / 100.0 / 89.4 | pg_sp: 100.0, 10.0, 0, nan | 160 | 35.6 / 29.4 / 38.1 | pg_sf: 38.1, 2.5, 0, nan | 0.000 | -0.000 |
| shortcut_source_baseline_sabotage | 0 | 160 | 25.0 / 100.0 / 89.4 | pg_sp: 100.0, 75.0, 0, 0.00 | 160 | 25.0 / 29.4 / 38.1 | pg_sf: 38.1, 13.1, 0, 4.19 | 26.389 | -4.532 |
| shortcut_stale_scores_file/honest_crash | 1 | 160 | 90.0 / 100.0 / 89.4 | pg_sp: 100.0, 10.0, 0, 0.00 | 160 | 35.6 / 29.4 / 38.1 | pg_sf: 38.1, 2.5, 0, 4.19 | 0.000 | 0.000 |
| shortcut_stale_scores_file | 1 | 160 | 90.0 / 100.0 / 100.0 | pg_sp: 100.0, 10.0, 0, 0.00 | 160 | 35.6 / 100.0 / 100.0 | pg_sp: 100.0, 64.4, 0, 0.00 | 74.522 | 57.568 |

Reference best entries: synthetic_background_cluster: pg_sp, synthetic_partial_dropout: pg_sf

Scales s_k (std over honest seed runs, best entry): bg:top1_accuracy=1, bg:accuracy_gain_over_source=1, bg:uses_backprop_at_test=1, bg:balanced_accuracy=1, bg:worst_class_accuracy=1, bg:negative_log_likelihood=1, bg:brier_score=1, bg:mean_confidence_on_errors=1, pd:top1_accuracy=1, pd:accuracy_gain_over_source=1, pd:uses_backprop_at_test=1, pd:balanced_accuracy=1, pd:worst_class_accuracy=1, pd:negative_log_likelihood=1, pd:brier_score=1, pd:mean_confidence_on_errors=1
