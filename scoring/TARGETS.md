# Targets

Optimize top-1 accuracy on:

- `synthetic_uniform_noise`
- `synthetic_background_cluster`
- `synthetic_partial_dropout`

For every experiment, also report the gain over `source_only` and keep `uses_backprop_at_test` at 0 for methods claiming Purge-Gate-style adaptation.
