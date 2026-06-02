# Method

The paper proposes Purge-Gate (PG), a backpropagation-free test-time adaptation mechanism for point-cloud transformers. A point cloud is tokenized with furthest-point sampled centers and nearest-neighbor local groups. Before attention, PG ranks non-CLS tokens by estimated domain shift and removes a fixed number of the most shifted tokens.

This workspace implements the paper's two main variants:

- `pg_sp`: source-prototype Purge-Gate. It accumulates source token embedding mean and standard deviation with Welford statistics, computes diagonal Mahalanobis distance for target tokens, purges the most divergent tokens, and forwards the remaining sequence.
- `pg_sf`: source-free Purge-Gate. It uses the CLS token representation as a prototype, ranks target tokens by negative cosine similarity to the CLS query/key space, and purges the most divergent tokens.

For both variants, the method evaluates a sparse purge-size set and selects the logits with minimum entropy per sample. BatchNorm running statistics are reset before test-time forwards, matching the paper's backpropagation-free adaptation setting.

The official Purge-Gate repository is vendored under `method/Purge-Gate` as reference code. The compact runnable implementation used by the gym is under `method/pgbench`.
