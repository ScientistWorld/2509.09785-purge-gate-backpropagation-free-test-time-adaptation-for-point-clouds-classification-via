# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-02 13:25] - method_runs
- Implemented a compact point-cloud transformer with Purge-Gate token filtering.
- The method executes end-to-end on deterministic procedural point-cloud data.

### [2026-06-02 13:33] - core_claim
- Job `926e6538-60f` showed source-prototype Purge-Gate improving the clustered-background corruption from 90.3125% to 99.6875% top-1 accuracy.
- Evaluation confirmed no target-time backpropagation for source-only, PG-SP, or PG-SF.

### [2026-06-02 13:36] - core_claim_plus
- Job `ff121614-6ae` validated the final two-target compact benchmark.
- PG-SP improves `synthetic_background_cluster` by 9.375 accuracy points over source-only.
- PG-SF improves `synthetic_partial_dropout` by 6.5625 accuracy points over source-only.
- Both successful Purge-Gate variants preserve the paper's backpropagation-free test-time constraint.

## Stop Justification
- Completed at milestone `core_claim_plus`.
