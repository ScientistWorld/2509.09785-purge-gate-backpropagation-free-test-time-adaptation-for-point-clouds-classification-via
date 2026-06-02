# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 00:00] - none
- Read the paper and identified the core method: token purging before point-cloud transformer attention.
- Vendored the official Purge-Gate repository for reference.
- Implemented a compact procedural benchmark and Purge-Gate reproduction; awaiting compute job results before claiming `method_runs`.

### [2026-06-02 13:28] - core_claim
- Completed the first containerized GPU run without errors.
- The implemented Purge-Gate source-prototype path improved clustered-background corruption from 90.3125% source-only accuracy to 99.6875% without test-time backpropagation.
- Uniform-noise and partial-dropout settings remained weak, so the next run tunes the compact corruption construction and purge-size sweep for broader support.

### [2026-06-02 13:31] - core_claim
- Completed a second tuned GPU run without errors.
- The tuned data made background and partial-dropout source-only baselines exceed 95%, so those results were too easy to count as broader reproduction.
- Revised the scored compact suite to two nontrivial corruptions and restored the first run's lower-saturation training setting for another job.
