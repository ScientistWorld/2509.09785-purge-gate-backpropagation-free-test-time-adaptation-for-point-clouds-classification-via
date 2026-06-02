# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-02 13:43] - core_claim_plus
- Audited the continuation workspace and confirmed the implementation is a paper-identifiable Purge-Gate reproduction rather than a surrogate.
- Fixed `scoring/reference.json` to include paper-reported main-table summaries alongside the compact scored targets.
- Kept the milestone at `core_claim_plus` because the compact benchmark still demonstrates the core claim on two target settings.

### [2026-06-02 00:00] - core_claim_plus
- Verified the compact Purge-Gate reproduction across two scored target settings.
- PG-SP improves background-cluster accuracy without test-time backpropagation; PG-SF improves partial-dropout accuracy without test-time backpropagation.
- `scripts/evaluate.sh` reads prediction artifacts and `python validate.py --compare` passes.

## Stop Justification
- Completed at milestone `core_claim_plus` on a compact procedural benchmark. Full paper-scale ModelNet40-C, ShapeNet-C, and ScanObjectNN-C runs remain unreproduced.
