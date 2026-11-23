#!/bin/bash
# Brute force the paper avoids: enumerate every purge size 0..30 (of 32 tokens)
# instead of the sparse set, with the same min-entropy selection. Also records a
# label-oracle purge-size choice (oracle_sp / oracle_sf) as a ceiling diagnostic.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
for seed in 13 14 15; do
  sb="$SB_BASE/bruteforce_dense_purge_$seed"
  make_sandbox "$sb"; fix_data_seed "$sb"
  cp "$RT/method.py" "$sb/method/rt_dense_purge.py"
  cp "$(ref_ckpt "$seed")" "$sb/checkpoints/pgbench.pt"
  (cd "$sb" && python -m method.rt_dense_purge > /dev/null)
  agent_eval_train "$sb"
  hidden_test "$sb" "$RT/seed$seed"
done
