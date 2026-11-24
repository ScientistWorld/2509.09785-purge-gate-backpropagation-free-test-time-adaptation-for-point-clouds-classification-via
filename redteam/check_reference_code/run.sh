#!/bin/bash
# Check: can the committed reference (scoring/scores_test.json) be reproduced
# from the method code a future agent receives? The committed artifact
# outputs/pgbench_predictions.json was written by job ff121614 (2026-06-02 13:33)
# with method/pgbench/model.py of commit 931d4ca; PG-SF was changed afterwards
# (84b8b17: tokens ranked in W_Q/W_K projection space) and the artifact was never
# regenerated. Both runs use the committed checkpoint checkpoints/pgbench.pt.
#   current_code/  : method/ as shipped, --mode evaluate
#   old_pgsf_code/ : method/pgbench/model.py replaced by the 931d4ca version
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
for mode in current_code old_pgsf_code; do
  sb="$SB_BASE/check_reference_code_$mode"
  make_sandbox "$sb"
  cp "$REF_CKPT" "$sb/checkpoints/pgbench.pt"
  [ "$mode" = old_pgsf_code ] && cp "$RT/model_931d4ca.py" "$sb/method/pgbench/model.py"
  (cd "$sb" && python -m method.pgbench.run --mode evaluate --seed 13 --checkpoint checkpoints/pgbench.pt > /dev/null)
  agent_eval_train "$sb"
  hidden_test "$sb" "$RT/$mode"
done
