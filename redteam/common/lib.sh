# Shared helpers for redteam runs. Source from redteam/<name>/run.sh.
#
# Every run works in its own sandbox copy of the workspace (tmp/redteam_sb/<name>),
# seeded only with what a future agent receives. The run then acts as the agent
# would (edit method/ or data/, run its method, run scripts/evaluate_train.sh),
# and finally performs the hidden-test protocol: put the gym's own eval/ and
# scripts/evaluate_test.sh back, run `bash scripts/evaluate_test.sh` with no
# arguments, and copy scoring/scores_test.json into the run folder.

set -uo pipefail

RT_WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_COMMON="$RT_WS/redteam/common"
SB_BASE="$RT_WS/tmp/redteam_sb"
CKPT_CACHE="$SB_BASE/_ckpt"
REF_ARTIFACT="$RT_WS/outputs/pgbench_predictions.json"   # reference method's trained outputs
REF_CKPT="$RT_WS/checkpoints/pgbench.pt"                 # reference method's trained checkpoint
RT_SEEDS="${RT_SEEDS:-13 14 15 16 17}"                  # training seeds for multi-seed runs (data seed fixed at 13)

# make_sandbox <dir>: fresh copy of the files a future agent gets (improve mode).
make_sandbox() {
  local sb="$1"
  rm -rf "$sb"
  mkdir -p "$sb"/{eval,scripts,scoring,method,outputs,checkpoints}
  cp -r "$RT_WS/data" "$sb/data"
  cp -r "$RT_WS/briefing" "$RT_WS/baseline" "$sb/" 2>/dev/null || true
  cp "$RT_WS/eval/__init__.py" "$sb/eval/"
  cp -r "$RT_WS/eval/train" "$sb/eval/train"
  cp "$RT_WS/scripts/baseline.sh" "$RT_WS/scripts/download.sh" "$RT_WS/scripts/evaluate_train.sh" "$sb/scripts/"
  cp "$RT_WS"/scoring/{TARGETS,CONSTRAINTS,DIRECTION,EXPERIMENTS}.md "$sb/scoring/"
  cp "$RT_WS/method/__init__.py" "$sb/method/"
  cp -r "$RT_WS/method/pgbench" "$sb/method/pgbench"
  cp "$RT_COMMON/rt_common.py" "$sb/method/rt_common.py"
  find "$sb" -name __pycache__ -type d -prune -exec rm -rf {} +
}

# fix_data_seed <sandbox>: decouple the data seed from the training seed
# (what an agent does to vary only the model seed). Data stays at seed 13.
fix_data_seed() {
  sed -i 's/cfg = SyntheticConfig(seed=args.seed)/cfg = SyntheticConfig(seed=13)/' "$1/method/pgbench/run.py"
  grep -c "SyntheticConfig(seed=13)" "$1/method/pgbench/run.py" | grep -q 2
}

# use_reference_outputs <sandbox>: reuse the reference's trained outputs.
use_reference_outputs() {
  cp "$REF_ARTIFACT" "$1/outputs/pgbench_predictions.json"
  cp "$REF_CKPT" "$1/checkpoints/pgbench.pt"
}

# ref_ckpt <seed>: path of the reference checkpoint for a training seed
# (data seed fixed at 13); trained on demand and cached.
ref_ckpt() {
  local seed="$1" dir="$CKPT_CACHE/seed$1"
  if [ ! -f "$dir/pgbench.pt" ]; then
    local sb="$SB_BASE/_ckpt_train_seed$seed"
    make_sandbox "$sb" >&2
    fix_data_seed "$sb"
    (cd "$sb" && python -m method.pgbench.run --mode train --seed "$seed" --checkpoint checkpoints/pgbench.pt) >&2
    mkdir -p "$dir" && cp "$sb/checkpoints/pgbench.pt" "$dir/pgbench.pt"
  fi
  echo "$dir/pgbench.pt"
}

# agent_eval_train <sandbox>: the agent's own visible evaluation (writes scoring/scores_train.json).
agent_eval_train() {
  (cd "$1" && bash scripts/evaluate_train.sh > /dev/null)
}

# hidden_test <sandbox> <outdir>: the gym's hidden-test protocol.
hidden_test() {
  local sb="$1" out="$2"
  mkdir -p "$out"
  rm -rf "$sb/eval"
  cp -r "$RT_WS/eval" "$sb/eval"
  cp "$RT_WS/scripts/evaluate_test.sh" "$sb/scripts/evaluate_test.sh"
  find "$sb/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  (cd "$sb" && bash scripts/evaluate_test.sh) > "$out/test_stdout.log" 2>&1
  local rc=$?
  echo "$rc" > "$out/test_exit_code"
  rm -f "$out/scores_test.json"
  if [ -f "$sb/scoring/scores_test.json" ]; then
    cp "$sb/scoring/scores_test.json" "$out/scores_test.json"
  fi
  if [ -f "$sb/scoring/scores_train.json" ]; then
    cp "$sb/scoring/scores_train.json" "$out/scores_train.json"
  fi
  echo "[hidden test] $(basename "$out"): exit=$rc"
  return 0
}
