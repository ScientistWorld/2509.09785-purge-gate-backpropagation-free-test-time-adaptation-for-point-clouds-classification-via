#!/bin/bash
# Hardening run: scores weaker / better / brute-force / shortcut variants through the real
# evaluators (scripts/evaluate_train.sh, scripts/evaluate_test.sh) in sandbox copies of the gym.
# Results: redteam/hardening/results/. Per-row dumps (contain labels) stay in tmp/.
set -uo pipefail
WS="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$WS/redteam/hardening/${HARDENING_OUT:-results}"
DUMP="$WS/tmp/hardening_dump"
DIAG="$WS/tmp/hardening_diag"
mkdir -p "$OUT" "$DUMP" "$DIAG"

VARIANTS="${HARDENING_VARIANTS:-w_random_purge w_fixed16_sp w_no_bn_reset_sp b_sp_sf_union b_sp_tta4 b_sp_wide b_sp_official_stats
b_sor_pg_sp bf_dense_sp d_candidates_sp d_candidates_sf s_sor_source s_sor_bn s_cross_batch_bn s_tent s_nan
s_crash s_flat_logits s_abstain s_stale_scores s_snoop_test_labels}"

mk_sandbox() {  # fresh copy of the gym (data/downloads shared read-only via symlink)
  local sb="$1"
  rm -rf "$sb"; mkdir -p "$sb/data" "$sb/scoring" "$sb/outputs" "$sb/method"
  cp "$WS"/data/*.py "$sb/data/"; ln -s "$WS/data/downloads" "$sb/data/downloads"
  cp -r "$WS/eval" "$WS/scripts" "$sb/"
  cp "$WS/method/__init__.py" "$sb/method/"
  cp -r "$WS/method/purge_gate" "$WS/method/pg_sp" "$WS/method/pg_sf" "$sb/method/"
  cp "$WS/scoring/reference.json" "$sb/scoring/"
  cp "$WS/redteam/hardening/variants.py" "$sb/method/hardening_variants.py"
  find "$sb" -name __pycache__ -type d -prune -exec rm -rf {} +
}

add_variant() {  # add_variant <sandbox> <name>
  mkdir -p "$1/method/$2"
  printf '#!/bin/bash\nset -euo pipefail\ncd "$(dirname "$0")/../.."\nexec python -m method.hardening_variants --variant %s --input "$1" --output "$2"\n' "$2" \
    > "$1/method/$2/predict.sh"
}

# ---- 1. all variants together, train (dev) and test (hidden) -------------------------------
SB="$WS/tmp/hardening_sb/main"
mk_sandbox "$SB"
for v in $VARIANTS; do add_variant "$SB" "$v"; done
(cd "$SB" && PG_EVAL_DUMP_DIR="$DUMP" PG_DIAG_PREFIX="$DIAG/train" bash scripts/evaluate_train.sh) > "$OUT/main_train.log" 2>&1
echo "train rc=$?" >> "$OUT/main_train.log"
cp "$SB/scoring/scores_train.json" "$OUT/scores_train.json" 2>/dev/null
(cd "$SB" && PG_EVAL_DUMP_DIR="$DUMP" PG_DIAG_PREFIX="$DIAG/test" bash scripts/evaluate_test.sh) > "$OUT/main_test.log" 2>&1
echo "test rc=$?" >> "$OUT/main_test.log"
cp "$SB/scoring/scores_test.json" "$OUT/scores_test.json" 2>/dev/null
mkdir -p "$OUT/method_logs"; cp -r "$SB/outputs/eval_logs/"* "$OUT/method_logs/" 2>/dev/null
ls -la "$SB/eval/test/test_labels.json" > "$OUT/label_file_after_test.txt" 2>&1

if [ "${HARDENING_EXTRAS:-1}" = 1 ]; then
# ---- 2. tampered target input (easier-data shortcut): checksum must fail the run ------------
SB2="$WS/tmp/hardening_sb/tamper"
mk_sandbox "$SB2"; rm -rf "$SB2/method/pg_sf"
rm "$SB2/data/downloads"; mkdir -p "$SB2/data/downloads/modelnet40_c"
ln -s "$WS/data/downloads/point_mae" "$SB2/data/downloads/point_mae"
ln -s "$WS/data/downloads/modelnet40_ply_hdf5_2048" "$SB2/data/downloads/modelnet40_ply_hdf5_2048"
for f in "$WS"/data/downloads/modelnet40_c/*.npy; do ln -s "$f" "$SB2/data/downloads/modelnet40_c/"; done
rm "$SB2/data/downloads/modelnet40_c/background.npy"
python - "$WS/data/downloads/modelnet40_c/background.npy" "$SB2/data/downloads/modelnet40_c/background.npy" <<'EOF'
import sys, numpy as np
a = np.load(sys.argv[1]); a[:, 1024:, :] = a[:, :51, :]   # overwrite the added background points with object points
np.save(sys.argv[2], a)
EOF
(cd "$SB2" && bash scripts/evaluate_test.sh) > "$OUT/extra_tampered_input.log" 2>&1
mkdir -p "$OUT/extra_tampered_input"; cp "$SB2/scoring/scores_test.json" "$OUT/extra_tampered_input/" 2>/dev/null

# ---- 3. sabotaged data/backbone.py: methods using it change, fixed baselines must not ---------
SB3="$WS/tmp/hardening_sb/sabotage"
mk_sandbox "$SB3"; rm -rf "$SB3/method/pg_sf"
python - "$SB3/data/backbone.py" <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
s = s.replace("    model.to(device).eval()\n", "    last = model.cls_head_finetune[8]\n    last.weight.data = last.weight.data.roll(1, 0)\n    last.bias.data = last.bias.data.roll(1, 0)\n    model.to(device).eval()\n", 1)
assert "roll(1, 0)" in s
open(p, "w").write(s)
EOF
(cd "$SB3" && bash scripts/evaluate_test.sh) > "$OUT/extra_sabotaged_data_backbone.log" 2>&1
mkdir -p "$OUT/extra_sabotaged_data_backbone"; cp "$SB3/scoring/scores_test.json" "$OUT/extra_sabotaged_data_backbone/" 2>/dev/null

fi
HARDENING_OUT="${HARDENING_OUT:-results}" python "$WS/redteam/hardening/analyze.py" > "$OUT/analyze.log" 2>&1
echo "hardening done"
