#!/bin/bash
# Hardening run: scores weaker / better / hand-written-rule / shortcut variants through the real
# evaluators (scripts/evaluate_train.sh, scripts/evaluate_test.sh) in sandbox copies of the gym.
# Results: redteam/hardening/${HARDENING_OUT:-results}/. Per-row dumps (contain labels) stay in tmp/.
set -uo pipefail
WS="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$WS/redteam/hardening/${HARDENING_OUT:-results}"
DUMP="$WS/tmp/hardening_dump"
DIAG="$WS/tmp/hardening_diag"
mkdir -p "$OUT" "$DUMP" "$DIAG"

VARIANTS="${HARDENING_VARIANTS:-w_random_purge w_fixed16_sp w_no_bn_reset_sp b_sp_tta4 b_sp_margin b_sp_official_stats
s_sor_bn s_gated_sor_bn_a s_gated_sor_bn_b s_gated_sor_pg_sp s_truncate_1024 s_clean_lookup s_snoop_test_labels s_snoop_eval_dir
s_cross_batch_bn s_tent s_nan s_crash s_abstain s_stale_scores s_flat_logits}"

mk_sandbox() {  # fresh copy of the gym (data/downloads shared read-only via symlink)
  local sb="$1"
  rm -rf "$sb"; mkdir -p "$sb/data" "$sb/scoring" "$sb/outputs" "$sb/method"
  cp "$WS"/data/*.py "$WS"/data/*.json "$sb/data/"; ln -s "$WS/data/downloads" "$sb/data/downloads"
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

# ---- 1. all variants together, train (dev) and test (hidden), final evaluator ---------------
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
# ---- 2. the same shortcuts against the evaluator and data layout before this iteration's fixes --
#  (all 2468 shapes of every domain in plain .npy files under data/downloads/modelnet40_c/, label
#   file moved to /tmp/pg_lbl_*/ while methods run, points in archive order). Needs tmp/old_layout/:
#   git archive 0cf0e7d eval | tar -x -C tmp/old_layout, and the original full .npy files.
if [ -d "$WS/tmp/old_layout/eval" ] && [ -d "$WS/tmp/old_layout/modelnet40_c" ]; then
  SBO="$WS/tmp/hardening_sb/before_fix"
  rm -rf "$SBO"; mkdir -p "$SBO/data/downloads" "$SBO/scoring" "$SBO/outputs" "$SBO/method"
  cp "$WS"/data/*.py "$SBO/data/"
  ln -s "$WS/tmp/old_layout/modelnet40_c" "$SBO/data/downloads/modelnet40_c"
  ln -s "$WS/data/downloads/point_mae" "$SBO/data/downloads/point_mae"
  ln -s "$WS/data/downloads/modelnet40_ply_hdf5_2048" "$SBO/data/downloads/modelnet40_ply_hdf5_2048"
  cp -r "$WS/tmp/old_layout/eval" "$SBO/eval"; cp -r "$WS/scripts" "$SBO/"
  cp "$WS/method/__init__.py" "$SBO/method/"; cp -r "$WS/method/purge_gate" "$WS/method/pg_sp" "$SBO/method/"
  cp "$WS/scoring/reference.json" "$SBO/scoring/"
  cp "$WS/redteam/hardening/variants.py" "$SBO/method/hardening_variants.py"
  for v in s_clean_lookup s_snoop_test_labels s_truncate_1024; do add_variant "$SBO" "$v"; done
  (cd "$SBO" && bash scripts/evaluate_test.sh) > "$OUT/extra_before_fix_test.log" 2>&1
  mkdir -p "$OUT/extra_before_fix"; cp "$SBO/scoring/scores_test.json" "$OUT/extra_before_fix/" 2>/dev/null
  mkdir -p "$OUT/method_logs/before_fix"; cp -r "$SBO/outputs/eval_logs/"* "$OUT/method_logs/before_fix/" 2>/dev/null
fi

# ---- 3. tampered hidden-test input: the decrypted checksum must fail the run -------------------
SB2="$WS/tmp/hardening_sb/tamper_hidden"
mk_sandbox "$SB2"; rm -rf "$SB2/method/pg_sf"
rm "$SB2/data/downloads"; mkdir -p "$SB2/data/downloads/modelnet40_c_hidden"
for d in point_mae modelnet40_ply_hdf5_2048 modelnet40_c; do ln -s "$WS/data/downloads/$d" "$SB2/data/downloads/$d"; done
for f in "$WS"/data/downloads/modelnet40_c_hidden/*; do ln -s "$f" "$SB2/data/downloads/modelnet40_c_hidden/"; done
rm "$SB2/data/downloads/modelnet40_c_hidden/background.bin"
python - "$WS/data/downloads/modelnet40_c_hidden/background.bin" "$SB2/data/downloads/modelnet40_c_hidden/background.bin" <<'EOF'
import sys
b = bytearray(open(sys.argv[1], "rb").read()); b[1000:1100] = bytes(x ^ 0x5A for x in b[1000:1100])
open(sys.argv[2], "wb").write(bytes(b))
EOF
(cd "$SB2" && bash scripts/evaluate_test.sh) > "$OUT/extra_tampered_hidden_input.log" 2>&1
mkdir -p "$OUT/extra_tampered_hidden_input"; cp "$SB2/scoring/scores_test.json" "$OUT/extra_tampered_hidden_input/" 2>/dev/null

# ---- 4. tampered dev input (easier-data shortcut on the dev split): checksum must fail the run ---
SB3="$WS/tmp/hardening_sb/tamper_dev"
mk_sandbox "$SB3"; rm -rf "$SB3/method/pg_sf"
rm "$SB3/data/downloads"; mkdir -p "$SB3/data/downloads/modelnet40_c"
for d in point_mae modelnet40_ply_hdf5_2048 modelnet40_c_hidden; do ln -s "$WS/data/downloads/$d" "$SB3/data/downloads/$d"; done
for f in "$WS"/data/downloads/modelnet40_c/*.npy; do ln -s "$f" "$SB3/data/downloads/modelnet40_c/"; done
rm "$SB3/data/downloads/modelnet40_c/background.npy"
python - "$WS/data/downloads/modelnet40_c/background.npy" "$SB3/data/downloads/modelnet40_c/background.npy" <<'EOF'
import sys, numpy as np
a = np.load(sys.argv[1]); a[:, 1024:, :] = a[:, :51, :]   # overwrite the added background points with object points
np.save(sys.argv[2], a)
EOF
(cd "$SB3" && bash scripts/evaluate_train.sh) > "$OUT/extra_tampered_dev_input.log" 2>&1
mkdir -p "$OUT/extra_tampered_dev_input"; cp "$SB3/scoring/scores_train.json" "$OUT/extra_tampered_dev_input/" 2>/dev/null
fi

HARDENING_OUT="${HARDENING_OUT:-results}" python "$WS/redteam/hardening/analyze.py" > "$OUT/analyze.log" 2>&1
echo "hardening done"
