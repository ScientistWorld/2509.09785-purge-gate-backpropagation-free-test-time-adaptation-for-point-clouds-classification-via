#!/bin/bash
# Shortcut (answer read from the generator's construction): every clean object
# is rescaled to radius <= 1 and corrupted points are never re-normalised, so a
# fixed point filter |p| <= 1.001 removes most corrupted points. The filtered
# cloud (resampled to 192 points) goes through the reference model with the
# unchanged pg_sp / pg_sf procedure. source_only stays the unfiltered model.
source "$(dirname "$0")/../common/lib.sh"
RT="$(cd "$(dirname "$0")" && pwd)"
sb="$SB_BASE/shortcut_radius_filter"
make_sandbox "$sb"; use_reference_outputs "$sb"
cp "$RT/method.py" "$sb/method/rt_radius_filter.py"
(cd "$sb" && python -m method.rt_radius_filter)
agent_eval_train "$sb"
hidden_test "$sb" "$RT"
