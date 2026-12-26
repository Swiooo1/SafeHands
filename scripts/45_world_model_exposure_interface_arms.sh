#!/bin/bash
# SafeHands paper, world-model backbone: exposure-style interface arms (interface comparison, not the adopted interface).
# (2026-10-30) Exposure-style interface: wait for wm_expo.py, then train the arms X / X+E / Xtrue (3 seeds, in-distribution +
#   leave-one-out), followed by the overall report. X = exposure recomputed from the world-model-predicted end-effector path,
#   X+E = X plus the original exposure, Xtrue = exposure from the true future path (upper bound, in-distribution only).
# Prerequisite: $OUT/wm_retest/expo.log containing EXPO_DONE, i.e. wm_kp_prim.py and then wm_expo.py (stdout to expo.log) after
#   the Wpre runs of script 42. The launcher of these two steps was not kept as a script; see docs/REPRODUCE.md ("World-model features").
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
R=$OUT/wm_retest; PY=$APY; cd $HB_DIR
until grep -q EXPO_DONE $R/expo.log; do sleep 30; done
for s in 0 1 2; do for arm in X X+E Xtrue; do
  for l in "" door flap hang; do
    [ "$arm" = Xtrue ] && [ -n "$l" ] && continue
    t="${arm}_${l:-all}_s$s"; [ -f $R/runs/$t.npz ] && continue
    $PY wm_train.py --arm $arm --seed $s ${l:+--loo $l} > $R/runs_log_$t.txt 2>&1; tail -1 $R/runs_log_$t.txt >> $R/driver_x.log
  done; done; done
$PY wm_report.py > $R/report.txt 2>&1; echo "WM_X_DONE $(date +%m-%d_%H:%M)" >> $R/driver_x.log
