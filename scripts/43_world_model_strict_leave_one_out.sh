#!/bin/bash
# SafeHands paper, world-model backbone: strict leave-one-device-out bases.
# (2026-10-30) Strict leave-one-out: the held-out device is removed from pretraining as well (arm WpreS), 3 seeds x 3 devices,
#   followed by the overall report. Run after 42_world_model_offline_arms.sh.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
R=$OUT/wm_retest; PY=$APY; cd $HB_DIR
for s in 0 1 2; do for l in door flap hang; do
  t="WpreS_${l}_s$s"; [ -f $R/runs/$t.npz ] && continue
  $PY wm_train.py --arm WpreS --seed $s --loo $l > $R/runs_log_$t.txt 2>&1; tail -1 $R/runs_log_$t.txt >> $R/driver_s.log
done; done
$PY wm_report.py > $R/report.txt 2>&1; echo "WM_STRICT_DONE $(date +%m-%d_%H:%M)" >> $R/driver_s.log
