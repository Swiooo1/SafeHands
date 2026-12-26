#!/bin/bash
# SafeHands paper, world-model backbone: offline upper bound of deployment-time adaptation (which modules C2 should update).
# (2026-10-31) On the strict leave-one-out base WpreS+E, run a deployment-style update from the training samples of the new device
#   only: readout head only (ro) / + last fusion layer (last) / + rollout modules (roll) x data fraction x LwF weight.
#   Results: $OUT/wm_retest/adapt/*.json and driver_adapt.log. Run after 44_world_model_readout_bases.sh.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
R=$OUT/wm_retest; PY=$APY; cd $HB_DIR
run() { f="$R/adapt/WpreS+E_${2}_s${1}_${3}_f${4}_l${5}.json"; [ -f "$f" ] || $PY wm_train.py --arm WpreS+E --seed $1 --loo $2 --adapt $3 --frac $4 --lwf $5 2>&1 | grep ADAPT_DONE >> $R/driver_adapt.log; }
for s in 0 1 2; do for l in door flap hang; do for m in ro last roll; do for f in 1.0 0.25; do run $s $l $m $f 1.0; done; done; for m in last roll; do run $s $l $m 1.0 0; done; done; done
echo "WM_ADAPT_DONE $(date +%m-%d_%H:%M)" >> $R/driver_adapt.log
