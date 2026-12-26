#!/bin/bash
# SafeHands paper, hazard-head dataset chain (C2, round 2).
# Builds the hazard-head dataset from all 306 perceived episodes (trigger / dwell / dormant schedules), runs the
# offline hazard-head comparison (c2_heads.py) and the new-device online learning curve (c2_newdev.py).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# (2026-10-15) C2 round 2: all 306 episodes (trigger/dwell/dormant) -> dataset -> offline hazard-head comparison -> new-device online learning curve (c2_newdev.py)
C=$OUT/c2; L=$C/chain2.log; mkdir -p $C; cd $HB_DIR
nice -n 10 $APY c2_dataset.py --perc $OUT/c2_perc --out $C/dataset_all.npz > $C/dataset_all.log 2>&1; echo "dataset exit $? $(tail -1 $C/dataset_all.log)" >> $L
nice -n 10 $APY c2_heads.py --data $C/dataset_all.npz --out $C/heads_all > $C/heads_all.log 2>&1; echo "heads exit $?" >> $L; grep -v DONE $C/heads_all.log >> $L
[ -f c2_newdev.py ] && nice -n 10 $APY c2_newdev.py --data $C/dataset_all.npz --out $C/newdev.json > $C/newdev.log 2>&1; echo "newdev exit $?" >> $L; tail -20 $C/newdev.log >> $L
echo C2_ROUND2_DONE >> $L
