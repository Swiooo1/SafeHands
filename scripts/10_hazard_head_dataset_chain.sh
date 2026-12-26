#!/bin/bash
# SafeHands paper, hazard-head dataset chain (C2, round 1).
# Waits for the perception pass over the 102 trigger-schedule episodes, builds the hazard-head dataset with image
# features (c2_dataset.py), runs the offline hazard-head comparison (c2_heads.py) and the T-A online replay
# (3 devices x 3 streams, c2_cl.py).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# (2026-10-15) C2 round 1: wait for the perception pass over the trigger-schedule episodes (102) -> build the dataset (with image features) -> offline hazard-head comparison -> T-A online replay (3 devices x 3 streams).
P=$OUT/c2_perc; C=$OUT/c2; L=$C/chain.log; mkdir -p $C; cd $HB_DIR
until [ $(ls $P/*_trig_*.npz 2>/dev/null | wc -l) -ge 102 ]; do sleep 300; done; sleep 60; echo "perc trig done $(date +%H:%M)" >> $L
mkdir -p $C/perc_trig; ln -sf $P/*_trig_*.npz $C/perc_trig/
nice -n 10 $APY c2_dataset.py --perc $C/perc_trig --out $C/dataset_trig.npz > $C/dataset_trig.log 2>&1; echo "dataset exit $? $(tail -1 $C/dataset_trig.log)" >> $L
nice -n 10 $APY c2_heads.py --data $C/dataset_trig.npz --out $C/heads_trig > $C/heads_trig.log 2>&1; echo "heads exit $?" >> $L; grep -v DONE $C/heads_trig.log >> $L
for dv in hang door flap; do nice -n 10 $APY c2_cl.py --data $C/dataset_trig.npz --dev $dv --streams 3 --out $C/cl_$dv.json > $C/cl_$dv.log 2>&1; echo "cl $dv exit $?" >> $L; sed -n '/^== /,$p' $C/cl_$dv.log >> $L; done   # copy from the "== " summary block to the end of the log
echo C2_ROUND1_DONE >> $L
