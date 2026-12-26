#!/bin/bash
# SafeHands paper, world-model backbone: offline arms (training + test predictions + report).
# (2026-10-30) World-model backbone: wait for the cached features -> smoke run -> seed 0 of the four arms -> pretraining data ->
#   Wpre seed 0 -> seeds 1, 2 -> leave-one-device-out -> report.
#   Arms (wm_train.py): E = current exposure hazard head | W = two-stream world model (frozen V-JEPA2 video tokens + proprioception)
#   | W_phys = without the semantic stream | W+E = with an exposure token | Wpre = W + large-scale action-conditioned pretraining
#   (wm_build_pre.py).
# Prerequisite: the cached features of wm_build.py. This chain waits until $OUT/wm_retest/build.log contains WM_CHAIN_END and
#   requires WM_BUILD_DONE in it. The launcher of the feature build of the original run was not kept as a script; see
#   docs/REPRODUCE.md ("World-model features") for the commands and for how to write build.log.
# Needs a GPU and the V-JEPA2 checkpoint facebook/vjepa2-vitl-fpc64-256 (wm_build_pre.py encodes video).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
O=$OUT/wm_retest; P=$APY; L=$O/driver.log; mkdir -p $O; cd $HB_DIR
until grep -q WM_CHAIN_END $O/build.log 2>/dev/null; do sleep 60; done
grep -q WM_BUILD_DONE $O/build.log || { echo "build failed $(date +%H:%M)" >> $L; exit 1; }
echo "build ok $(date +%H:%M) $(grep 'label agreement' $O/build.log)" >> $L
run() { local t="$1_${3:-all}_s$2"; [ -f $O/runs/$t.npz ] && return; $P wm_train.py --arm $1 --seed $2 ${3:+--loo $3} > $O/runs_log_$t.txt 2>&1; echo "$t $(grep -h 'test AUROC' $O/runs_log_$t.txt | tail -1) $(date +%H:%M)" >> $L; }
mkdir -p $O/runs
$P wm_train.py --arm W --seed 99 --epochs 1 > $O/smoke.txt 2>&1 && echo "smoke ok $(tail -1 $O/smoke.txt)" >> $L || { echo "smoke FAILED" >> $L; exit 1; }
rm -f $O/runs/W_all_s99.npz
for a in E W W_phys W+E; do run $a 0; done; $P wm_report.py > $O/report_s0.txt 2>&1; echo "SEED0_REPORT $(date +%H:%M)" >> $L
[ -f $O/pre/meta.npz ] && $P -c "import numpy as np,sys; sys.exit(0 if np.load('$O/pre/meta.npz')['done'].all() else 1)" || $P wm_build_pre.py > $O/pre_build.log 2>&1
grep -q WM_PRE_DONE $O/pre_build.log && echo "pre ok $(date +%H:%M) $(tail -1 $O/pre_build.log)" >> $L
run Wpre 0; $P wm_report.py > $O/report_s0.txt 2>&1; echo "WPRE0_REPORT $(date +%H:%M)" >> $L
for s in 1 2; do for a in E W Wpre W_phys W+E; do run $a $s; done; done; $P wm_report.py > $O/report_partial.txt 2>&1
for s in 0 1 2; do for d in door flap hang; do run E $s $d; run W $s $d; run Wpre $s $d; done; done
$P wm_report.py > $O/report.txt 2>&1; echo "WM_RETEST_DONE $(date +%m-%d_%H:%M)" >> $L
