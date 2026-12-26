#!/bin/bash
# SafeHands paper, C2 T-A3 frozen references.
# Runs the frozen leave-one-out head (loo) and the frozen full head (full), without online learning, on exactly the
# 195 seeds of T-A3 so that every online-learning episode has a paired frozen counterpart.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# (2026-10-22) paired frozen references for T-A3: leave-one-out head (loo) and full head (full) frozen, no online learning, run on exactly the same 195 seeds as T-A3 (9800+100s+e, s=0..2, e=0..64) for per-episode pairing.
O=$OUT/c2_online/TA3_frozen; mkdir -p $O; cd $HB_DIR
ENV="REC_IMAGES=0 EGH_HB=clear EGH_NOSLOW=1 PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h PRIM_OCC=$OUT/c2/occ_memory_t400.npz PRIM_DEV=hang HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 SWEEP=1 SWEEP_P=1 HANG_UNDER=1 SWEEP_MODE=hang SWEEP_X=0.06 HANG_Y=0.105 HANG_L=0.08 HANG_ZB=0.08 HANG_THMAX=90 SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.05 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=80 SWEEP_TRIG_REFR=400 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
one() { local arm=$1 sd=$2; local D=$O/$arm; mkdir -p $D; [ -f $D/hang_trig_0$sd.npz ] && return
  local H=$OUT/c2/heads_rt400f; [ $arm = loo ] && H=${H}_loo
  env $ENV $APY collect_safety_v4.py --out $D --tag hang_trig --seeds $sd 1 --port $((5657 + sd % 2)) --reflex-p 0 --layer egh --egh-heads $H >> $D/log.txt 2>&1 < /dev/null; }
export -f one; export ENV APY O
for arm in loo full; do for s in 0 1 2; do for ((e=0; e<65; e++)); do echo "$arm $((9800 + 100 * s + e))"; done; done; done | xargs -P ${P:-4} -L 1 bash -c 'one $0 $1'
echo "FROZEN_DONE $(date +%m-%d_%H:%M)" >> $O/ALL_DONE
