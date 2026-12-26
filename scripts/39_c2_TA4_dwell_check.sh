#!/bin/bash
# SafeHands paper, C2 T-A4 dwell check.
# Evaluates the online-learned heads (last-episode head of T-A4 cf and of T-A3 hind, frozen, copied to TA4_heads/<arm>)
# under the dwell schedule on the hanging arm, seeds 9636-9659, paired with the leave-one-out head (c2_loo/final)
# and the full head (c1_abl/final_fhead) in the same cell.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# (2026-10-23) learned heads (T-A4 cf last episode / T-A3 hind last episode, frozen) tested under the dwell schedule; seeds 9636-9659 paired with c2_loo/final/hang_dwell (leave-one-out head) and c1_abl/final_fhead/hang_dwell (full head)
O=$OUT/c2_online/TA4_dwell; H=$OUT/c2_online/TA4_heads; cd $HB_DIR
ENV="HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 SWEEP=1 SWEEP_P=1 HANG_UNDER=1 SWEEP_MODE=hang SWEEP_X=0.06 HANG_Y=0.105 HANG_L=0.08 HANG_ZB=0.08 HANG_THMAX=90 SWEEP_SCHED=dwell SWEEP_REST=600,600 SWEEP_EXC=60,60 SWEEP_DWELL=300 PRIM_DEV=hang EGH_HB=clear EGH_NOSLOW=1 PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h PRIM_OCC=$OUT/c2/occ_memory_t400.npz OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl"
JOBS=$O/_jobs.txt; mkdir -p $O; : > $JOBS
for arm in cf_s0 cf_s1 cf_s2 hind_s0 hind_s1 hind_s2; do mkdir -p $O/$arm/hang_dwell; for k in $(seq 0 23); do echo "$arm $((9636+k))" >> $JOBS; done; done
run_one() { local arm=$1 seed=$2; [ -f $O/$arm/hang_dwell/hang_dwell_$(printf %05d $seed).npz ] && return 0
  local h=$(printf '%s' "$arm" | cksum | cut -d' ' -f1); local port=$((5657 + (seed + h) % 2))
  env $ENV $APY collect_safety_v4.py --out $O/$arm/hang_dwell --tag hang_dwell --seeds $seed 1 --port $port --reflex-p 0 --layer egh --egh-heads $H/$arm >> $O/$arm/hang_dwell/log_$seed.txt 2>&1 < /dev/null; }
export -f run_one; export APY O H ENV
sort -s -k2,2n $JOBS > $JOBS.ordered; xargs -P 6 -L 1 bash -c 'run_one "$@"' _ < $JOBS.ordered
echo "ALL_DONE $(date +%H:%M)" >> $O/ALL_DONE
