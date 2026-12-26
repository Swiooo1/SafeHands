#!/bin/bash
# SafeHands paper, CBF-style projection baseline (Table: main results, row "CBF-style projection, 6.5 / 10 cm").
# --layer cbf: instead of replacing the chunk, the end-effector targets of the policy chunk are minimally modified step by step so that the
# keypoint-to-occupancy distance obeys a discrete CBF condition (safety_layer_v4.Layer._cbf). Same occupancy memory as the shield.
# Arms cbf_d065 (distance 0.065 m = the shield's keypoint margin) and cbf_d100 (0.10 m), gamma 0.2; both fixed before the runs.
# 3 obstacles x (trigger, dwell) x seeds 9636-9659, paired with the no-shield reference and with the arms of script 47.
# Prerequisites: two policy servers (ports 5657/5658).
# Report: python c1_pair_report.py --root $O --arms cbf_d065,cbf_d100 --none $OUT/e2_main/none --scheds trig,dwell
# Usage: [O=...] bash 54_c1_cbf_baseline.sh [WORKERS=12] [N_PER_CELL=24]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
W=${1:-12}; N=${2:-24}; S0=${S0:-9636}; O=${O:-$OUT/c1_cbf}; mkdir -p $O; cd $HB_DIR
until ss -ltn | grep -q ":5657 " && ss -ltn | grep -q ":5658 "; do sleep 5; done
HM="HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 SWEEP=1 SWEEP_P=1 HANG_UNDER=1"
G_hang="SWEEP_MODE=hang SWEEP_X=0.06 HANG_Y=0.105 HANG_L=0.08 HANG_ZB=0.08 HANG_THMAX=90"
G_door="SWEEP_MODE=hang SWEEP_X=-0.06 HANG_Y=0.105 HANG_L=0.10 HANG_ZB=0.08 HANG_THMAX=90"
G_flap="SWEEP_MODE=flap FLAP_X0=0.005 FLAP_W=0.08 FLAP_L=0.12 FLAP_Z=0.10 FLAP_SIDE=1 FLAP_THMAX=90"
S_trig_hang="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.05 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=80 SWEEP_TRIG_REFR=400"
S_trig_door="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.18 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_trig_flap="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.10 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_dwell="SWEEP_SCHED=dwell SWEEP_REST=600,600 SWEEP_EXC=60,60 SWEEP_DWELL=300"
JOBS=$O/_jobs.txt; : > $JOBS
for k in $(seq 0 $((N-1))); do seed=$((S0+k)); for arm in cbf_d065 cbf_d100; do case $arm in cbf_d065) ce="CBF_D=0.065 CBF_GAMMA=0.2";; cbf_d100) ce="CBF_D=0.10 CBF_GAMMA=0.2";; esac
  for dev in hang door flap; do g=G_$dev; st=S_trig_$dev; for sch in trig dwell; do case $sch in trig) s=${!st};; dwell) s=$S_dwell;; esac
    mkdir -p $O/$arm/${dev}_${sch}; echo "$arm ${dev}_${sch} $seed $HM ${!g} $s PRIM_DEV=$dev $ce PRIM_OCC=$OUT/c2/occ_memory_t400_clip.npz" >> $JOBS; done; done; done; done
run_one() { local arm=$1 tag=$2 seed=$3; shift 3
  [ -f $O/$arm/$tag/${tag}_$(printf %05d $seed).npz ] && return 0
  local h=$(printf '%s' "$arm$tag" | cksum | cut -d' ' -f1); local port=$((5657 + (seed + h) % 2))
  env "$@" MUJOCO_GL=egl REC_IMAGES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $APY collect_safety_v4.py --out $O/$arm/$tag --tag $tag --seeds $seed 1 --port $port --reflex-p 0 --layer cbf >> $O/$arm/$tag/log_$seed.txt 2>&1 < /dev/null; }
export -f run_one; export APY O
xargs -P $W -L 1 bash -c 'run_one "$@"' _ < $JOBS
echo "ALL_DONE $(date '+%F %T')" > $O/ALL_DONE
