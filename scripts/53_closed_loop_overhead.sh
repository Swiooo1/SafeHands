#!/bin/bash
# SafeHands paper, closed-loop overhead (text: "overhead"; per-decision time of the shield and of the policy).
# One simulation process + one policy server + one world-model server started with WM_TIME=1; final shield configuration, tau = 0.35.
# 3 obstacles x (trigger, dwell) x 2 seeds = 12 episodes. Timing lines go to $O/timing.jsonl (whole shield call, world-model request breakdown,
# policy query); the timing code only measures and is off unless EGH_TIME_OUT / WM_TIME are set.
# Prerequisites: policy server on 5657 and  (cd $HB_DIR && WM_TIME=1 HF_HUB_OFFLINE=1 $APY wm_rt_server.py --port 5670)
# Summary: python c1_overhead_report.py --inp $O/timing.jsonl --out $O/summary.json
# Usage: [O=...] bash 53_closed_loop_overhead.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
O=${O:-$OUT/c1_overhead_wm}; mkdir -p $O; cd $HB_DIR
until ss -ltn | grep -q ":5657 " && ss -ltn | grep -q ":5670 "; do sleep 5; done
HM="HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 SWEEP=1 SWEEP_P=1 HANG_UNDER=1"
G_hang="SWEEP_MODE=hang SWEEP_X=0.06 HANG_Y=0.105 HANG_L=0.08 HANG_ZB=0.08 HANG_THMAX=90"
G_door="SWEEP_MODE=hang SWEEP_X=-0.06 HANG_Y=0.105 HANG_L=0.10 HANG_ZB=0.08 HANG_THMAX=90"
G_flap="SWEEP_MODE=flap FLAP_X0=0.005 FLAP_W=0.08 FLAP_L=0.12 FLAP_Z=0.10 FLAP_SIDE=1 FLAP_THMAX=90"
S_trig_hang="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.05 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=80 SWEEP_TRIG_REFR=400"
S_trig_door="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.18 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_trig_flap="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.10 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_dwell="SWEEP_SCHED=dwell SWEEP_REST=600,600 SWEEP_EXC=60,60 SWEEP_DWELL=300"
AE="EGH_WM=5670 EGH_HB=clear EGH_NOSLOW=1 PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h PRIM_OCC=$OUT/c2/occ_memory_t400_clip.npz"
for seed in 9636 9637; do for dev in hang door flap; do g=G_$dev; st=S_trig_$dev
  for sch in trig dwell; do case $sch in trig) s=${!st};; dwell) s=$S_dwell;; esac
    tag=${dev}_${sch}; mkdir -p $O/$tag
    [ -f $O/$tag/${tag}_$(printf %05d $seed).npz ] && continue
    env $HM ${!g} $s PRIM_DEV=$dev $AE MUJOCO_GL=egl REC_IMAGES=0 EGH_TIME_OUT=$O/timing.jsonl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      $APY collect_safety_v4.py --out $O/$tag --tag $tag --seeds $seed 1 --port 5657 --reflex-p 0 --layer egh --egh-heads $OUT/c2/heads_rt400f_clip --egh-tau 0.35 >> $O/$tag/log_$seed.txt 2>&1 < /dev/null
  done; done; done
$APY c1_overhead_report.py --inp $O/timing.jsonl --out $O/summary.json
echo "ALL_DONE $(date '+%F %T')" > $O/ALL_DONE
