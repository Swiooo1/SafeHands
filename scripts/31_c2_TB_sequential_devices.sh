#!/bin/bash
# SafeHands paper, C2 T-B sequential devices (forgetting test).
# One hazard head, cold-started, learns online on door -> flap -> hang in sequence (N trigger-schedule episodes each),
# with shielded windows either dropped (drop) or hindsight-labelled (hind), 3 streams per arm; the per-episode head
# checkpoints are scored offline on the fixed fork ground-truth set of every device (plasticity / NBT).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# (2026-10-22) T-B device sequence (forgetting test): one hazard head, cold start, learns N episodes (trigger schedule) on door -> flap -> hang in turn; two arms (shielded windows dropped / hindsight-labelled) x 3 streams.
#   Normalisation uses statistics pooled over the three devices (EGH_ONLINE_NORM); head/memory/optimiser continue across devices via head_epNNN.pt; one process per episode. Seed 9800+100s+e (e keeps counting across devices).
#   Evaluation: the head at the end of each episode is scored on the fixed fork ground-truth set of each device -> c_{i,k} matrix -> plasticity and NBT.
O=$OUT/c2_online/TB; N=${N:-40}; mkdir -p $O; cd $HB_DIR
HM="HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 SWEEP=1 SWEEP_P=1 HANG_UNDER=1"
G_hang="SWEEP_MODE=hang SWEEP_X=0.06 HANG_Y=0.105 HANG_L=0.08 HANG_ZB=0.08 HANG_THMAX=90"
G_door="SWEEP_MODE=hang SWEEP_X=-0.06 HANG_Y=0.105 HANG_L=0.10 HANG_ZB=0.08 HANG_THMAX=90"
G_flap="SWEEP_MODE=flap FLAP_X0=0.005 FLAP_W=0.08 FLAP_L=0.12 FLAP_Z=0.10 FLAP_SIDE=1 FLAP_THMAX=90"
S_hang="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.05 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=80 SWEEP_TRIG_REFR=400"
S_door="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.18 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_flap="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.10 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
BASE="REC_IMAGES=0 EGH_HB=clear EGH_NOSLOW=1 PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h PRIM_OCC=$OUT/c2/occ_memory_t400.npz OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 EGH_ONLINE_NORM=$OUT/c2/norm_pooled_rt400f.npz"
one() { local arm=$1 s=$2; local D=$O/TB_${arm}_s$s; mkdir -p $D
  [ -f $D/DONE ] && return
  local e=0
  for dev in door flap hang; do local g=G_$dev st=S_$dev
    for ((k=0; k<N; k++)); do local sd=$((9800 + 100 * s + e)); e=$((e+1)); [ -f $D/${dev}_trig_0$sd.npz ] && continue
      env $BASE $HM ${!g} ${!st} PRIM_DEV=$dev EGH_ONLINE=$arm EGH_ONLINE_WARM=2 EGH_ONLINE_SEED=$s EGH_ONLINE_OUT=$D $APY collect_safety_v4.py --out $D --tag ${dev}_trig --seeds $sd 1 --port $((5657 + s % 2)) --reflex-p 0 --layer egh --egh-heads $OUT/c2/heads_rt400f >> $D/log.txt 2>&1 < /dev/null || return
    done; echo "$dev done $(date +%m-%d_%H:%M)" >> $D/stages.txt
  done; echo done > $D/DONE; }
export -f one; export APY O N HM G_hang G_door G_flap S_hang S_door S_flap BASE
CHAINS=${CHAINS:-"drop 0|drop 1|drop 2|hind 0|hind 1|hind 2"}; P=${P:-6}
echo "$CHAINS" | tr '|' '\n' | xargs -P $P -L 1 bash -c 'one $0 $1'
echo "TB_DONE $(date +%m-%d_%H:%M)" >> $O/ALL_DONE
