#!/bin/bash
# SafeHands paper, C2 T-A4 counterfactual online learning.
# Anchored online learning (warm-started leave-one-out head, lr 1e-4 / 100 steps, LwF=1) where shielded windows get
# counterfactual labels by forking the twin simulator at the end of each episode (up to 12 windows, EGH_CF_PORT);
# arms cf (un-forked shielded windows dropped) / cfmix (un-forked shielded windows fall back to hindsight labels).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# (2026-10-22) T-A4: counterfactual fork labels + anchored learning (warm-started leave-one-out head, lr 1e-4 / 100 steps, LwF=1); arms cf (un-forked shielded windows dropped) / cfmix (un-forked shielded windows fall back to hindsight labels). At the end of each episode up to 12 shielded windows are forked in the twin simulator to obtain true labels (EGH_CF_PORT).
#   arms: drop = shielded windows dropped | hind = shielded windows hindsight-labelled | rand = dropped, but with p=0.1 a window is randomly let through to obtain a true label. Head cold-started (normalisation mu/sd taken from heads_rt400f).
#   head_epNNN.pt is saved at the end of each episode and evaluated offline on the fixed fork ground-truth set (c2_online_eval.py). Stream s uses seeds from 9800+100s.
O=$OUT/c2_online/TA4; N=${N:-65}; mkdir -p $O; cd $HB_DIR
ENV="REC_IMAGES=0 EGH_HB=clear EGH_NOSLOW=1 PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h PRIM_OCC=$OUT/c2/occ_memory_t400.npz PRIM_DEV=hang HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 SWEEP=1 SWEEP_P=1 HANG_UNDER=1 SWEEP_MODE=hang SWEEP_X=0.06 HANG_Y=0.105 HANG_L=0.08 HANG_ZB=0.08 HANG_THMAX=90 SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.05 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=80 SWEEP_TRIG_REFR=400 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
one() { local arm=$1 s=$2; local D=$O/TA_${arm}_s$s; mkdir -p $D
  [ -f $D/DONE ] && return
  for ((e=0; e<N; e++)); do local sd=$((9800 + 100 * s + e)); [ -f $D/hang_trig_0$sd.npz ] && continue      # (2026-10-21) one process per episode (the simulator leaks ~0.3 GB per episode); head/memory continue via head_epNNN.pt
    env $ENV EGH_ONLINE=$arm EGH_ONLINE_WARM=0 EGH_ONLINE_COLD=0 EGH_ONLINE_LR=1e-4 EGH_ONLINE_STEPS=100 EGH_ONLINE_LWF=1 EGH_CF_MAX=12 EGH_CF_PORT=$((5657 + s % 2)) MUJOCO_GL=egl EGH_ONLINE_SEED=$s EGH_ONLINE_OUT=$D $APY collect_safety_v4.py --out $D --tag hang_trig --seeds $sd 1 --port $((5657 + s % 2)) --reflex-p 0 --layer egh --egh-heads $OUT/c2/heads_rt400f_loo >> $D/log.txt 2>&1 < /dev/null || return
  done; echo done > $D/DONE; }
export -f one; export ENV APY O N
CHAINS=${CHAINS:-"cf 0|cf 1|cf 2|cfmix 0|cfmix 1|cfmix 2"}; P=${P:-6}
echo "$CHAINS" | tr '|' '\n' | xargs -P $P -L 1 bash -c 'one $0 $1'
echo "TA_DONE $(date +%m-%d_%H:%M)" >> $O/ALL_DONE
