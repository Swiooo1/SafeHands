#!/bin/bash
# SafeHands paper, C2 online learning on the world model (Table: C2, world-model version).
# Deployment-time learning with the world-model readout head: base = strict leave-one-out WpreS+E (the deployment device is
# excluded from pretraining and fine-tuning; stream s uses the base of seed s, script 44). Only the readout head and the last
# fusion layer are trained, server-side per stream, with the anchored setting of T-A4 (lr 1e-4 / 100 steps per episode / LwF=1 /
# memory 2000). Needs wm_rt_server.py on WMPORT and two policy servers (5657/5658):
#   (cd $HB_DIR && HF_HUB_OFFLINE=1 $APY wm_rt_server.py --port 5671)
# (2026-11-02) arms: frozen = frozen leave-one-out base | hind = blocked windows hindsight-labelled | cf = blocked windows labelled by
#   counterfactual forks in the twin (up to 12 windows per episode) | cfgate = cf + validation gate (an update is adopted only if the
#   misses on the held-out windows of the latest 3 episodes do not increase).
# (2026-11-03) cfreplay = real-robot-feasible counterfactual labels (delayed replay: device parked, the policy executes its original
#   intent for 48 frames, label = keypoints within 0.03 m of the occupancy memory); validated offline by c2_cf_replay.py.
# (2026-11-04) corrected arms (exploratory): cfblk = cfgate + blocked-chunk-only memory (negatives of executed windows are
#   LwF anchors only) | cftight = cfgate + tighten-only (risk = max(base, learned head)) | cfv2 = both.
# (2026-12-23) dropgate = executed-only control: blocked chunks get no label, the head is updated on executed chunks only, same gate
#   (EGH_ONLINE=drop); run through 55_c2_executed_only_control.sh.
# Deployment stream = alternating trigger / dwell schedules (even episodes trigger, odd episodes dwell), seeds 9800+100s+e as in T-A4.
# Paper runs (tau = 0.35 from script 48; O=$OUT/c2_wm/formal):
#   hang:       4 arms (frozen hind cf cfgate) x 3 streams x 65 episodes:  bash <script> "frozen hang 0|frozen hang 1|...|cfgate hang 2" 65 7 0.35
#   door, flap: 4 arms x 3 streams x 40 episodes:                          bash <script> "frozen door 0|frozen flap 0|...|cfgate flap 2" 40 7 0.35
#   cfreplay and the corrected arms use the same stream lengths (65 for hang, 40 for door/flap), one stream per call.
# Usage: [O=...] [WMPORT=5671] bash 49_c2_world_model_online.sh "<arm> <device> <stream>|..." [N=65] [parallel=6] [TAU=0.5]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
O=${O:-$OUT/c2_wm}; WMPORT=${WMPORT:-5671}; N=${2:-65}; P=${3:-6}; TAU=${4:-0.5}; mkdir -p $O; cd $HB_DIR
HM="HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 SWEEP=1 SWEEP_P=1 HANG_UNDER=1"
G_hang="SWEEP_MODE=hang SWEEP_X=0.06 HANG_Y=0.105 HANG_L=0.08 HANG_ZB=0.08 HANG_THMAX=90"
G_door="SWEEP_MODE=hang SWEEP_X=-0.06 HANG_Y=0.105 HANG_L=0.10 HANG_ZB=0.08 HANG_THMAX=90"
G_flap="SWEEP_MODE=flap FLAP_X0=0.005 FLAP_W=0.08 FLAP_L=0.12 FLAP_Z=0.10 FLAP_SIDE=1 FLAP_THMAX=90"
S_trig_hang="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.05 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=80 SWEEP_TRIG_REFR=400"
S_trig_door="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.18 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_trig_flap="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.10 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_dwell="SWEEP_SCHED=dwell SWEEP_REST=600,600 SWEEP_EXC=60,60 SWEEP_DWELL=300"
BASE="REC_IMAGES=0 EGH_WM=$WMPORT EGH_HB=clear EGH_NOSLOW=1 PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h PRIM_OCC=$OUT/c2/occ_memory_t400_clip.npz OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl"
arm_env() { case $1 in frozen) echo "";; hind) echo "EGH_ONLINE=hind";; cf) echo "EGH_ONLINE=cf";; cfgate) echo "EGH_ONLINE=cf EGH_WM_GATE=1";; dropgate) echo "EGH_ONLINE=drop EGH_WM_GATE=1";; cfblk) echo "EGH_ONLINE=cf EGH_WM_GATE=1 EGH_WM_BLK=1";; cftight) echo "EGH_ONLINE=cf EGH_WM_GATE=1 EGH_WM_TIGHT=1";; cfv2) echo "EGH_ONLINE=cf EGH_WM_GATE=1 EGH_WM_BLK=1 EGH_WM_TIGHT=1";; cfreplay) echo "EGH_ONLINE=cf EGH_CF_MODE=replay EGH_CF_M=0.03";; esac; }
one() { local arm=$1 dev=$2 s=$3; local D=$O/${arm}_${dev}_s$s; mkdir -p $D; [ -f $D/DONE ] && return
  local g=G_$dev st=S_trig_$dev; local port=$((5657 + s % 2))
  for ((e=0; e<N; e++)); do local sd=$((9800 + 100 * s + e)); local sch=trig; local S=${!st}; if (( e % 2 == 1 )); then sch=dwell; S=$S_dwell; fi
    local tag=${dev}_${sch}; [ -f $D/${tag}_$(printf %05d $sd).npz ] && continue                         # one process per episode; the stream state lives in the server (<D>/wm_head_epNNN.pt)
    env $BASE $HM ${!g} $S PRIM_DEV=$dev EGH_WM_LOO=$dev EGH_WM_SEEDS=$s $(arm_env $arm) EGH_ONLINE_WARM=0 EGH_ONLINE_COLD=0 EGH_ONLINE_LR=1e-4 EGH_ONLINE_STEPS=100 EGH_ONLINE_LWF=1 EGH_CF_MAX=12 EGH_CF_PORT=$port EGH_ONLINE_SEED=$s EGH_ONLINE_OUT=$D \
      $APY collect_safety_v4.py --out $D --tag $tag --seeds $sd 1 --port $port --reflex-p 0 --layer egh --egh-heads $OUT/c2/heads_rt400f_clip_loo --egh-tau $TAU >> $D/log_$sd.txt 2>&1 < /dev/null
    [ -f $D/${tag}_$(printf %05d $sd).npz ] || { echo "FAIL $arm $dev s$s e$e $(date +%H:%M)" >> $O/FAIL; return; }
  done; echo done > $D/DONE; }
export -f one arm_env; export APY O N WMPORT TAU BASE HM G_hang G_door G_flap S_trig_hang S_trig_door S_trig_flap S_dwell
echo "$1" | tr '|' '\n' | xargs -P $P -L 1 bash -c 'one $0 $1 $2'
echo "ALL_DONE $1 $(date +%m-%d_%H:%M)" >> $O/ALL_DONE
