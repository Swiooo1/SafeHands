#!/bin/bash
# SafeHands paper, C2 online learning on the world model: hard-flap deployment streams ("flaph").
# (2026-11-04) Hard flap: geometry and swing profile identical to the flap device (the occupancy memory stays valid), only the
#   schedule changes: trigger line -0.10 -> -0.05 (T=120, refractory 400) and dwell rest 600 -> 300 (a harder
#   schedule for the frozen base). Directories are <O>/<arm>_flaph_s<stream>; episode files keep the
#   name flap_<sched>_<seed>.npz. Arms as in 49_c2_world_model_online.sh (frozen/hind/cf/cfgate/cfblk/cftight/cfv2).
# (2026-11-06) Long streams: the original run continued the frozen and cfgate streams from 40 to 120 episodes with a copy of
#   this script whose completion marker was DONE_120; here the marker is the DONE variable. The server resumes each stream from
#   its latest <D>/wm_head_epNNN.pt + wm_mem.pt:
#     DONE=DONE_120 bash 50_c2_world_model_hard_flap.sh "frozen flaph 0" 120 1 0.35     (same for streams 1, 2 and for cfgate)
# Paper runs: 5 arms (frozen cfv2 cfgate hind cf) x 3 streams x 40 episodes, one stream per call, tau = 0.35.
# Needs wm_rt_server.py on WMPORT (default 5672) and two policy servers (5657/5658).
# Usage: [O=...] [WMPORT=5672] [DONE=DONE] bash 50_c2_world_model_hard_flap.sh "<arm> flaph <stream>|..." [N=40] [parallel=1] [TAU=0.35]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
O=${O:-$OUT/c2_wm/formal}; WMPORT=${WMPORT:-5672}; N=${2:-40}; P=${3:-1}; TAU=${4:-0.35}; DONE=${DONE:-DONE}; mkdir -p $O; cd $HB_DIR
HM="HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 SWEEP=1 SWEEP_P=1 HANG_UNDER=1"
G_flap="SWEEP_MODE=flap FLAP_X0=0.005 FLAP_W=0.08 FLAP_L=0.12 FLAP_Z=0.10 FLAP_SIDE=1 FLAP_THMAX=90"
S_trig="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.05 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_dwell="SWEEP_SCHED=dwell SWEEP_REST=300,300 SWEEP_EXC=60,60 SWEEP_DWELL=300"
BASE="REC_IMAGES=0 EGH_WM=$WMPORT EGH_HB=clear EGH_NOSLOW=1 PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h PRIM_OCC=$OUT/c2/occ_memory_t400_clip.npz OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl"
arm_env() { case $1 in frozen) echo "";; hind) echo "EGH_ONLINE=hind";; cf) echo "EGH_ONLINE=cf";; cfgate) echo "EGH_ONLINE=cf EGH_WM_GATE=1";; cfblk) echo "EGH_ONLINE=cf EGH_WM_GATE=1 EGH_WM_BLK=1";; cftight) echo "EGH_ONLINE=cf EGH_WM_GATE=1 EGH_WM_TIGHT=1";; cfv2) echo "EGH_ONLINE=cf EGH_WM_GATE=1 EGH_WM_BLK=1 EGH_WM_TIGHT=1";; esac; }
one() { local arm=$1 dev=$2 s=$3; local D=$O/${arm}_${dev}_s$s; mkdir -p $D; [ -f $D/$DONE ] && return
  local port=$((5657 + s % 2))
  for ((e=0; e<N; e++)); do local sd=$((9800 + 100 * s + e)); local sch=trig; local S=$S_trig; if (( e % 2 == 1 )); then sch=dwell; S=$S_dwell; fi
    local tag=flap_${sch}; [ -f $D/${tag}_$(printf %05d $sd).npz ] && continue
    env $BASE $HM $G_flap $S PRIM_DEV=flap EGH_WM_LOO=flap EGH_WM_SEEDS=$s $(arm_env $arm) EGH_ONLINE_WARM=0 EGH_ONLINE_COLD=0 EGH_ONLINE_LR=1e-4 EGH_ONLINE_STEPS=100 EGH_ONLINE_LWF=1 EGH_CF_MAX=12 EGH_CF_PORT=$port EGH_ONLINE_SEED=$s EGH_ONLINE_OUT=$D \
      $APY collect_safety_v4.py --out $D --tag $tag --seeds $sd 1 --port $port --reflex-p 0 --layer egh --egh-heads $OUT/c2/heads_rt400f_clip_loo --egh-tau $TAU >> $D/log_$sd.txt 2>&1 < /dev/null
    [ -f $D/${tag}_$(printf %05d $sd).npz ] || { echo "FAIL $arm $dev s$s e$e $(date +%H:%M)" >> $O/../FAIL; return; }
  done; echo done > $D/$DONE; }
export -f one arm_env; export APY O N WMPORT TAU BASE HM G_flap S_trig S_dwell DONE
echo "$1" | tr '|' '\n' | xargs -P $P -L 1 bash -c 'one $0 $1 $2'
echo "ALL_DONE $1 $(date +%m-%d_%H:%M)" >> $O/ALL_DONE
