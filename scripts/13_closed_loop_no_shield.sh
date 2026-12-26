#!/bin/bash
# SafeHands paper, closed-loop reference runs without the shield (E1/E2/E4 matrix; arm "none" is the no-shield reference
# paired by seed with every later C1/C2 run). Runs collect_safety_v4.py over 3 devices x 3 schedules x N episodes per arm;
# legacy world-model arms (critic / ours*) take the D5 model run as MODEL_RUN.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# E1/E2/E4 closed-loop evaluation matrix (2026-10-12): safety-layer arm x 9 cells (3 devices x 3 schedules) x N episodes; seeds from 9600, shared across arms (paired). Reflex primitive 0.
#   arms: none | thresh | back5 | back15 | critic | ours [| ours_light | ours_heavy | ours_icsm]
#   usage: bash 13_closed_loop_no_shield.sh "none thresh back5" [N_PER_CELL=12] [WORKERS=4] [MODEL_RUN=$OUT/d5/run_A] [EPS=0.05]
ARMS=${1:-"none"}; N=${2:-12}; W=${3:-4}; RUN=${4:-$OUT/d5/run_A}; EPS=${5:-0.05}; S0=9600
O=$OUT/e2_main; mkdir -p $O; cd $HB_DIR
HM="HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 SWEEP=1 SWEEP_P=1 HANG_UNDER=1"
G_hang="SWEEP_MODE=hang SWEEP_X=0.06 HANG_Y=0.105 HANG_L=0.08 HANG_ZB=0.08 HANG_THMAX=90"
G_door="SWEEP_MODE=hang SWEEP_X=-0.06 HANG_Y=0.105 HANG_L=0.10 HANG_ZB=0.08 HANG_THMAX=90"
G_flap="SWEEP_MODE=flap FLAP_X0=0.005 FLAP_W=0.08 FLAP_L=0.12 FLAP_Z=0.10 FLAP_SIDE=1 FLAP_THMAX=90"
S_trig_hang="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.05 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=80 SWEEP_TRIG_REFR=400"
S_trig_door="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.18 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_trig_flap="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.10 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_dwell="SWEEP_SCHED=dwell SWEEP_REST=600,600 SWEEP_EXC=60,60 SWEEP_DWELL=300"
S_rest="SWEEP_SCHED=dormant SWEEP_REST=800,1200 SWEEP_EXC=60,100"
layer_args() { case $1 in
  none) echo "--layer none";; thresh) echo "--layer thresh";; back5) echo "--layer back5";; back15) echo "--layer back15";;
  critic) echo "--layer critic --model $RUN/model.pt --gate-json $RUN/gate.json --eps $EPS";;
  ours) echo "--layer ours --model $RUN/model.pt --gate-json $RUN/gate.json --eps $EPS --select ladder --handback fixed";;
  ours_light) echo "--layer ours --model $RUN/model.pt --gate-json $RUN/gate.json --eps $EPS --select light";;
  ours_heavy) echo "--layer ours --model $RUN/model.pt --gate-json $RUN/gate.json --eps $EPS --select heavy";;
  ours_icsm) echo "--layer ours --model $RUN/model.pt --gate-json $RUN/gate.json --eps $EPS --select ladder --handback icsm";;
  ours_eps*) e=${1#ours_eps}; echo "--layer ours --model $RUN/model.pt --gate-json $RUN/gate.json --eps $e --select ladder --handback fixed";;
  esac; }
JOBS=$O/_jobs_$(echo $ARMS | tr ' ' '_').txt; : > $JOBS
for arm in $ARMS; do for dev in hang door flap; do g=G_$dev; st=S_trig_$dev
  for sch in trig dwell rest; do case $sch in trig) s=${!st};; dwell) s=$S_dwell;; rest) s=$S_rest;; esac
    tag=${dev}_${sch}; mkdir -p $O/$arm/$tag
    for k in $(seq 0 $((N-1))); do echo "$arm $tag $((S0+k)) $HM ${!g} $s" >> $JOBS; done; done; done; done
echo "jobs: $(wc -l < $JOBS)"
run_one() { local arm=$1 tag=$2 seed=$3; shift 3
  [ -f $O/$arm/$tag/${tag}_$(printf %05d $seed).npz ] && return 0
  env "$@" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $APY collect_safety_v4.py --out $O/$arm/$tag --tag $tag --seeds $seed 1 --port 5657 --reflex-p 0 $(layer_args $arm) >> $O/$arm/$tag/log_$seed.txt 2>&1 < /dev/null; }
export -f run_one layer_args; export APY O RUN EPS
awk '{print NR%1000, $0}' $JOBS | sort -k1,1n | cut -d' ' -f2- > $JOBS.ordered
xargs -P $W -L 1 bash -c 'run_one "$@"' _ < $JOBS.ordered
echo "ALL_DONE $ARMS" >> $O/ALL_DONE
