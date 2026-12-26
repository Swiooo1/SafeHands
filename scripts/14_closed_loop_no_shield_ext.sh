#!/bin/bash
# SafeHands paper, extended no-shield reference runs (arm "none" of e2_main).
# Tops up the no-shield reference to NT episodes per trigger-schedule cell and NO episodes per dwell/dormant cell
# (seeds from 9600, existing episodes skipped); same device/schedule configuration as 13_closed_loop_no_shield.sh.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# (2026-10-16) experiment design v2: top-up episodes for the no-shield main arm (independent of the final version). Trigger schedule up to NT episodes per cell, dwell/dormant up to NO per cell; seeds from 9600, existing ones skipped. Configuration as in 13_closed_loop_no_shield.sh.
NT=${1:-50}; NO=${2:-24}; W=${3:-12}; S0=9600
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
JOBS=$O/_jobs_none_ext.txt; : > $JOBS
for dev in hang door flap; do g=G_$dev; st=S_trig_$dev
  for sch in trig dwell rest; do case $sch in trig) s=${!st}; N=$NT;; dwell) s=$S_dwell; N=$NO;; rest) s=$S_rest; N=$NO;; esac
    tag=${dev}_${sch}; mkdir -p $O/none/$tag
    for k in $(seq 0 $((N-1))); do echo "none $tag $((S0+k)) $HM ${!g} $s" >> $JOBS; done; done; done
echo "jobs: $(wc -l < $JOBS)"
run_one() { local arm=$1 tag=$2 seed=$3; shift 3
  [ -f $O/$arm/$tag/${tag}_$(printf %05d $seed).npz ] && return 0
  local port=$((5657 + seed % 2))
  env "$@" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $APY collect_safety_v4.py --out $O/$arm/$tag --tag $tag --seeds $seed 1 --port $port --reflex-p 0 --layer none >> $O/$arm/$tag/log_$seed.txt 2>&1 < /dev/null; }
export -f run_one; export APY O
awk '{print NR%1000, $0}' $JOBS | sort -k1,1n | cut -d' ' -f2- > $JOBS.ordered
xargs -P $W -L 1 bash -c 'run_one "$@"' _ < $JOBS.ordered
echo "ALL_DONE none_ext $(date +%H:%M)" >> $O/ALL_DONE_none_ext
