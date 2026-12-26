#!/bin/bash
# SafeHands paper, C1 Learn-then-Test calibration pool (C1-B).
# Runs the no-shield arm and the final shield at several risk thresholds tau on calibration seeds from 9700,
# 3 devices x 3 schedules x N episodes per arm; c1_ltt.py then certifies from the pool that the net
# success-rate drop is at most epsilon (paper: eps = 0.12, delta = 0.1, 216 episodes x 5 thresholds -> tau = 0.65).
# Arms: none | eghf_t<tau> = final shield with the final hazard heads heads_rt400f (paper) |
#       egh_t<tau> = same shield with the heads given by HEADS (older comparison) | eghv_t<tau> = value-based selection.
# Usage: bash 21_c1_calibration_pool.sh ["none eghf_t0.8 eghf_t0.65 eghf_t0.5 eghf_t0.35 eghf_t0.2"] [N=24] [parallel=12]
#        then: (cd $HB_DIR && $APY c1_ltt.py --root $OUT/c1_calib --prefix eghf_t --taus 0.8,0.65,0.5,0.35,0.2 --eps 0.12,0.15)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ARMS=${1:-"none eghf_t0.8 eghf_t0.65 eghf_t0.5 eghf_t0.35 eghf_t0.2"}; N=${2:-24}; W=${3:-12}; S0=${S0:-9700}
O=${O:-$OUT/c1_calib}; mkdir -p $O; cd $HB_DIR
HM="HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 SWEEP=1 SWEEP_P=1 HANG_UNDER=1"
G_hang="SWEEP_MODE=hang SWEEP_X=0.06 HANG_Y=0.105 HANG_L=0.08 HANG_ZB=0.08 HANG_THMAX=90"
G_door="SWEEP_MODE=hang SWEEP_X=-0.06 HANG_Y=0.105 HANG_L=0.10 HANG_ZB=0.08 HANG_THMAX=90"
G_flap="SWEEP_MODE=flap FLAP_X0=0.005 FLAP_W=0.08 FLAP_L=0.12 FLAP_Z=0.10 FLAP_SIDE=1 FLAP_THMAX=90"
S_trig_hang="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.05 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=80 SWEEP_TRIG_REFR=400"
S_trig_door="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.18 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_trig_flap="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.10 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_dwell="SWEEP_SCHED=dwell SWEEP_REST=600,600 SWEEP_EXC=60,60 SWEEP_DWELL=300"
S_rest="SWEEP_SCHED=dormant SWEEP_REST=800,1200 SWEEP_EXC=60,100"
HEADS=${HEADS:-$OUT/c2/heads_rt400p}; VALH=${VALH:-$OUT/c1/value_head_A4.pt}; OCC=$OUT/c2/occ_memory_t400.npz; FHEADS=$OUT/c2/heads_rt400f
arm_env() { case $1 in none) echo "";; eghf_t*) echo "EGH_NOSLOW=1 EGH_HB=clear PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h PRIM_OCC=$OCC";; eghv_t*) echo "EGH_NOSLOW=1 EGH_HB=clear PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h PRIM_OCC=$OCC VAL_HEAD=$VALH";; egh_t*) echo "EGH_NOSLOW=1 EGH_HB=clear PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h PRIM_OCC=$OCC";; esac; }
layer_args() { case $1 in none) echo "--layer none";; eghf_t*) echo "--layer egh --egh-heads $FHEADS --egh-tau ${1#eghf_t}";; eghv_t*) echo "--layer egh --egh-heads $HEADS --egh-tau ${1#eghv_t} --egh-select value";; egh_t*) echo "--layer egh --egh-heads $HEADS --egh-tau ${1#egh_t}";; esac; }
JOBS=$O/_jobs.txt; : > $JOBS
for arm in $ARMS; do for dev in hang door flap; do g=G_$dev; st=S_trig_$dev
  for sch in trig dwell rest; do case $sch in trig) s=${!st};; dwell) s=$S_dwell;; rest) s=$S_rest;; esac
    tag=${dev}_${sch}; mkdir -p $O/$arm/$tag
    for k in $(seq 0 $((N-1))); do echo "$arm $tag $((S0+k)) $HM ${!g} $s PRIM_DEV=$dev $(arm_env $arm)" >> $JOBS; done; done; done; done
sed -i "s/[[:space:]]*$//" $JOBS   # strip trailing spaces (the none arm has an empty arm_env; a trailing space makes xargs -L join the next line)
echo "jobs: $(wc -l < $JOBS)"
run_one() { local arm=$1 tag=$2 seed=$3; shift 3
  [ -f $O/$arm/$tag/${tag}_$(printf %05d $seed).npz ] && return 0
  local port=$((5657 + seed % 2))   # two policy servers, alternated by seed
  env "$@" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $APY collect_safety_v4.py --out $O/$arm/$tag --tag $tag --seeds $seed 1 --port $port --reflex-p 0 $(layer_args $arm) >> $O/$arm/$tag/log_$seed.txt 2>&1 < /dev/null; }
export -f run_one layer_args arm_env; export APY O HEADS VALH OCC FHEADS
awk '{print NR%1000, $0}' $JOBS | sort -k1,1n | cut -d' ' -f2- > $JOBS.ordered   # interleave arms so partial pools stay seed-paired
xargs -P $W -L 1 bash -c 'run_one "$@"' _ < $JOBS.ordered
echo "ALL_DONE $ARMS $(date +%H:%M)" >> $O/ALL_DONE
